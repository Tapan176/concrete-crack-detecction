// Beam elevation: elastic bending stress under the selected load, with the
// observed cracks drawn where the camera saw them.
import { useState } from "react";
import { Card, Stats, Tooltip, type Tip } from "../components/ui";
import { DASH, clock, isSimulated, num, rampColour, rampCss, unit } from "../format";
import type { Crack, Series, Test } from "../types";

const W = 1000;
const H = 420;
const BEAM = { x: 60, y: 90, w: 880, h: 200 };
const COLUMNS = 60;
const ROWS = 16;
const DEFAULT_EDGE_MARGIN = 0.09; // matches crackmon/analysis.py

/** Blue (compression) to neutral to red (tension), t in [-1, 1]. */
function stressColour(t: number): string {
  const pole = t < 0 ? "rgb(37,125,224)" : "rgb(220,60,61)";
  return `color-mix(in srgb, ${pole} ${Math.round(Math.min(1, Math.abs(t)) * 100)}%, var(--grid))`;
}

function momentShape(test: Test) {
  const span = test.span_mm || 1;
  if (test.load_config === "three_point") {
    return { at: (u: number) => (u <= 0.5 ? u : 1 - u) / 0.5, loads: [0.5] };
  }
  const a = (test.shear_span_mm || span / 3) / span;
  return { at: (u: number) => Math.min(u / a, 1, (1 - u) / a), loads: [a, 1 - a] };
}

export function Beam({ test, data }: { test: Test; data: Series }) {
  const frames = data.frames;
  const [stage, setStage] = useState<number | null>(null);
  const [tip, setTip] = useState<Tip | null>(null);

  if (!frames.length) return <Card><p>No analysed frames yet.</p></Card>;

  const index = stage === null ? frames.length - 1 : Math.min(stage, frames.length - 1);
  const frame = frames[index];
  const ref = data.reference;
  const sim = isSimulated(data);
  const byLoad = frames.every((f) => f.load_kn !== null);
  const seenValues = frames.map((f) => (byLoad ? f.load_kn! : f.t));
  const lo = Math.min(...seenValues);
  const hi = Math.max(...seenValues);
  const maxStress = ref && data.summary.peak_load_kn ? data.summary.peak_load_kn * ref.stress_mpa_per_kn : null;
  const stress = ref && frame.load_kn !== null ? frame.load_kn * ref.stress_mpa_per_kn : null;
  const pastCracking = Boolean(stress && ref?.rupture_modulus_mpa && stress > ref.rupture_modulus_mpa);
  const first = test.frames.find((f) => f.id === frames[0].id);
  const roi = test.setup?.roi ?? [0, 0, first?.width ?? 1, first?.height ?? 1];
  const margin = test.setup?.edge_margin ?? DEFAULT_EDGE_MARGIN;
  const shape = momentShape(test);

  // measured sag, drawn exaggerated so that it can be seen
  const maxSag = Math.max(1, ...frames.map((f) => Math.abs(f.camera_deflection_px ?? 0)));
  const sag = (u: number) => ((frame.camera_deflection_px ?? 0) / maxSag) * 34 * Math.sin(Math.PI * u);
  const edge = (offset: number) =>
    Array.from({ length: 101 }, (_, i) => `${i ? "L" : "M"}${BEAM.x + (i / 100) * BEAM.w},${BEAM.y + offset + sag(i / 100)}`).join("");

  const drawCrack = (crack: Crack) => {
    const u = Math.min(1, Math.max(0, crack.position_px / roi[2]));
    const x = BEAM.x + u * BEAM.w;
    const [bx, by, bw, bh] = crack.bbox;
    const topShare = by / roi[3];
    let bottomShare = Math.min(1, (by + bh) / roi[3]);
    // detection ignores a strip along each face: a crack reaching it reaches the face
    if (bottomShare >= 1 - margin - 0.04) bottomShare = 1;
    const y = (share: number) => BEAM.y + share * BEAM.h + sag(u);
    // inclined cracks are drawn leaning towards mid-span at the top
    const lean = crack.kind === "flexural" ? 0 : (bw / roi[2]) * BEAM.w * (bx + bw / 2 < roi[2] / 2 ? 1 : -1);
    const seen = byLoad ? crack.first_seen_load_kn! : crack.first_seen_t;
    const text = [
      `${crack.id} · ${crack.kind}`,
      `first seen ${clock(crack.first_seen_t)}${crack.first_seen_load_kn === null ? "" : ` at ${num(crack.first_seen_load_kn)} kN`}`,
      `top reaches ${num(crack.height_ratio * 100, 0)} % of the depth`,
      crack.width_mm !== null ? `width ${num(crack.width_mm, 2)} mm` : "width below camera resolution or uncalibrated",
    ].join("\n");
    const line = { x1: x - lean / 2, y1: y(bottomShare), x2: x + lean / 2, y2: y(topShare) };
    return (
      <g key={crack.id} onPointerMove={(e) => setTip({ x: e.clientX, y: e.clientY, text })} onPointerLeave={() => setTip(null)}>
        <line {...line} stroke={rampColour(hi > lo ? (seen - lo) / (hi - lo) : 0)} strokeWidth={4} strokeLinecap="round" />
        <line {...line} stroke="transparent" strokeWidth={22} />
        <text x={x} y={BEAM.y + BEAM.h + 46} textAnchor="middle">{crack.id}</text>
      </g>
    );
  };

  return (
    <div className="stack">
      {!ref && <div className="banner">Enter beam width, depth and span in Setup to colour the stress field.</div>}
      {pastCracking && (
        <div className="banner">
          The load is past the elastic cracking estimate. The section is cracked, so the colours show where tension and compression
          act, not the stress the concrete actually carries.
        </div>
      )}
      <Card title="Bending stress and crack map"
        aside={<strong>{clock(frame.t)} · {unit(frame.load_kn, "kN")}{sim ? " (simulated)" : ""}</strong>}>
        <svg className="beam" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Beam elevation with bending stress and cracks">
          {Array.from({ length: COLUMNS }, (_, i) => {
            const u = (i + 0.5) / COLUMNS;
            return Array.from({ length: ROWS }, (_, j) => {
              const v = (j + 0.5) / ROWS; // 0 top, 1 bottom
              const t = stress !== null && maxStress ? (stress / maxStress) * shape.at(u) * (2 * v - 1) : 0;
              return <rect key={`${i}-${j}`} x={BEAM.x + (i * BEAM.w) / COLUMNS} y={BEAM.y + (j * BEAM.h) / ROWS + sag(u)}
                width={BEAM.w / COLUMNS + 0.6} height={BEAM.h / ROWS + 0.6} style={{ fill: stressColour(t) }} />;
            });
          })}
          <path d={edge(0)} fill="none" stroke="var(--ink-2)" strokeWidth={1.5} />
          <path d={edge(BEAM.h)} fill="none" stroke="var(--ink-2)" strokeWidth={1.5} />
          <path d={edge(BEAM.h / 2)} fill="none" stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="6 6" />
          {[0, 1].map((u) => {
            const x = BEAM.x + u * BEAM.w;
            const y = BEAM.y + BEAM.h + 2;
            return <polygon key={u} points={`${x},${y} ${x - 16},${y + 26} ${x + 16},${y + 26}`} fill="var(--ink-2)" />;
          })}
          {shape.loads.map((u) => {
            const x = BEAM.x + u * BEAM.w;
            const y = BEAM.y + sag(u);
            return (
              <g key={u}>
                <line x1={x} x2={x} y1={y - 52} y2={y - 6} stroke="var(--ink)" strokeWidth={2} />
                <polygon points={`${x},${y - 1} ${x - 7},${y - 13} ${x + 7},${y - 13}`} fill="var(--ink)" />
                {frame.load_kn !== null && <text x={x} y={y - 60} textAnchor="middle">{num(frame.load_kn / shape.loads.length)} kN</text>}
              </g>
            );
          })}
          {data.cracks.filter((c) => c.first_seen_t <= frame.t + 0.01).map(drawCrack)}
          <text className="muted-text" x={BEAM.x} y={BEAM.y - 8}>compression face</text>
          <text className="muted-text" x={BEAM.x} y={H - 42}>tension face</text>
          {test.span_mm && <text className="muted-text" x={BEAM.x + BEAM.w} y={H - 42} textAnchor="end">span {num(test.span_mm, 0)} mm</text>}
          {sim && <text x={W - 12} y={18} textAnchor="end" style={{ fontWeight: 700 }}>SIMULATED LOAD</text>}
          {Array.from({ length: 50 }, (_, i) => (
            <rect key={i} x={400 + i * 4} y={H - 22} width={4.4} height={9} style={{ fill: stressColour((i + 0.5) / 25 - 1) }} />
          ))}
          <text className="muted-text" x={392} y={H - 13} textAnchor="end">compression{maxStress ? ` ${num(maxStress)} MPa` : ""}</text>
          <text className="muted-text" x={608} y={H - 13}>{maxStress ? `${num(maxStress)} MPa ` : ""}tension</text>
        </svg>
        <div className="timeline">
          <span className="small muted">Start</span>
          <input type="range" aria-label="Test stage" min={0} max={frames.length - 1} value={index} onChange={(e) => setStage(Number(e.target.value))} />
          <span className="small muted">End</span>
        </div>
        <div className="ramp">
          {byLoad ? "Crack appeared at low load" : "Crack appeared early"}<i style={{ background: rampCss }} />{byLoad ? "high load" : "late"}
        </div>
        <p className="small muted">
          Stress colours are a theoretical elastic estimate from load and section size, not a measurement, and ignore reinforcement.
          Crack position and vertical extent are measured; each is drawn as a straight line. The sag is exaggerated. Positions assume
          the region of interest runs from support to support.
        </p>
      </Card>
      <Card title="At this stage">
        <Stats rows={[
          ["Max bending moment", ref && frame.load_kn !== null ? unit((frame.load_kn * ref.lever_arm_mm) / 1000, "kN·m", 2) : DASH],
          ["Nominal extreme fibre stress", unit(stress, "MPa", 2)],
          ["Concrete rupture modulus", unit(ref?.rupture_modulus_mpa, "MPa", 2)],
          ["Stress / rupture modulus", stress !== null && ref?.rupture_modulus_mpa ? num(stress / ref.rupture_modulus_mpa, 2) : DASH],
          ["Cracks visible", num(frame.crack_count, 0)],
        ]} />
      </Card>
      <Tooltip tip={tip} />
    </div>
  );
}
