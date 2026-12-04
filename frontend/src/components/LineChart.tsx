// Single-series line chart: one y axis, crosshair tooltip, table view.
import { useState, type PointerEvent } from "react";
import { num } from "../format";
import { Tooltip, type Tip } from "./ui";

const W = 520;
const H = 220;

export interface Point { x: number | null; y: number | null }
type Solid = { x: number; y: number };

interface Props {
  title: string;
  points: Point[]; // plotted in order given (time order), so unloading loops draw correctly
  xLabel: string;
  yLabel: string;
  markers?: { x: number; label: string }[];
  refY?: { value: number; label: string } | null;
  area?: boolean;
  step?: boolean;
  simulated?: boolean;
  empty?: string;
}

function niceTicks(min: number, max: number, count = 5): number[] {
  if (min === max) {
    min -= 1;
    max += 1;
  }
  const raw = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((m) => m >= raw)!;
  const ticks: number[] = [];
  for (let v = Math.floor(min / step) * step; v < max + step * 0.999; v += step) ticks.push(Number(v.toFixed(10)));
  return ticks;
}

export function LineChart(props: Props) {
  const { title, xLabel, yLabel, simulated } = props;
  const data = props.points.filter((p): p is Solid => p.x !== null && p.y !== null);
  const [table, setTable] = useState(false);

  return (
    <section className="card">
      <header>
        <h2>{title}</h2>
        {data.length > 0 && (
          <button type="button" className="btn ghost small no-print" aria-pressed={table} onClick={() => setTable(!table)}>
            Table
          </button>
        )}
      </header>
      <div className="chart">
        {!data.length ? <div className="empty">{props.empty ?? "No data yet."}</div>
          : table ? (
            <>
              {simulated && <p className="small">SIMULATED DATA</p>}
              <div className="table-wrap">
                <table>
                  <thead><tr><th className="num">{xLabel}</th><th className="num">{yLabel}</th></tr></thead>
                  <tbody>
                    {data.map((p, i) => <tr key={i}><td className="num">{num(p.x, 2)}</td><td className="num">{num(p.y, 3)}</td></tr>)}
                  </tbody>
                </table>
              </div>
            </>
          ) : <Plot {...props} data={data} />}
      </div>
    </section>
  );
}

function Plot({ title, data, xLabel, yLabel, markers = [], refY, area, step, simulated }: Props & { data: Solid[] }) {
  const [hover, setHover] = useState<{ point: Solid; tip: Tip } | null>(null);
  const pad = { left: 48, right: 14, top: simulated ? 24 : 14, bottom: 34 };

  const xTicks = niceTicks(Math.min(0, ...data.map((p) => p.x)), Math.max(...data.map((p) => p.x)));
  const yTicks = niceTicks(Math.min(0, ...data.map((p) => p.y)), Math.max(...data.map((p) => p.y), refY?.value ?? -Infinity));
  const [x0, x1] = [xTicks[0], xTicks[xTicks.length - 1]];
  const [y0, y1] = [yTicks[0], yTicks[yTicks.length - 1]];
  const px = (v: number) => pad.left + ((v - x0) / (x1 - x0)) * (W - pad.left - pad.right);
  const py = (v: number) => H - pad.bottom - ((v - y0) / (y1 - y0)) * (H - pad.top - pad.bottom);
  const zero = py(Math.max(y0, 0));
  const midY = (pad.top + H - pad.bottom) / 2;

  const path = data
    .map((p, i) => (i === 0 ? `M${px(p.x)},${py(p.y)}` : step ? `H${px(p.x)}V${py(p.y)}` : `L${px(p.x)},${py(p.y)}`))
    .join("");
  const last = data[data.length - 1];

  const move = (event: PointerEvent<SVGRectElement>) => {
    const box = event.currentTarget.ownerSVGElement!.getBoundingClientRect();
    const mx = ((event.clientX - box.left) / box.width) * W;
    const my = ((event.clientY - box.top) / box.height) * H;
    // nearest in screen space, weighted towards x: works for loops too
    let point = data[0];
    let best = Infinity;
    for (const p of data) {
      const d = Math.hypot(px(p.x) - mx, (py(p.y) - my) * 0.25);
      if (d < best) [best, point] = [d, p];
    }
    setHover({ point, tip: { x: event.clientX, y: event.clientY, text: `${yLabel}: ${num(point.y, 3)}\n${xLabel}: ${num(point.x, 2)}` } });
  };

  return (
    <>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}: ${yLabel} against ${xLabel}`}>
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line className="gridline" x1={pad.left} x2={W - pad.right} y1={py(t)} y2={py(t)} />
            <text x={pad.left - 6} y={py(t) + 4} textAnchor="end">{num(t, 2)}</text>
          </g>
        ))}
        {xTicks.map((t) => <text key={`x${t}`} x={px(t)} y={H - pad.bottom + 14} textAnchor="middle">{num(t, 2)}</text>)}
        <line className="axisline" x1={pad.left} x2={W - pad.right} y1={zero} y2={zero} />
        <text x={(pad.left + W - pad.right) / 2} y={H - 4} textAnchor="middle">{xLabel}</text>
        <text x={11} y={midY} textAnchor="middle" transform={`rotate(-90 11 ${midY})`}>{yLabel}</text>
        {area && data.length > 1 && <path className="area" d={`${path}V${zero}H${px(data[0].x)}Z`} />}
        {refY && refY.value >= y0 && refY.value <= y1 && (
          <>
            <line className="refline" x1={pad.left} x2={W - pad.right} y1={py(refY.value)} y2={py(refY.value)} />
            <text x={W - pad.right} y={py(refY.value) - 4} textAnchor="end">{refY.label}</text>
          </>
        )}
        {markers.filter((m) => m.x >= x0 && m.x <= x1).map((m) => (
          <g key={m.label}>
            <line className="refline" x1={px(m.x)} x2={px(m.x)} y1={pad.top} y2={H - pad.bottom} />
            <text x={px(m.x) + 4} y={pad.top + 9}>{m.label}</text>
          </g>
        ))}
        <path className="line" d={path} />
        <circle className="dot" r={4} cx={px(last.x)} cy={py(last.y)} />
        {simulated && <text className="sim" x={W - pad.right} y={9} textAnchor="end">SIMULATED DATA</text>}
        {hover && (
          <>
            <line className="crosshair" x1={px(hover.point.x)} x2={px(hover.point.x)} y1={pad.top} y2={H - pad.bottom} />
            <circle className="dot" r={5} cx={px(hover.point.x)} cy={py(hover.point.y)} />
          </>
        )}
        <rect x={pad.left} y={pad.top} width={W - pad.left - pad.right} height={H - pad.top - pad.bottom}
          fill="transparent" onPointerMove={move} onPointerLeave={() => setHover(null)} />
      </svg>
      <Tooltip tip={hover?.tip ?? null} />
    </>
  );
}
