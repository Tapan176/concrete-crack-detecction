// Specimen details, region of interest, camera calibration and sensor data.
import { useEffect, useRef, useState, type PointerEvent } from "react";
import { api, frameImage, waitForJob } from "../api";
import { useSpecimenForm } from "../components/SpecimenForm";
import { ActionButton, Card, useAction, useToast } from "../components/ui";
import { num } from "../format";
import type { Rect, Series, Test } from "../types";

interface Props {
  test: Test;
  data: Series;
  reload: () => Promise<void>;
  onDeleted: () => Promise<void>;
}

type Tool = "roi" | "exclude" | "calibrate";
type XY = [number, number];

const TOOLS: [Tool, string, string][] = [
  ["roi", "Beam region", "Drag a box from support to support, just enclosing the top and bottom edges of the beam."],
  ["exclude", "Ignore area", "Drag over anything on the beam that must not count: labels, rollers, gauges."],
  ["calibrate", "Calibrate", "Click two points a known distance apart on the beam face, type the distance, press Apply."],
];

function RegionCard({ test, baseId, reload }: { test: Test; baseId: number; reload: () => Promise<void> }) {
  const toast = useToast();
  const frame = test.frames.find((f) => f.id === baseId)!;
  const canvas = useRef<HTMLCanvasElement>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [tool, setTool] = useState<Tool>("roi");
  const [roi, setRoi] = useState<Rect | null>(test.setup?.roi ?? null);
  const [exclusions, setExclusions] = useState<Rect[]>(test.setup?.exclusions ?? []);
  const [mmpp, setMmpp] = useState<number | null>(test.mm_per_px);
  const [points, setPoints] = useState<XY[]>([]);
  const [distance, setDistance] = useState("");
  const [start, setStart] = useState<XY | null>(null);
  const [drag, setDrag] = useState<Rect | null>(null);
  const [progress, setProgress] = useState("");

  useEffect(() => {
    const next = new Image();
    next.onload = () => setImage(next);
    next.src = frameImage(baseId, "original", test.revision);
    return () => { next.onload = null; };
  }, [baseId, test.revision]);

  useEffect(() => {
    const element = canvas.current;
    if (!element || !image) return;
    const g = element.getContext("2d")!;
    const k = Math.max(1, element.width / 700);
    g.drawImage(image, 0, 0, element.width, element.height);
    const rect = (r: Rect, colour: string, fill?: string) => {
      g.lineWidth = 2 * k;
      g.strokeStyle = colour;
      g.strokeRect(...r);
      if (fill) {
        g.fillStyle = fill;
        g.fillRect(...r);
      }
    };
    if (roi) rect(roi, "#338ced");
    for (const r of exclusions) rect(r, "#dc3c3d", "rgba(220,60,61,0.25)");
    if (drag) rect(drag, tool === "roi" ? "#338ced" : "#dc3c3d");
    g.fillStyle = g.strokeStyle = "#fbb315";
    for (const [x, y] of points) {
      g.beginPath();
      g.arc(x, y, 5 * k, 0, 2 * Math.PI);
      g.fill();
    }
    if (points.length === 2) {
      g.beginPath();
      g.moveTo(...points[0]);
      g.lineTo(...points[1]);
      g.stroke();
    }
  }, [image, roi, exclusions, drag, points, tool]);

  const position = (event: PointerEvent<HTMLCanvasElement>): XY => {
    const element = event.currentTarget;
    const box = element.getBoundingClientRect();
    return [
      Math.round(Math.min(element.width, Math.max(0, ((event.clientX - box.left) / box.width) * element.width))),
      Math.round(Math.min(element.height, Math.max(0, ((event.clientY - box.top) / box.height) * element.height))),
    ];
  };

  const down = (event: PointerEvent<HTMLCanvasElement>) => {
    event.currentTarget.setPointerCapture(event.pointerId);
    const p = position(event);
    if (tool === "calibrate") setPoints(points.length >= 2 ? [p] : [...points, p]);
    else setStart(p);
  };
  const move = (event: PointerEvent<HTMLCanvasElement>) => {
    if (!start) return;
    const [x, y] = position(event);
    setDrag([Math.min(x, start[0]), Math.min(y, start[1]), Math.abs(x - start[0]), Math.abs(y - start[1])]);
  };
  const up = () => {
    if (drag && drag[2] >= 16 && drag[3] >= 16) {
      if (tool === "roi") setRoi(drag);
      else setExclusions([...exclusions, drag]);
    }
    setStart(null);
    setDrag(null);
  };

  const calibrate = () => {
    const d = Number(distance);
    if (points.length !== 2 || !(d > 0)) return toast("Pick two points and enter their distance", true);
    const px = Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]);
    if (px < 10) return toast("The two points are too close together", true);
    setMmpp(d / px);
  };

  return (
    <Card className="stack" title="Region of interest and calibration"
      aside={
        <div className="row">
          {TOOLS.map(([key, label]) => (
            <button type="button" key={key} className="btn small" aria-pressed={tool === key} onClick={() => setTool(key)}>{label}</button>
          ))}
        </div>
      }>
      <p className="small muted">{progress || TOOLS.find(([key]) => key === tool)![2]}</p>
      <canvas ref={canvas} className="draw" width={frame.width} height={frame.height} aria-label="Draw the region of interest"
        onPointerDown={down} onPointerMove={move} onPointerUp={up} />
      <div className="row">
        <label>
          Known distance (mm)
          <input type="number" min={1} step="any" placeholder="e.g. 600" value={distance} onChange={(e) => setDistance(e.target.value)} />
        </label>
        <button type="button" className="btn" onClick={calibrate}>Apply</button>
        <strong>{mmpp ? `${num(mmpp, 3)} mm per pixel` : "not calibrated"}</strong>
        <span className="spacer" />
        <button type="button" className="btn" onClick={() => setExclusions([])}>Clear ignored areas</button>
        <ActionButton className="btn primary" action={async () => {
          if (test.analysis_mode === "sequence" && !roi) throw new Error("Draw the beam region first");
          await api.updateTest(test.id, { setup: { ...test.setup, roi, exclusions }, mm_per_px: mmpp });
          try {
            await waitForJob(await api.reanalyse(test.id), (j) => setProgress(`Re-analysing ${j.done} of ${j.total}…`));
          } finally {
            setProgress("");
          }
          toast("Saved and re-analysed");
          await reload();
        }}>Save and re-analyse</ActionButton>
      </div>
    </Card>
  );
}

const READING_KEYS: [string, string][] = [
  ["load_kn", "Load (kN)"], ["pressure_bar", "Jack pressure (bar)"], ["deflection_mm", "Deflection (mm)"],
  ["strain_ue", "Strain (µε)"], ["temperature_c", "Temperature (°C)"], ["humidity_pct", "Humidity (%)"],
];

function DataCard({ test, data, reload }: Pick<Props, "test" | "data" | "reload">) {
  const toast = useToast();
  const [busy, run] = useAction();
  const [values, setValues] = useState<Record<string, string>>({});
  const [at, setAt] = useState("");

  return (
    <Card className="stack" title="Load and sensor data" aside={<span className="small muted">{data.readings.length} readings</span>}>
      <label>
        Import CSV from the testing machine (columns: time_s after the baseline, load_kn, deflection_mm, …)
        <input type="file" accept=".csv,text/csv" disabled={busy} onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file) run(async () => {
            const result = await api.importCsv(test.id, file);
            toast(`${result.added} readings imported`);
            await reload();
          });
        }} />
      </label>
      <p className="small muted">Or enter one reading by hand:</p>
      <div className="grid-fields">
        <label>
          Time (s after baseline; empty = now)
          <input type="number" step="any" value={at} onChange={(e) => setAt(e.target.value)} />
        </label>
        {READING_KEYS.map(([key, label]) => (
          <label key={key}>
            {label}
            <input type="number" step="any" value={values[key] ?? ""} onChange={(e) => setValues({ ...values, [key]: e.target.value })} />
          </label>
        ))}
      </div>
      <div className="row">
        <ActionButton className="btn primary" action={async () => {
          const row = Object.fromEntries(Object.entries(values).filter(([, v]) => v !== "").map(([k, v]) => [k, Number(v)]));
          if (!Object.keys(row).length) throw new Error("Enter at least one value");
          if (at !== "") row.ts = data.t0 + Number(at);
          else {
            // "now" is meaningless against footage recorded earlier
            const newest = test.frames.at(-1)?.ts;
            if (newest !== undefined && Date.now() / 1000 - newest > 3600) {
              throw new Error("These frames are not live: enter the time of the reading");
            }
          }
          await api.addReadings(test.id, [row]);
          setValues({});
          setAt("");
          await reload();
        }}>Add reading</ActionButton>
        <span className="spacer" />
        <ActionButton className="btn danger" action={async () => {
          if (!window.confirm("Delete every reading of this test?")) return;
          await api.clearReadings(test.id);
          await reload();
        }}>Delete all readings</ActionButton>
      </div>
      <p className="small muted">The IoT node posts JSON to /api/sensor; see firmware/ and the README.</p>
    </Card>
  );
}

export function Setup({ test, data, reload, onDeleted }: Props) {
  const toast = useToast();
  const form = useSpecimenForm(test);
  const baseId = test.baseline_frame_id ?? test.frames.at(-1)?.id;

  return (
    <div className="stack">
      {baseId ? <RegionCard key={baseId} test={test} baseId={baseId} reload={reload} /> : (
        <Card title="Region of interest and calibration">
          <p className="muted">Add the first (unloaded) image in Monitor, then mark the beam here.</p>
        </Card>
      )}
      <Card className="stack" title="Specimen and loading">
        <div className="grid-fields">{form.fields}</div>
        <div className="row">
          <ActionButton className="btn primary" action={async () => {
            const body = form.read();
            if (!body.name) throw new Error("The test needs a name");
            const modeChanged = body.analysis_mode !== test.analysis_mode;
            await api.updateTest(test.id, body);
            if (modeChanged) await waitForJob(await api.reanalyse(test.id));
            toast("Saved");
            await reload();
          }}>Save</ActionButton>
          <ActionButton action={async () => {
            await api.updateTest(test.id, { status: test.status === "active" ? "completed" : "active" });
            await reload();
          }}>{test.status === "active" ? "Mark completed" : "Reopen test"}</ActionButton>
          <span className="spacer" />
          <ActionButton className="btn danger" action={async () => {
            if (!window.confirm(`Delete “${test.name}” with all its images and readings? This cannot be undone.`)) return;
            await api.deleteTest(test.id);
            await onDeleted();
          }}>Delete test</ActionButton>
        </div>
      </Card>
      <DataCard test={test} data={data} reload={reload} />
    </div>
  );
}
