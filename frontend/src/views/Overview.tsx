import type { ReactNode } from "react";
import { LineChart } from "../components/LineChart";
import { DASH, clock, isSimulated, num, unit } from "../format";
import type { Series, Test } from "../types";

function Tile({ label, value, suffix, note, simulated }: {
  label: string; value: string; suffix?: string; note?: ReactNode; simulated?: boolean;
}) {
  return (
    <div className="tile">
      <div className="label">{label}</div>
      <div className="value">{value}{suffix && value !== DASH && <small>{suffix}</small>}</div>
      {note && <div className="note">{note}</div>}
      {simulated && value !== DASH && <span className="badge warning">Simulated</span>}
    </div>
  );
}

const SERVICE = {
  exceeds: ["critical", "Exceeds limit"],
  within: ["good", "Within limit"],
  unverifiable: ["warning", "Cannot verify"],
  no_cracks: ["good", "No cracks detected"],
} as const;

export function Tiles({ test, data }: { test: Test; data: Series }) {
  const sum = data.summary;
  const ref = data.reference;
  const [tone, verdict] = SERVICE[sum.serviceability];
  const calibrated = Boolean(test.mm_per_px);
  const sequence = test.analysis_mode === "sequence";
  const sim = isSimulated(data);

  const widthNote = sum.serviceability === "unverifiable"
    ? calibrated
      ? `Camera resolves ≥ ${num(sum.width_floor_mm, 2)} mm; limit is ${sum.service_limit_mm} mm`
      : "Calibrate the camera to get millimetres"
    : `IS 456 limit ${sum.service_limit_mm} mm`;
  const pastCracking = Boolean(ref?.rupture_modulus_mpa && sum.peak_stress_mpa && sum.peak_stress_mpa > ref.rupture_modulus_mpa);
  const deflectionMm = sum.max_deflection_mm !== null;

  return (
    <div className="tiles">
      {sequence && (
        <>
          <Tile label="Peak load" value={num(sum.peak_load_kn)} suffix="kN" simulated={sim}
            note={sum.peak_load_kn === null ? "No load data" : sum.peak_passed ? "Load has dropped: peak passed" : "No drop after peak recorded"} />
          <Tile label="First crack load" value={num(sum.first_crack_load_kn)} suffix="kN" simulated={sim}
            note={sum.first_crack_t === null ? "No crack seen yet"
              : `Seen at ${clock(sum.first_crack_t)}${ref?.cracking_load_kn ? ` · elastic estimate ${num(ref.cracking_load_kn)} kN` : ""}`} />
        </>
      )}
      <Tile label="Cracks" value={num(sum.crack_count, 0)}
        note={sequence
          ? `${sum.by_kind.flexural} flexural · ${sum.by_kind.shear} shear · ${sum.by_kind.longitudinal} longitudinal`
          : `In the latest photograph${data.cracks.some((c) => c.faint) ? `, ${data.cracks.filter((c) => c.faint).length} of them faint` : ""}`} />
      <Tile label="Total crack length" value={num(calibrated ? sum.total_length_mm : sum.total_length_px, 0)} suffix={calibrated ? "mm" : "px"} />
      <Tile label="Max crack width" value={num(sum.max_width_mm, 2)} suffix="mm"
        note={<><span className={`badge ${tone}`}>{verdict}</span><br />{widthNote}</>} />
      {sequence && (
        <>
          <Tile label="Max deflection"
            value={num(deflectionMm ? sum.max_deflection_mm : sum.max_deflection_px, deflectionMm ? 2 : 1)}
            suffix={deflectionMm ? "mm" : "px"} simulated={sim && sum.deflection_source === "sensor"}
            note={sum.deflection_source === "camera" ? "From camera tracking" : sum.deflection_source === "sensor" ? "From sensor"
              : sum.max_deflection_px !== null ? "From camera tracking" : null} />
          <Tile label="Nominal bending stress" value={num(sum.peak_stress_mpa, 2)} suffix="MPa" simulated={sim}
            note={pastCracking ? "Past cracking: not the stress the concrete actually carries" : "At peak load, uncracked gross section"} />
          <Tile label="Initial stiffness" value={num(sum.stiffness_kn_per_mm, 2)} suffix="kN/mm" simulated={sim}
            note={sum.stiffness_source ? `From ${sum.stiffness_source} deflection` : "Needs load and deflection in mm"} />
          <Tile label="Energy absorbed" value={num(sum.toughness_j)} suffix="J" simulated={sim} note="Area under load–deflection" />
          <Tile label="Temperature" value={num(sum.temperature_c)} suffix="°C" simulated={sim}
            note={sum.humidity_pct === null ? "Latest reading" : `Humidity ${num(sum.humidity_pct, 0)} %`} />
          <Tile label="Strain" value={num(sum.strain_ue, 0)} suffix="µε" simulated={sim}
            note={sum.pressure_bar === null ? "Latest reading" : `Jack pressure ${unit(sum.pressure_bar, "bar", 0)}`} />
        </>
      )}
    </div>
  );
}

export function Charts({ test, data }: { test: Test; data: Series }) {
  const { frames, readings, summary, reference } = data;
  const mmpp = test.mm_per_px;
  const sim = isSimulated(data);
  const hasLoad = frames.some((f) => f.load_kn !== null);
  // crack measures against load when there is one, otherwise against time
  const xOf = (f: (typeof frames)[number]) => (hasLoad ? f.load_kn : f.t);
  const xLabel = hasLoad ? "Load (kN)" : "Time (s)";
  const versus = hasLoad ? "load" : "time";
  const firstMarker = summary.first_crack_t === null ? [] : [{ x: summary.first_crack_t, label: "first crack" }];
  const reading = (key: "load_kn" | "temperature_c" | "humidity_pct") => readings.map((r) => ({ x: r.t, y: r[key] }));
  const sensorPairs = readings.filter((r) => r.load_kn !== null && r.deflection_mm !== null).map((r) => ({ x: r.deflection_mm, y: r.load_kn }));

  // only widths the camera can actually resolve: below that the number is blur
  const resolved = frames.filter((f) => (mmpp ? f.max_width_mm !== null : f.max_width_px >= summary.min_width_px));

  return (
    <div className="grid-2">
      <LineChart title="Load history" xLabel="Time (s)" yLabel="Load (kN)" area simulated={sim}
        markers={firstMarker} points={reading("load_kn")}
        refY={reference?.cracking_load_kn ? { value: reference.cracking_load_kn, label: "elastic cracking estimate" } : null}
        empty="No load readings. Import a CSV, enter values, or connect the sensor node." />
      <LineChart title={sensorPairs.length ? "Load–deflection (sensor)" : "Load–deflection (camera)"} simulated={sim}
        xLabel={sensorPairs.length || mmpp ? "Deflection (mm)" : "Deflection (px)"} yLabel="Load (kN)"
        points={sensorPairs.length ? sensorPairs : frames.map((f) => ({ x: mmpp ? f.camera_deflection_mm : f.camera_deflection_px, y: f.load_kn }))}
        empty="Needs load readings and frames with a baseline." />
      <LineChart title={`Number of cracks vs ${versus}`} xLabel={xLabel} yLabel="Cracks" step simulated={sim && hasLoad}
        points={frames.map((f) => ({ x: xOf(f), y: f.crack_count }))} />
      <LineChart title={`Total crack length vs ${versus}`} xLabel={xLabel} yLabel={mmpp ? "Length (mm)" : "Length (px)"} simulated={sim && hasLoad}
        points={frames.map((f) => ({ x: xOf(f), y: mmpp ? f.total_length_px * mmpp : f.total_length_px }))} />
      <LineChart title={`Max crack width vs ${versus}`} xLabel={xLabel} yLabel={mmpp ? "Width (mm)" : "Width (px)"} simulated={sim && hasLoad}
        points={resolved.map((f) => ({ x: xOf(f), y: mmpp ? f.max_width_mm : f.max_width_px }))}
        refY={mmpp ? { value: summary.service_limit_mm, label: "0.3 mm limit" } : null}
        empty={`No crack is wide enough yet for this camera to measure (under ${summary.min_width_px} px).`} />
      <LineChart title="Load vs strain" xLabel="Strain (µε)" yLabel="Load (kN)" simulated={sim}
        points={readings.map((r) => ({ x: r.strain_ue, y: r.load_kn }))} empty="No strain readings recorded." />
      <LineChart title="Mid-span deflection history (camera)" xLabel="Time (s)" yLabel={mmpp ? "Deflection (mm)" : "Deflection (px)"}
        markers={firstMarker} points={frames.map((f) => ({ x: f.t, y: mmpp ? f.camera_deflection_mm : f.camera_deflection_px }))} />
      <LineChart title="Temperature" xLabel="Time (s)" yLabel="°C" simulated={sim} points={reading("temperature_c")} empty="No temperature readings." />
      <LineChart title="Relative humidity" xLabel="Time (s)" yLabel="%" simulated={sim} points={reading("humidity_pct")} empty="No humidity readings." />
    </div>
  );
}

export function Overview({ test, data }: { test: Test; data: Series }) {
  return (
    <div className="stack">
      <Tiles test={test} data={data} />
      {test.analysis_mode === "sequence" ? <Charts test={test} data={data} /> : (
        <p className="muted">Surface inspection: each photograph is analysed on its own. Open Monitor to see the traced cracks and AI heatmap.</p>
      )}
    </div>
  );
}
