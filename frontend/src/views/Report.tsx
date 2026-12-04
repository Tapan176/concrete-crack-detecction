// A printable record of the whole test (use the browser's "Save as PDF").
import { frameImage } from "../api";
import { Card, Stats } from "../components/ui";
import { DASH, num, unit } from "../format";
import type { Series, Test } from "../types";
import { CrackTable } from "./Cracks";
import { Charts, Tiles } from "./Overview";

export function Report({ test, data }: { test: Test; data: Series }) {
  const last = data.frames.at(-1);
  const sequence = test.analysis_mode === "sequence";
  return (
    <div className="stack">
      <div className="row end no-print">
        <button type="button" className="btn primary" onClick={() => window.print()}>Print / save as PDF</button>
      </div>
      <Card title="Specimen and set-up">
        <Stats rows={[
          ["Test", test.name],
          ["Specimen", test.specimen_id || DASH],
          ["Operator", test.operator || DASH],
          ["Date", new Date(data.t0 * 1000).toLocaleString()],
          ["Loading", !sequence ? "Surface inspection" : test.load_config === "three_point" ? "Three-point bending" : "Four-point bending"],
          ["Section b × D", test.width_mm && test.depth_mm ? `${num(test.width_mm, 0)} × ${num(test.depth_mm, 0)} mm` : DASH],
          ["Span", unit(test.span_mm, "mm", 0)],
          ["Concrete grade fck", unit(test.fck_mpa, "MPa", 0)],
          ["Calibration", test.mm_per_px ? `${num(test.mm_per_px, 3)} mm per pixel` : "Not calibrated"],
          ["Reading sources", data.summary.data_sources.join(", ") || DASH],
        ]} />
        {test.notes && <p className="small">{test.notes}</p>}
      </Card>
      <Tiles test={test} data={data} />
      {last && (
        <Card title="Final crack pattern">
          <img className="report-image" alt="Final crack pattern" src={frameImage(last.id, sequence ? "firstseen" : "cracks", test.revision)} />
        </Card>
      )}
      {sequence && <Charts test={test} data={data} />}
      <Card title="Crack register"><CrackTable test={test} data={data} /></Card>
      <p className="small muted">
        Automated image analysis. Stress and cracking-load values are elastic estimates on the gross section. Not a certified test result.
      </p>
    </div>
  );
}
