import { frameImage } from "../api";
import { Card } from "../components/ui";
import { DASH, clock, isSimulated, num, orientation, unit } from "../format";
import type { Crack, Series, Test } from "../types";

export function CrackTable({ test, data }: { test: Test; data: Series }) {
  const mmpp = test.mm_per_px;
  const sequence = test.analysis_mode === "sequence";
  const minPx = data.summary.min_width_px;
  if (!data.cracks.length) return <p className="muted">No cracks detected.</p>;

  const width = (c: Crack) => {
    if (c.faint) return DASH;
    if (c.width_mm !== null) return unit(c.width_mm, "mm", 2);
    if (!c.width_resolved) return mmpp ? `< ${num(minPx * mmpp, 2)} mm` : `< ${minPx} px`;
    return unit(c.width_px, "px");
  };

  type Column = [string, (c: Crack) => string, boolean?];
  const columns: Column[] = [
    ["ID", (c) => c.id],
    [sequence ? "Type" : "Orientation", (c) => orientation(c.kind, test.analysis_mode) + (c.faint ? " · faint" : "")],
    ["Angle", (c) => `${num(c.angle_deg, 0)}°`, true],
    [mmpp ? "Position (mm)" : "Position (px)", (c) => num(mmpp ? c.position_mm : c.position_px, 0), true],
    [mmpp ? "Length (mm)" : "Length (px)", (c) => num(mmpp ? c.length_mm : c.length_px, 0), true],
    ["Width", width, true],
  ];
  if (sequence) {
    columns.push(
      ["Top, share of depth", (c) => `${num(c.height_ratio * 100, 0)} %`, true],
      ["First seen", (c) => clock(c.first_seen_t), true],
      [isSimulated(data) ? "At load (simulated)" : "At load", (c) => unit(c.first_seen_load_kn, "kN"), true],
    );
  }

  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{columns.map(([name, , numeric]) => <th key={name} className={numeric ? "num" : ""}>{name}</th>)}</tr></thead>
        <tbody>
          {data.cracks.map((c) => (
            <tr key={c.id}>{columns.map(([name, get, numeric]) => <td key={name} className={numeric ? "num" : ""}>{get(c)}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Cracks({ test, data }: { test: Test; data: Series }) {
  const last = data.frames.at(-1);
  return (
    <div className="stack">
      <Card title="Crack register"
        aside={
          <div className="row no-print">
            {["cracks", "frames", "readings"].map((what) => (
              <a key={what} className="btn small" href={`/api/tests/${test.id}/export/${what}.csv`}>{what} CSV</a>
            ))}
          </div>
        }>
        <CrackTable test={test} data={data} />
        <p className="small muted">
          Widths under about {data.summary.min_width_px} image pixels cannot be measured by the camera and are shown as an upper bound.
          "Faint" marks are shallow enough to be stains: check them by eye. Lengths are typically within 12 % (inclined cracks read long). Confirm anything
          safety-relevant with a crack width gauge.
        </p>
      </Card>
      {last && (
        <Card title="Latest analysed frame">
          <img className="report-image" alt="Latest frame with cracks traced" src={frameImage(last.id, "cracks", test.revision)} />
        </Card>
      )}
    </div>
  );
}
