import type { Kind, Mode, Series, SeriesFrame, Test } from "./types";

export const DASH = "—";

export function num(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return DASH;
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

export const unit = (value: number | null | undefined, suffix: string, digits = 1) =>
  value === null || value === undefined ? DASH : `${num(value, digits)} ${suffix}`;

export function clock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return DASH;
  const sign = seconds < 0 ? "-" : "";
  const total = Math.round(Math.abs(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = String(total % 60).padStart(2, "0");
  return hours ? `${sign}${hours}:${String(minutes).padStart(2, "0")}:${secs}` : `${sign}${minutes}:${secs}`;
}

// One-hue ramp, light (early) to dark (late). Keep in step with load_colour in crackmon/render.py.
const RAMP = [[249, 162, 108], [224, 86, 26], [122, 34, 4]];

export function rampColour(fraction: number): string {
  const f = Math.min(1, Math.max(0, fraction)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(f));
  return `rgb(${RAMP[i].map((a, k) => Math.round(a + (RAMP[i + 1][k] - a) * (f - i))).join(",")})`;
}

export const rampCss = `linear-gradient(90deg, ${RAMP.map((c) => `rgb(${c.join(",")})`).join(",")})`;

export const isSimulated = (data: Series) => data.readings.some((r) => r.source === "simulated");

/** Without a loading axis, "flexural" and "shear" mean nothing: describe the orientation. */
export function orientation(kind: Kind, mode: Mode): string {
  if (mode === "sequence") return kind;
  return { flexural: "vertical", shear: "inclined", longitudinal: "horizontal" }[kind];
}

/** The widest crack of one frame, never quoting a width the camera cannot resolve. */
export function frameWidth(frame: SeriesFrame, test: Test, minPx: number): string {
  if (frame.max_width_mm !== null) return unit(frame.max_width_mm, "mm", 2);
  if (!frame.max_width_px) return DASH;
  if (frame.max_width_px < minPx) return test.mm_per_px ? `< ${num(minPx * test.mm_per_px, 2)} mm` : `< ${minPx} px`;
  return unit(frame.max_width_px, "px");
}
