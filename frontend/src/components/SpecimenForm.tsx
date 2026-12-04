import { useState } from "react";
import type { TestFields } from "../types";

type Key = keyof TestFields;
type Field = [Key, string, "text" | "number" | [string, string][]];

const FIELDS: Field[] = [
  ["name", "Test name", "text"],
  ["specimen_id", "Specimen ID", "text"],
  ["operator", "Operator", "text"],
  ["analysis_mode", "Type", [["sequence", "Loading test (fixed camera)"], ["single", "Surface inspection (single photos)"]]],
  ["load_config", "Loading", [["four_point", "Four-point bending"], ["three_point", "Three-point bending"]]],
  ["fck_mpa", "Concrete grade fck (MPa)", "number"],
  ["width_mm", "Section width b (mm)", "number"],
  ["depth_mm", "Section depth D (mm)", "number"],
  ["span_mm", "Span between supports (mm)", "number"],
  ["shear_span_mm", "Support to load point (mm)", "number"],
  ["ram_diameter_mm", "Hydraulic ram diameter (mm)", "number"],
];
const TEXT_KEYS: Key[] = ["specimen_id", "operator", "notes"];

export function useSpecimenForm(initial: Partial<TestFields> = {}) {
  const [values, setValues] = useState<Record<string, string>>(() => {
    const out: Record<string, string> = { notes: initial.notes ?? "" };
    for (const [key, , type] of FIELDS) {
      out[key] = String(initial[key] ?? (Array.isArray(type) ? type[0][0] : ""));
    }
    return out;
  });
  const set = (key: string, value: string) => setValues((v) => ({ ...v, [key]: value }));

  /** The request body: empty text stays "", every other empty field becomes null. */
  const read = (): Partial<TestFields> => {
    const body: Record<string, unknown> = {};
    for (const [key, raw] of Object.entries(values)) {
      const text = raw.trim();
      const isNumber = FIELDS.some(([k, , t]) => k === key && t === "number");
      if (TEXT_KEYS.includes(key as Key)) body[key] = text;
      else if (text === "") body[key] = null;
      else body[key] = isNumber ? Number(text) : text;
    }
    return body as Partial<TestFields>;
  };

  const fields = (
    <>
      {FIELDS.map(([key, label, type]) => (
        <label key={key}>
          {label}
          {Array.isArray(type) ? (
            <select value={values[key]} onChange={(e) => set(key, e.target.value)}>
              {type.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
            </select>
          ) : (
            <input type={type} step="any" required={key === "name"} value={values[key]} onChange={(e) => set(key, e.target.value)} />
          )}
        </label>
      ))}
      <label className="wide">
        Notes
        <textarea value={values.notes} onChange={(e) => set("notes", e.target.value)} />
      </label>
    </>
  );
  return { fields, read };
}
