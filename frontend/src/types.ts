// Shapes returned by crackmon/api.py and crackmon/series.py.
export type Mode = "sequence" | "single";
export type LoadConfig = "four_point" | "three_point";
export type Kind = "flexural" | "shear" | "longitudinal";
export type Rect = [number, number, number, number];

export interface Setup {
  roi?: Rect | null;
  exclusions?: Rect[];
  edge_margin?: number | null;
  min_contrast?: number | null;
  sensitivity?: number | null;
  min_length_px?: number | null;
  line_width_px?: number | null;
}

export interface TestFields {
  name: string;
  specimen_id: string;
  operator: string;
  notes: string;
  status: "active" | "completed";
  analysis_mode: Mode;
  load_config: LoadConfig;
  fck_mpa: number | null;
  width_mm: number | null;
  depth_mm: number | null;
  span_mm: number | null;
  shear_span_mm: number | null;
  ram_diameter_mm: number | null;
  mm_per_px: number | null;
  setup: Setup | null;
  baseline_frame_id: number | null;
}

export interface TestSummaryRow extends TestFields {
  id: number;
  created_at: number;
  is_demo: number | boolean;
  revision: number;
  frame_count: number;
}

export interface FrameInfo {
  id: number;
  ts: number;
  source: string;
  width: number;
  height: number;
  analysed: boolean;
  crack_count: number | null;
}

export interface Test extends Omit<TestSummaryRow, "frame_count"> {
  frames: FrameInfo[];
}

export interface SeriesFrame {
  id: number;
  t: number;
  source: string;
  load_kn: number | null;
  sensor_deflection_mm: number | null;
  camera_deflection_px: number | null;
  camera_deflection_mm: number | null;
  warnings: string[];
  crack_count: number;
  total_length_px: number;
  max_width_px: number;
  max_width_mm: number | null;
}

export interface Reading {
  t: number;
  source: string;
  load_kn: number | null;
  pressure_bar: number | null;
  deflection_mm: number | null;
  strain_ue: number | null;
  temperature_c: number | null;
  humidity_pct: number | null;
}

export interface Crack {
  id: string;
  kind: Kind;
  angle_deg: number;
  position_px: number;
  position_fraction: number;
  position_mm: number | null;
  length_px: number;
  length_mm: number | null;
  width_px: number;
  width_resolved: boolean;
  width_mm: number | null;
  faint: boolean;
  height_ratio: number;
  first_seen_t: number;
  first_seen_load_kn: number | null;
  first_seen_frame_id: number;
  bbox: Rect;
}

export interface Summary {
  frame_count: number;
  crack_count: number;
  by_kind: Record<Kind, number>;
  total_length_px: number;
  total_length_mm: number | null;
  max_width_mm: number | null;
  width_floor_mm: number | null;
  min_width_px: number;
  serviceability: "no_cracks" | "exceeds" | "within" | "unverifiable";
  service_limit_mm: number;
  first_crack_t: number | null;
  first_crack_load_kn: number | null;
  peak_load_kn: number | null;
  latest_load_kn: number | null;
  peak_passed: boolean;
  peak_stress_mpa: number | null;
  max_deflection_mm: number | null;
  max_deflection_px: number | null;
  deflection_source: "sensor" | "camera" | null;
  stiffness_kn_per_mm: number | null;
  toughness_j: number | null;
  stiffness_source: "sensor" | "camera" | null;
  temperature_c: number | null;
  humidity_pct: number | null;
  strain_ue: number | null;
  pressure_bar: number | null;
  data_sources: string[];
}

export interface Reference {
  section_modulus_mm3: number;
  lever_arm_mm: number;
  stress_mpa_per_kn: number;
  rupture_modulus_mpa?: number;
  cracking_moment_knm?: number;
  cracking_load_kn?: number;
}

export interface Series {
  t0: number;
  frames: SeriesFrame[];
  readings: Reading[];
  cracks: Crack[];
  summary: Summary;
  reference: Reference | null;
}

export interface LiveStatus {
  running: boolean;
  test_id: number;
  interval: number;
  frames_analysed: number;
  recording: string | null;
  error: string | null;
}

export interface ServerStatus {
  version: string;
  model_loaded: boolean;
  model_kind: "onnx" | "roboflow" | null;
  live: LiveStatus | null;
}

export interface Job {
  id: number;
  status: "running" | "done" | "failed";
  done: number;
  total: number;
  error: string | null;
}
