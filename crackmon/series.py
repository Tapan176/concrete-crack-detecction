"""Combine all analysed frames and sensor readings of a test into one history.

Cracks do not heal, so in sequence mode the crack map is cumulative. A pixel is
"confirmed" once it has been detected in two frames; single-frame hits are
treated as noise, except in the newest frame where there has been no chance to
see them twice (shown as unconfirmed).
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from . import mechanics
from .analysis import detect_params
from .store import READING_FIELDS, Store
from .vision.cracks import measure

SERVICE_WIDTH_LIMIT_MM = 0.3  # IS 456:2000 cl. 35.3.2
# Below this many image pixels the measured width is set by camera blur, not by
# the crack.
MIN_RESOLVABLE_WIDTH_PX = 5.0
FAILURE_DROP = 0.15
_DILATE = np.ones((5, 5), np.uint8)

_cache: dict[tuple[str, int], tuple[int, dict, np.ndarray | None]] = {}
_lock = threading.Lock()


def interpolate(readings: list[dict], key: str, ts: float, slack: float = 5.0) -> float | None:
    pts = [(r["ts"], r[key]) for r in readings if r.get(key) is not None]
    if not pts or ts < pts[0][0] - slack or ts > pts[-1][0] + slack:
        return None
    return float(np.interp(ts, [p[0] for p in pts], [p[1] for p in pts]))


def _fill_load(test: dict, readings: list[dict]) -> list[dict]:
    ram = test.get("ram_diameter_mm")
    for r in readings:
        if r["load_kn"] is None and r["pressure_bar"] is not None and ram:
            r["load_kn"] = mechanics.load_from_pressure(r["pressure_bar"], ram)
    return readings


def _load_mask(store: Store, tid: int, frame: dict) -> np.ndarray | None:
    path = store.frame_path(tid, frame["id"], "mask.png")
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None


def _match_width(cumulative: dict, frame_cracks: list[dict]) -> float:
    cx, cy, cw, ch = cumulative["bbox"]
    best = 0.0
    for c in frame_cracks:
        x, y, w, h = c["bbox"]
        if x < cx + cw and cx < x + w and y < cy + ch and cy < y + h:
            best = max(best, c["width_px"])
    return best


def build(store: Store, test: dict) -> tuple[dict, np.ndarray | None]:
    """Return (series, first-seen map). The map holds the index into
    series['frames'] at which each crack pixel first appeared, or -1."""
    key = (str(store.dir), test["id"])
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == test["revision"]:
            return hit[1], hit[2]
    series, first = _build(store, test)
    with _lock:
        _cache[key] = (test["revision"], series, first)
    return series, first


def _build(store: Store, test: dict) -> tuple[dict, np.ndarray | None]:
    tid, mode = test["id"], test["analysis_mode"]
    frames = store.list_frames(tid)
    readings = _fill_load(test, store.list_readings(tid))
    baseline_id = test.get("baseline_frame_id")
    mmpp = test.get("mm_per_px")

    stamps = [f["ts"] for f in frames] + [r["ts"] for r in readings]
    base_frame = next((f for f in frames if f["id"] == baseline_id), None)
    t0 = base_frame["ts"] if base_frame else (min(stamps) if stamps else test["created_at"])

    analysed = [f for f in frames if f["result"] and f["id"] != baseline_id]
    masks = {f["id"]: m for f in analysed if (m := _load_mask(store, tid, f)) is not None}
    # masks from an older region of interest cannot be combined with newer ones
    if analysed and masks:
        shape = masks[max(masks)].shape
        masks = {k: m for k, m in masks.items() if m.shape == shape}
        analysed = [f for f in analysed if f["id"] in masks]

    envelope = confirmed = first = None
    if mode == "sequence" and analysed:
        shape = masks[analysed[0]["id"]].shape
        hits = np.zeros(shape, np.int32)
        for f in analysed:
            hits += cv2.dilate(masks[f["id"]], _DILATE) > 0
        confirmed = hits >= (2 if len(analysed) > 1 else 1)
        envelope = np.zeros(shape, np.uint8)
        first = np.full(shape, -1, np.int32)

    out_frames = []
    for i, f in enumerate(analysed):
        r = f["result"]
        entry = {
            "id": f["id"],
            "t": round(f["ts"] - t0, 2),
            "source": f["source"],
            "load_kn": interpolate(readings, "load_kn", f["ts"]),
            "sensor_deflection_mm": interpolate(readings, "deflection_mm", f["ts"]),
            "camera_deflection_px": r.get("deflection_px"),
            "camera_deflection_mm": r["deflection_px"] * mmpp if mmpp and r.get("deflection_px") is not None else None,
            "warnings": r.get("warnings", []),
        }
        if envelope is not None:
            mask = masks[f["id"]]
            accept = confirmed if i < len(analysed) - 1 else np.ones_like(confirmed)
            new = (mask > 0) & accept
            first[new & (first < 0)] = i
            envelope[new] = 255
            params = detect_params(test.get("setup") or {}, mode, envelope.shape)
            cum, _ = measure(envelope, params)
            s = r["scale"]
            entry["crack_count"] = len(cum)
            entry["total_length_px"] = round(sum(c.length_px for c in cum) / s, 1)
        else:
            entry["crack_count"] = r["crack_count"]
            entry["total_length_px"] = r["total_length_px"]
        entry["max_width_px"] = r["max_width_px"]
        entry["max_width_mm"] = (
            r["max_width_px"] * mmpp
            if mmpp and r["max_width_px"] >= MIN_RESOLVABLE_WIDTH_PX
            else None
        )
        out_frames.append(entry)

    cracks = _crack_table(test, analysed, masks, envelope, first, out_frames)
    summary = _summary(test, out_frames, cracks, readings, analysed)

    series = {
        "t0": t0,
        "frames": out_frames,
        "readings": [{"t": round(r["ts"] - t0, 2), "source": r["source"], **{k: r[k] for k in READING_FIELDS}} for r in readings],
        "cracks": cracks,
        "summary": summary,
        "reference": mechanics.beam_reference(test),
    }
    return series, first


def _crack_table(test, analysed, masks, envelope, first, out_frames) -> list[dict]:
    if not analysed:
        return []
    mmpp = test.get("mm_per_px")
    latest = analysed[-1]["result"]
    scale = latest["scale"]
    roi_w, roi_h = latest["roi"][2], latest["roi"][3]

    if envelope is None:  # single mode: report the newest photograph only
        rows = [dict(c) for c in latest["cracks"]]
        indices = [len(analysed) - 1] * len(rows)
    else:
        params = detect_params(test.get("setup") or {}, "sequence", envelope.shape)
        found, kept = measure(envelope, params)
        n, labels = cv2.connectedComponents(kept)
        rows, indices = [], []
        for c in found:
            x, y, w, h = c.bbox
            box = first[y : y + h, x : x + w][(kept[y : y + h, x : x + w] > 0)]
            box = box[box >= 0]
            d = c.as_dict()
            for k in ("length_px", "cx", "cy", "top_y", "bottom_y"):
                d[k] = round(d[k] / scale, 2)
            d["bbox"] = [int(round(v / scale)) for v in d["bbox"]]
            d["width_px"] = max((_match_width(d, f["result"]["cracks"]) for f in analysed), default=0)
            rows.append(d)
            indices.append(int(box.min()) if box.size else len(analysed) - 1)

    table = []
    for row, idx in zip(rows, indices):
        seen = out_frames[idx]
        faint = row.get("faint", False)
        # the width of a faint mark is not a crack width
        resolved = row["width_px"] >= MIN_RESOLVABLE_WIDTH_PX and not faint
        table.append(
            {
                "kind": row["kind"],
                "angle_deg": row["angle_deg"],
                "position_px": row["cx"],
                "position_fraction": round(row["cx"] / roi_w, 3),
                "position_mm": round(row["cx"] * mmpp, 1) if mmpp else None,
                "length_px": row["length_px"],
                "length_mm": round(row["length_px"] * mmpp, 1) if mmpp else None,
                "width_px": row["width_px"],
                "width_resolved": resolved,
                "faint": faint,
                "width_mm": round(row["width_px"] * mmpp, 3) if mmpp and resolved else None,
                # share of the section depth above the tension (bottom) face
                "height_ratio": round(min(1.0, max(0.0, (roi_h - row["top_y"]) / roi_h)), 3),
                "first_seen_t": seen["t"],
                "first_seen_load_kn": seen["load_kn"],
                "first_seen_frame_id": seen["id"],
                "bbox": row["bbox"],
            }
        )
    table.sort(key=lambda c: c["position_px"])
    for i, c in enumerate(table, 1):
        c["id"] = f"C{i}"
    return table


def _summary(test, frames, cracks, readings, analysed) -> dict:
    mmpp = test.get("mm_per_px")
    loads = [(r["ts"], r["load_kn"]) for r in readings if r["load_kn"] is not None]
    peak_ts, peak = max(loads, key=lambda p: p[1])[0:2] if loads else (None, None)
    failed = bool(loads and peak and peak > 0 and loads[-1][1] < (1 - FAILURE_DROP) * peak)

    cracked = [f for f in frames if f["crack_count"] > 0]
    first = cracked[0] if cracked and test["analysis_mode"] == "sequence" else None

    # prefer the dial gauge / LVDT; fall back to the camera estimate
    pairs = [(r["deflection_mm"], r["load_kn"]) for r in readings if r["deflection_mm"] is not None and r["load_kn"] is not None]
    deflection_source = "sensor" if pairs else None
    if not pairs:
        pairs = [(f["camera_deflection_mm"], f["load_kn"]) for f in frames if f["camera_deflection_mm"] is not None and f["load_kn"] is not None]
        deflection_source = "camera" if pairs else None

    widths = [c["width_mm"] for c in cracks if c["width_mm"] is not None]
    floor_mm = None
    if mmpp and analysed:
        floor_mm = MIN_RESOLVABLE_WIDTH_PX * mmpp
    if not cracks:
        service = "no_cracks"
    # a width the camera can resolve and that is over the limit counts even when
    # the camera is too coarse to prove that a crack is within it
    elif widths and max(widths) > SERVICE_WIDTH_LIMIT_MM:
        service = "exceeds"
    elif floor_mm is not None and floor_mm <= SERVICE_WIDTH_LIMIT_MM:
        service = "within"
    else:
        service = "unverifiable"

    def latest(key):
        return next((r[key] for r in reversed(readings) if r[key] is not None), None)

    ref = mechanics.beam_reference(test)
    sensor_defl = [r["deflection_mm"] for r in readings if r["deflection_mm"] is not None]
    cam_mm = [f["camera_deflection_mm"] for f in frames if f["camera_deflection_mm"] is not None]
    cam_px = [f["camera_deflection_px"] for f in frames if f["camera_deflection_px"] is not None]
    return {
        "frame_count": len(frames),
        "crack_count": len(cracks),
        "by_kind": {k: sum(1 for c in cracks if c["kind"] == k) for k in ("flexural", "shear", "longitudinal")},
        "total_length_px": round(sum(c["length_px"] for c in cracks), 1),
        "total_length_mm": round(sum(c["length_mm"] for c in cracks), 1) if mmpp else None,
        "max_width_mm": max(widths) if widths else None,
        "width_floor_mm": floor_mm,
        "serviceability": service,
        "service_limit_mm": SERVICE_WIDTH_LIMIT_MM,
        "min_width_px": MIN_RESOLVABLE_WIDTH_PX,
        "first_crack_t": first["t"] if first else None,
        "first_crack_load_kn": first["load_kn"] if first else None,
        "peak_load_kn": peak,
        "latest_load_kn": loads[-1][1] if loads else None,
        "peak_passed": failed,
        "peak_stress_mpa": peak * ref["stress_mpa_per_kn"] if ref and peak is not None else None,
        "max_deflection_mm": max(sensor_defl) if sensor_defl else (max(cam_mm) if cam_mm else None),
        "max_deflection_px": max(cam_px) if cam_px else None,
        "deflection_source": "sensor" if sensor_defl else ("camera" if cam_mm or cam_px else None),
        "stiffness_kn_per_mm": mechanics.stiffness_kn_per_mm(pairs),
        "toughness_j": mechanics.toughness_joule(pairs),
        "stiffness_source": deflection_source,
        "temperature_c": latest("temperature_c"),
        "humidity_pct": latest("humidity_pct"),
        "strain_ue": latest("strain_ue"),
        "pressure_bar": latest("pressure_bar"),
        "data_sources": sorted({r["source"] for r in readings}),
    }
