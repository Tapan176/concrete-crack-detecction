"""Analyse one frame of a test.

Two modes:
  sequence  fixed camera, unloaded baseline frame; only new dark lines count.
  single    independent close-up photographs; the CNN rejects false positives.

Masks and heatmaps are stored in "ROI space": the region of interest in
baseline coordinates, scaled by `scale`. Reported lengths are in original
image pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .vision.alignment import align
from .vision.cracks import Crack, DetectParams, crack_mask, measure

CNN_GATE = 0.4
DEFAULT_EDGE_MARGIN = 0.09
# Single photographs have no baseline to subtract stains with. On the samples,
# cracks dip 40+ grey levels below the surface and spurious marks mostly 9-30.
FAINT_DEPTH = 30.0


@dataclass
class FrameAnalysis:
    result: dict
    mask: np.ndarray
    heat: np.ndarray | None


def clamp_roi(roi, width: int, height: int) -> tuple[int, int, int, int]:
    if not roi:
        return 0, 0, width, height
    x, y, w, h = (int(round(v)) for v in roi)
    x, y = max(0, min(x, width - 16)), max(0, min(y, height - 16))
    return x, y, max(16, min(w, width - x)), max(16, min(h, height - y))


def detect_params(setup: dict, mode: str, shape: tuple[int, int]) -> DetectParams:
    p = DetectParams()
    if mode == "sequence":
        p.min_contrast, p.sensitivity, p.min_length_px, p.line_width_px = 6.0, 3.5, 12.0, 9
    else:
        p.min_contrast, p.sensitivity, p.line_width_px = 9.0, 4.0, 25
        p.min_length_px = max(14.0, 0.03 * max(shape))
        p.faint_depth = FAINT_DEPTH
    for key in ("min_contrast", "sensitivity", "min_length_px", "line_width_px"):
        if setup.get(key):
            setattr(p, key, type(getattr(p, key))(setup[key]))
    return p


def valid_region(shape, setup: dict, roi, scale: float, mode: str) -> np.ndarray:
    h, w = shape
    margin = setup.get("edge_margin")
    if margin is None:
        margin = DEFAULT_EDGE_MARGIN if mode == "sequence" else 0.0
    m = int(round(h * margin))
    side = 4 if mode == "sequence" else 0
    valid = np.zeros((h, w), bool)
    valid[m : h - m, side : w - side] = True
    x0, y0 = roi[0], roi[1]
    for ex, ey, ew, eh in setup.get("exclusions", []):
        u0, v0 = int((ex - x0) * scale), int((ey - y0) * scale)
        u1, v1 = int((ex - x0 + ew) * scale), int((ey - y0 + eh) * scale)
        valid[max(v0, 0) : max(v1, 0), max(u0, 0) : max(u1, 0)] = False
    return valid


def _to_original_units(c: Crack, s: float) -> dict:
    d = c.as_dict()
    for key in ("length_px", "width_px", "mean_width_px", "cx", "cy", "top_y", "bottom_y"):
        d[key] = round(d[key] / s, 2)
    d["bbox"] = [int(round(v / s)) for v in d["bbox"]]
    return d


def _cnn_heat(classifier, gray: np.ndarray, colour: np.ndarray | None, valid: np.ndarray, mode: str) -> np.ndarray:
    """Heatmap restricted to rows that are inside the valid face: tiles that
    include the beam's top or bottom edge make the model report a crack."""
    heat = np.zeros(gray.shape, np.float32)
    rows = np.where(valid.any(axis=1))[0]
    if rows.size < 32:
        return heat
    top, bottom = rows[0], rows[-1] + 1
    image = colour if colour is not None else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    face = image[top:bottom]
    if mode == "sequence":
        tile = min(face.shape[0], 480)
    else:
        tile = min(max(max(face.shape[:2]) // 10, 224), 480)
    heat[top:bottom] = classifier.heatmap(face, tile)
    return heat


def analyse(frame_bgr: np.ndarray, baseline_bgr: np.ndarray | None, test: dict, classifier=None) -> FrameAnalysis:
    setup, mode = test.get("setup") or {}, test.get("analysis_mode", "sequence")
    warnings: list[str] = []
    if mode == "sequence" and baseline_bgr is None:
        raise ValueError("sequence analysis needs a baseline frame")

    ref = baseline_bgr if mode == "sequence" else frame_bgr
    H, W = ref.shape[:2]
    roi = clamp_roi(setup.get("roi"), W, H)
    x, y, w, h = roi
    scale = min(1.0, config.PROCESS_MAX_SIDE / max(w, h))
    size = (max(16, int(round(w * scale))), max(16, int(round(h * scale))))

    def shrink(img):
        return img if scale == 1.0 else cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    alignment = None
    base_small = colour_small = None
    if mode == "sequence":
        if frame_bgr.shape[:2] != (H, W):
            warnings.append("Frame size differs from baseline; it was resized.")
            frame_bgr = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)
        base_gray = cv2.cvtColor(baseline_bgr, cv2.COLOR_BGR2GRAY)
        alignment = align(base_gray, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), roi)
        full_gray = alignment.aligned
        gray = shrink(full_gray)
        base_small = shrink(base_gray[y : y + h, x : x + w])
        if alignment.quality < 0.6:
            warnings.append("Weak alignment with the baseline: check that the camera and region of interest are unchanged.")
    else:
        full_gray = cv2.cvtColor(frame_bgr[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        colour_small = shrink(frame_bgr[y : y + h, x : x + w])
        gray = cv2.cvtColor(colour_small, cv2.COLOR_BGR2GRAY)

    params = detect_params(setup, mode, gray.shape)
    valid = valid_region(gray.shape, setup, roi, scale, mode)
    mask = crack_mask(gray, params, base_small, valid)
    cracks, mask = measure(mask, params, full_gray, scale)

    heat = None
    if classifier is not None:
        heat = _cnn_heat(classifier, gray, colour_small, valid, mode)
        if mode == "single" and cracks:
            n, labels = cv2.connectedComponents(mask)
            gated = np.zeros_like(mask)
            for i in range(1, n):
                component = labels == i
                if heat[component].mean() > CNN_GATE:
                    gated[component] = 255
            cracks, mask = measure(gated, params, full_gray, scale)
    elif mode == "single":
        warnings.append("Model not installed: detections are unfiltered and include false positives.")

    result = {
        "mode": mode,
        "roi": list(roi),
        "scale": scale,
        "cracks": [_to_original_units(c, scale) for c in cracks],
        "crack_count": len(cracks),
        "total_length_px": round(sum(c.length_px for c in cracks) / scale, 1),
        "max_width_px": round(max((c.width_px for c in cracks if not c.faint), default=0) / scale, 2),
        "ai_max": None if heat is None else round(float(heat.max()), 3),
        "warnings": warnings,
        "deflection_px": None,
    }
    if alignment is not None:
        defl = alignment.deflection
        peak = int(np.argmax(np.abs(defl)))
        step = max(1, len(defl) // 64)
        result.update(
            deflection_px=round(float(defl[peak]), 2),
            deflection_at_px=peak,
            deflection_curve=[[int(i), round(float(defl[i]), 2)] for i in range(0, len(defl), step)],
            camera_dx=round(alignment.dx, 2),
            shift_curve=[[int(i), round(float(alignment.shift_y[i]), 2)] for i in range(0, len(defl), step)],
            align_quality=round(alignment.quality, 3),
        )

    heat8 = None if heat is None else (heat * 255).astype(np.uint8)
    return FrameAnalysis(result=result, mask=mask, heat=heat8)
