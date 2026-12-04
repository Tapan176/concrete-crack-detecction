"""Follow the beam from the unloaded baseline frame to a loaded frame.

A beam in flexure moves almost purely vertically, and by a different amount at
each position along the span. We measure that shift column strip by column
strip, fit a smooth curve, and use it twice:

* to warp the loaded frame back onto the baseline, so that marks that were
  already there (grid lines, holes, stains) cancel out;
* as a camera-based deflection curve.

Rigid camera movement is absorbed too, because deflection is measured relative
to the straight line joining the two ends of the region of interest.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Alignment:
    aligned: np.ndarray  # current frame resampled into baseline ROI coordinates
    dx: float  # global horizontal camera shift, px
    shift_y: np.ndarray  # per-column vertical shift of the beam, px (+ is down)
    deflection: np.ndarray  # shift_y minus the end-to-end line, px (+ is sag)
    quality: float  # median match score of the strips used, 0..1


def _subpixel(scores: np.ndarray, i: int) -> float:
    if i <= 0 or i >= len(scores) - 1:
        return float(i)
    a, b, c = scores[i - 1], scores[i], scores[i + 1]
    denom = a - 2 * b + c
    return float(i) if abs(denom) < 1e-9 else i + 0.5 * (a - c) / denom


def _robust_polyfit(x: np.ndarray, y: np.ndarray, w: np.ndarray, deg: int) -> np.ndarray:
    keep = np.ones(len(x), bool)
    coeffs = np.polyfit(x, y, deg, w=w)
    for _ in range(4):
        resid = y - np.polyval(coeffs, x)
        scale = max(1.4826 * np.median(np.abs(resid[keep])), 0.5)
        keep = np.abs(resid) < 3 * scale
        if keep.sum() <= deg + 2:
            break
        coeffs = np.polyfit(x[keep], y[keep], deg, w=w[keep])
    return coeffs


def align(baseline_gray: np.ndarray, current_gray: np.ndarray, roi: tuple[int, int, int, int]) -> Alignment:
    """roi is (x, y, width, height) in baseline pixel coordinates."""
    if baseline_gray.shape != current_gray.shape:
        current_gray = cv2.resize(current_gray, baseline_gray.shape[::-1], interpolation=cv2.INTER_AREA)
    H, W = baseline_gray.shape
    x0, y0, w, h = roi

    search = int(max(12, 0.12 * H))
    (dx, _), _ = cv2.phaseCorrelate(baseline_gray.astype(np.float32), current_gray.astype(np.float32))
    if abs(dx) > 0.1 * W:  # implausible: treat as a failed estimate
        dx = 0.0

    pad = search + 2
    padded = cv2.copyMakeBorder(current_gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    strip = int(max(8, w // 40))
    centres, shifts, scores = [], [], []
    for sx in range(0, w - strip + 1, max(1, strip // 2)):
        template = baseline_gray[y0 : y0 + h, x0 + sx : x0 + sx + strip]
        if template.std() < 3:
            continue
        cx = int(round(x0 + sx + dx)) + pad
        cx = int(np.clip(cx, 0, padded.shape[1] - strip))
        column = padded[y0 + pad - search : y0 + h + pad + search, cx : cx + strip]
        if column.shape[0] < h or column.shape[1] != strip:
            continue
        res = cv2.matchTemplate(column, template, cv2.TM_CCOEFF_NORMED)[:, 0]
        best = int(np.argmax(res))
        centres.append(sx + strip / 2)
        shifts.append(_subpixel(res, best) - search)
        scores.append(max(float(res[best]), 0.0))

    xs = np.arange(w, dtype=np.float64)
    if len(centres) >= 8:
        c, s, q = np.array(centres), np.array(shifts), np.array(scores)
        good = q > 0.4
        if good.sum() < 8:
            good = np.ones_like(good)
        t = c / w  # normalised to keep the quartic fit well conditioned
        coeffs = _robust_polyfit(t[good], s[good], q[good] + 1e-3, deg=4)
        lo, hi = c[good].min(), c[good].max()
        shift_y = np.polyval(coeffs, np.clip(xs, lo, hi) / w)  # never extrapolate
        quality = float(np.median(q[good]))
    else:
        shift_y, quality = np.zeros(w), 0.0

    edge = max(1, w // 25)
    left, right = np.median(shift_y[:edge]), np.median(shift_y[-edge:])
    deflection = shift_y - np.linspace(left, right, w)

    map_x = np.tile((xs + x0 + dx).astype(np.float32), (h, 1))
    map_y = (np.arange(h, dtype=np.float32)[:, None] + y0 + shift_y[None, :].astype(np.float32))
    aligned = cv2.remap(current_gray, map_x, map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Alignment(aligned, float(dx), shift_y, deflection, quality)
