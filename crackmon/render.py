"""Draw analysis layers on top of the original frame."""
from __future__ import annotations

import cv2
import numpy as np


def roi_to_frame(layer: np.ndarray, result: dict, width: int, height: int, nearest: bool = True) -> np.ndarray:
    """Place a ROI-space layer back onto the original frame, following the
    measured beam shift."""
    x, y, w, h = result["roi"]
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    layer = cv2.resize(layer, (w, h), interpolation=interp)
    dx = result.get("camera_dx") or 0.0
    xs = np.arange(width, dtype=np.float32)
    u = xs - x - dx
    curve = result.get("shift_curve")
    shift = np.interp(u, [p[0] for p in curve], [p[1] for p in curve]) if curve else np.zeros(width)
    map_x = np.tile(u, (height, 1)).astype(np.float32)
    map_y = (np.arange(height, dtype=np.float32)[:, None] - y - shift[None, :]).astype(np.float32)
    return cv2.remap(layer, map_x, map_y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _thicken(mask: np.ndarray, width: int) -> np.ndarray:
    k = max(1, int(round(width / 640))) * 2 + 1
    return cv2.dilate(mask, np.ones((k, k), np.uint8))


def _blend(frame: np.ndarray, colour: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None].astype(np.float32)
    return (frame * (1 - a) + colour * a).astype(np.uint8)


def draw_cracks(frame: np.ndarray, mask: np.ndarray, result: dict) -> np.ndarray:
    H, W = frame.shape[:2]
    placed = _thicken(roi_to_frame(mask, result, W, H), W)
    out = frame.copy()
    out[placed > 0] = (40, 30, 230)
    draw_roi(out, result)
    return out


def draw_roi(frame: np.ndarray, result: dict) -> None:
    x, y, w, h = result["roi"]
    dx = result.get("camera_dx") or 0.0
    curve = result.get("shift_curve") or [[0, 0], [w - 1, 0]]
    top = np.array([[x + dx + u, y + s] for u, s in curve], np.int32)
    bottom = np.array([[x + dx + u, y + h + s] for u, s in curve], np.int32)
    cv2.polylines(frame, [top, bottom], False, (230, 190, 60), 1, cv2.LINE_AA)


def draw_heat(frame: np.ndarray, heat: np.ndarray, result: dict) -> np.ndarray:
    H, W = frame.shape[:2]
    placed = roi_to_frame(heat, result, W, H, nearest=False).astype(np.float32) / 255.0
    colour = cv2.applyColorMap((placed * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return _blend(frame, colour, np.clip(placed * 1.2, 0, 0.65))


def draw_density(frame: np.ndarray, mask: np.ndarray, result: dict) -> np.ndarray:
    """Where cracking is concentrated, normalised to the densest spot."""
    sigma = max(4.0, mask.shape[1] / 45)
    density = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), sigma)
    if density.max() > 0:
        density /= density.max()
    return draw_heat(frame, (density * 255).astype(np.uint8), result)


def load_colour(fraction: float) -> tuple[int, int, int]:
    """One-hue orange ramp, light (early) to dark (late), as BGR. Keep in step
    with RAMP in frontend/src/format.ts."""
    stops = [(0.0, (249, 162, 108)), (0.5, (224, 86, 26)), (1.0, (122, 34, 4))]
    f = min(1.0, max(0.0, fraction))
    for (f0, c0), (f1, c1) in zip(stops, stops[1:]):
        if f <= f1:
            t = (f - f0) / (f1 - f0)
            r, g, b = (round(a + (z - a) * t) for a, z in zip(c0, c1))
            return b, g, r
    r, g, b = stops[-1][1]
    return b, g, r


def draw_first_seen(frame: np.ndarray, first: np.ndarray, fractions: list[float], result: dict, upto: int) -> np.ndarray:
    """Colour each crack pixel by how far into the test it first appeared."""
    H, W = frame.shape[:2]
    out = frame.copy()
    for i in range(upto + 1):
        layer = ((first == i) * 255).astype(np.uint8)
        if layer.any():
            placed = _thicken(roi_to_frame(layer, result, W, H), W)
            out[placed > 0] = load_colour(fractions[i])
    draw_roi(out, result)
    return out
