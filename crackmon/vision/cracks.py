"""Locate and measure cracks as thin dark curves.

With a baseline, only darkness that is NEW since the unloaded state counts.
Without one, every thin dark curve counts and the CNN is used to reject the
false positives.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize


@dataclass
class DetectParams:
    min_contrast: float = 9.0  # grey levels a crack must be darker than its surroundings
    sensitivity: float = 4.0  # robust standard deviations above the surface texture
    min_length_px: float = 14.0
    min_elongation: float = 3.0
    line_width_px: int = 9  # black-hat kernel: widest crack looked for, px
    faint_depth: float = 0.0  # cracks shallower than this are flagged as faint


@dataclass
class Crack:
    length_px: float
    width_px: float  # 90th percentile width
    mean_width_px: float
    angle_deg: float  # 90 = vertical, 0 = horizontal
    kind: str  # flexural / shear / longitudinal
    bbox: tuple[int, int, int, int]
    cx: float
    cy: float
    top_y: float
    bottom_y: float
    depth: float | None = None  # median darkness of the line, grey levels
    faint: bool = False  # so shallow that it may be a stain or a mark

    def as_dict(self) -> dict:
        return asdict(self)


def line_response(gray: np.ndarray, width_px: int) -> np.ndarray:
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.7)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width_px | 1, width_px | 1))
    return cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, k).astype(np.float32)


def crack_mask(
    gray: np.ndarray,
    params: DetectParams,
    baseline_gray: np.ndarray | None = None,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    resp = line_response(gray, params.line_width_px)
    if baseline_gray is not None:
        base = line_response(baseline_gray, params.line_width_px)
        # dilate: tolerate a pixel or two of residual misalignment
        base = cv2.dilate(base, np.ones((5, 5), np.uint8))
        resp = np.maximum(resp - base, 0)
    if valid is not None:
        resp = np.where(valid, resp, 0)

    sample = resp[valid] if valid is not None else resp.ravel()
    if sample.size == 0:
        return np.zeros(gray.shape, np.uint8)
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    high = max(params.min_contrast, med + params.sensitivity * 1.4826 * mad)
    mask = apply_hysteresis_threshold(resp, high * 0.55, high).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _skeleton_length(skel: np.ndarray) -> float:
    s = skel.astype(bool)
    straight = np.count_nonzero(s[:, 1:] & s[:, :-1]) + np.count_nonzero(s[1:, :] & s[:-1, :])
    # a diagonal step counts only where no two-step orthogonal path already joins the pair
    d1 = s[1:, 1:] & s[:-1, :-1] & ~s[1:, :-1] & ~s[:-1, 1:]
    d2 = s[1:, :-1] & s[:-1, 1:] & ~s[1:, 1:] & ~s[:-1, :-1]
    return float(straight + np.sqrt(2) * (np.count_nonzero(d1) + np.count_nonzero(d2)))


def classify_angle(angle_deg: float) -> str:
    if angle_deg >= 65:
        return "flexural"
    if angle_deg >= 25:
        return "shear"
    return "longitudinal"


def profile_widths(
    gray: np.ndarray, skel_yx: np.ndarray, reach: float, max_samples: int = 200, step: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """Width and depth of the intensity dip at points along a crack. Width is the full width at
    half depth of the dip measured across the crack. skel_yx are (row, column) positions in `gray`.

    A mask's thickness depends on blur and thresholds; the dip does not. It still
    cannot report less than the camera's own blur, about 2-3 px.
    """
    if len(skel_yx) < 3:
        return np.empty(0), np.empty(0)
    take = skel_yx[np.linspace(0, len(skel_yx) - 1, min(max_samples, len(skel_yx))).astype(int)]
    offsets = np.arange(-reach, reach + step / 2, step, dtype=np.float32)
    map_x = np.empty((len(take), len(offsets)), np.float32)
    map_y = np.empty_like(map_x)
    near = max(4.0, reach / 3)
    for row, (y, x) in enumerate(take):
        local = skel_yx[(np.abs(skel_yx[:, 0] - y) <= near) & (np.abs(skel_yx[:, 1] - x) <= near)]
        if len(local) >= 3:
            _, vecs = np.linalg.eigh(np.cov((local - local.mean(axis=0)).T))
            ty, tx = vecs[:, -1]
        else:
            ty, tx = 1.0, 0.0
        map_x[row] = x - ty * offsets  # normal to (tx, ty) is (-ty, tx)
        map_y[row] = y + tx * offsets
    profiles = cv2.remap(gray.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    widths, depths = [], []
    centre = len(offsets) // 2
    search = int(max(2.0, reach / 3) / step)
    for p in profiles:
        window = p[centre - search : centre + search + 1]
        i = centre - search + int(np.argmin(window))
        background = min(np.percentile(p[: i + 1], 90), np.percentile(p[i:], 90))
        depth = background - p[i]
        if depth < 4:
            continue
        below = p < background - depth / 2
        left = right = i
        while left > 0 and below[left - 1]:
            left -= 1
        while right < len(p) - 1 and below[right + 1]:
            right += 1
        if left == 0 or right == len(p) - 1:
            continue  # the dip never recovers: an edge, not a crack
        widths.append((right - left + 1) * step)
        depths.append(depth)
    return np.array(widths), np.array(depths)


def measure(
    mask: np.ndarray, params: DetectParams, gray: np.ndarray | None = None, scale: float = 1.0
) -> tuple[list[Crack], np.ndarray]:
    """Return cracks (longest first) and the mask with rejected blobs removed.

    Lengths and positions are in mask pixels. Widths are too, but are measured
    on `gray` (the same view at 1/scale times the mask size) when it is given.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = np.zeros_like(mask)
    cracks: list[Crack] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if np.hypot(w, h) < params.min_length_px:
            continue
        blob = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
        padded = np.pad(blob, 1)
        skel = skeletonize(padded.astype(bool))
        length = _skeleton_length(skel)
        if length < params.min_length_px:
            continue
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
        widths = np.maximum(2 * dist[skel] - 1, 1)
        if widths.size == 0 or length / max(float(widths.mean()), 1.0) < params.min_elongation:
            continue

        ys, xs = np.nonzero(blob)
        pts = np.stack([xs - xs.mean(), ys - ys.mean()])
        evals, evecs = np.linalg.eigh(np.cov(pts))
        if evals[-1] / max(evals[0], 1e-6) < params.min_elongation:
            continue  # roundish: a hole or stain, not a crack
        vx, vy = evecs[:, -1]
        angle = float(np.degrees(np.arctan2(abs(vy), abs(vx))))

        depth = None
        if gray is not None:
            sy, sx = np.nonzero(skel)
            points = np.column_stack([(sy - 1 + y + 0.5) / scale - 0.5, (sx - 1 + x + 0.5) / scale - 0.5])
            measured, depths = profile_widths(gray, points, reach=params.line_width_px / scale)
            if measured.size:
                widths = measured * scale
                depth = round(float(np.median(depths)), 1)

        kept[y : y + h, x : x + w][blob > 0] = 255
        cracks.append(
            Crack(
                length_px=round(length, 2),
                width_px=round(float(np.percentile(widths, 90)), 2),
                mean_width_px=round(float(widths.mean()), 2),
                angle_deg=round(angle, 1),
                kind=classify_angle(angle),
                bbox=(int(x), int(y), int(w), int(h)),
                cx=round(float(x + xs.mean()), 1),
                cy=round(float(y + ys.mean()), 1),
                top_y=float(y),
                bottom_y=float(y + h),
                depth=depth,
                faint=depth is not None and depth < params.faint_depth,
            )
        )
    cracks.sort(key=lambda c: c.length_px, reverse=True)
    return cracks, kept
