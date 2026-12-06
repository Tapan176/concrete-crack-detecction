"""Crack evidence from a Roboflow-hosted (or locally served) segmentation model.

Drop-in alternative to CrackClassifier: it offers the same `heatmap()` method,
so the rest of the pipeline is unchanged. The model only decides WHERE cracks are
and how sure it is; width and length are still measured by vision/cracks.py.

Needs the optional `inference` package (large, so it is not in requirements.txt):
    uv pip install --python .venv\\Scripts\\python.exe inference

Not exercised against a real trained model yet. The response handling accepts both
the `inference` objects and plain JSON dicts, and is covered by a stub in the tests.
"""
from __future__ import annotations

import cv2
import numpy as np

from .classifier import _starts


def _points(prediction) -> list[tuple[float, float]]:
    pts = prediction["points"] if isinstance(prediction, dict) else getattr(prediction, "points", None)
    out = []
    for p in pts or []:
        if isinstance(p, dict):
            out.append((float(p["x"]), float(p["y"])))
        else:
            out.append((float(p.x), float(p.y)))
    return out


def _confidence(prediction) -> float:
    value = prediction["confidence"] if isinstance(prediction, dict) else getattr(prediction, "confidence", 0.0)
    return float(value)


class RoboflowGate:
    """`model_id` is "<project>/<version>" as shown on the version's Deploy page."""

    def __init__(self, model_id: str, api_key: str, confidence: float = 0.3, model=None):
        self.model_id = model_id
        self.confidence = confidence
        if model is not None:  # injected in tests
            self._model = model
            return
        try:
            from inference import get_model
        except ImportError as exc:
            raise RuntimeError(
                "The Roboflow gate needs the 'inference' package: uv pip install inference"
            ) from exc
        # The key goes to the library only; it is never stored on this object or logged.
        self._model = get_model(model_id=model_id, api_key=api_key)

    def _predictions(self, tile_bgr: np.ndarray) -> list:
        result = self._model.infer(tile_bgr, confidence=self.confidence)
        first = result[0] if isinstance(result, (list, tuple)) else result
        if isinstance(first, dict):
            return first.get("predictions", [])
        return list(getattr(first, "predictions", []))

    def heatmap(self, image_bgr: np.ndarray, tile: int, overlap: float = 0.25) -> np.ndarray:
        """Per-pixel crack confidence in [0, 1]: each predicted mask is filled with its
        confidence, and overlapping tiles keep the maximum."""
        h, w = image_bgr.shape[:2]
        tile = int(max(32, min(tile, h, w)))
        stride = max(1, int(tile * (1 - overlap)))
        heat = np.zeros((h, w), np.float32)
        for y in _starts(h, tile, stride):
            for x in _starts(w, tile, stride):
                for prediction in self._predictions(image_bgr[y : y + tile, x : x + tile]):
                    pts = _points(prediction)
                    if len(pts) < 3:
                        continue
                    poly = np.array([[px + x, py + y] for px, py in pts], np.float32).round().astype(np.int32)
                    layer = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(layer, [poly], 1)
                    heat = np.maximum(heat, layer.astype(np.float32) * _confidence(prediction))
        return np.clip(heat, 0, 1)
