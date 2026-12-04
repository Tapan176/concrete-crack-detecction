"""ResNet50 crack / no-crack classifier (ONNX) and tile heatmap.

Preprocessing MUST match training (see legacy/main/notebooks/models_final1.ipynb):
resize to 224, bilateral filter, grayscale, then ResNet50 "caffe" mean
subtraction. The 2023 apps fed raw RGB instead, which made the model call most
plain concrete "cracked".
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

INPUT_SIZE = 224
_CAFFE_MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def preprocess(tile_bgr: np.ndarray) -> np.ndarray:
    img = cv2.resize(tile_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.bilateralFilter(img, 6, 75, 1475)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    three = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    return three - _CAFFE_MEAN_BGR


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    s = list(range(0, length - tile + 1, stride))
    if s[-1] != length - tile:
        s.append(length - tile)
    return s


class CrackClassifier:
    def __init__(self, model_path: Path):
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def predict(self, tiles: list[np.ndarray], batch: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """Return (crack probability per tile, 7x7 class activation map per tile)."""
        probs, cams = [], []
        for i in range(0, len(tiles), batch):
            x = np.stack([preprocess(t) for t in tiles[i : i + batch]])
            prob, cam = self._session.run(["prob", "cam"], {"image": x})
            probs.append(prob[:, 1])
            cams.append(cam)
        return np.concatenate(probs), np.concatenate(cams)

    def heatmap(self, image_bgr: np.ndarray, tile: int, overlap: float = 0.5) -> np.ndarray:
        """Per-pixel crack evidence in [0, 1], from overlapping tiles.

        Each tile contributes its probability, concentrated where its class
        activation map is high.
        """
        h, w = image_bgr.shape[:2]
        tile = int(max(32, min(tile, h, w)))
        stride = max(1, int(tile * (1 - overlap)))
        origins = [(x, y) for y in _starts(h, tile, stride) for x in _starts(w, tile, stride)]
        tiles = [image_bgr[y : y + tile, x : x + tile] for x, y in origins]
        probs, cams = self.predict(tiles)

        acc = np.zeros((h, w), np.float32)
        weight = np.zeros((h, w), np.float32)
        window = np.outer(np.hanning(tile + 2)[1:-1], np.hanning(tile + 2)[1:-1]).astype(np.float32)
        for (x, y), p, cam in zip(origins, probs, cams):
            cam = np.maximum(cam, 0)
            cam = cam / cam.max() if cam.max() > 0 else cam
            local = p * (0.5 + 0.5 * cv2.resize(cam, (tile, tile)))
            acc[y : y + tile, x : x + tile] += local * window
            weight[y : y + tile, x : x + tile] += window
        return np.clip(acc / np.maximum(weight, 1e-6), 0, 1)
