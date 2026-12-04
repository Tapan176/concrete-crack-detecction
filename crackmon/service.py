"""Ingest frames, run analysis, and persist results."""
from __future__ import annotations

import re
import threading
import time
from collections import defaultdict

import cv2
import numpy as np

from . import config
from .analysis import analyse
from .store import Store

_EPOCH_IN_NAME = re.compile(r"frame(\d{10}(?:\.\d+)?)")


class Service:
    def __init__(self, store: Store, classifier=None):
        self.store = store
        self.classifier = classifier
        self._locks: dict[int, threading.RLock] = defaultdict(threading.RLock)
        self._model_lock = threading.Lock()

    @staticmethod
    def decode(data: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("not a readable image")
        if img.shape[0] * img.shape[1] > config.MAX_PIXELS or min(img.shape[:2]) < 32:
            raise ValueError("image size is out of range")
        return img

    @staticmethod
    def timestamp_from_name(name: str) -> float | None:
        """The 2023 capture script named files frame<unix time>.jpg."""
        m = _EPOCH_IN_NAME.search(name or "")
        return float(m.group(1)) if m else None

    def load_image(self, tid: int, fid: int) -> np.ndarray | None:
        path = self.store.frame_path(tid, fid)
        if not path.exists():
            return None
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)

    def add_image(self, tid: int, img: np.ndarray, ts: float | None, source: str, raw: bytes | None = None) -> dict:
        with self._locks[tid]:
            test = self.store.get_test(tid)
            if test is None:
                raise KeyError(tid)
            h, w = img.shape[:2]
            frame = self.store.add_frame(tid, ts if ts is not None else time.time(), source, w, h)
            if raw is not None and raw[:2] == b"\xff\xd8":
                data = raw  # keep original JPEG bytes: re-encoding blurs hairlines
            else:
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError("could not encode image")
                data = buf.tobytes()
            self.store.frame_path(tid, frame["id"]).write_bytes(data)

            if test["analysis_mode"] == "sequence" and not test["baseline_frame_id"]:
                self.store.update_test(tid, {"baseline_frame_id": frame["id"]})
            else:
                self.analyse_frame(tid, frame["id"], img)
            return self.store.get_frame(frame["id"])

    def analyse_frame(self, tid: int, fid: int, img: np.ndarray | None = None) -> None:
        with self._locks[tid]:
            test = self.store.get_test(tid)
            mode = test["analysis_mode"]
            if mode == "sequence" and fid == test["baseline_frame_id"]:
                self.store.set_result(fid, None)
                self.store.frame_path(tid, fid, "mask.png").unlink(missing_ok=True)
                return
            img = img if img is not None else self.load_image(tid, fid)
            baseline = None
            if mode == "sequence":
                baseline = self.load_image(tid, test["baseline_frame_id"]) if test["baseline_frame_id"] else None
                if baseline is None:
                    return
                # without a region of interest the whole test rig would be searched
                if not test["setup"].get("roi"):
                    self.store.set_result(fid, None)
                    return
            with self._model_lock:
                out = analyse(img, baseline, test, self.classifier)
            cv2.imwrite(str(self.store.frame_path(tid, fid, "mask.png")), out.mask)
            if out.heat is not None:
                cv2.imwrite(str(self.store.frame_path(tid, fid, "heat.png")), out.heat)
            self.store.set_result(fid, out.result)

    def reanalyse(self, tid: int, progress=None) -> int:
        frames = self.store.list_frames(tid)
        for i, f in enumerate(frames, 1):
            self.analyse_frame(tid, f["id"])
            if progress:
                progress(i, len(frames))
        return len(frames)

    def delete_test(self, tid: int) -> None:
        with self._locks[tid]:
            self.store.delete_test(tid)
