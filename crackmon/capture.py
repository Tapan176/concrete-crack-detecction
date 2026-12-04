"""Background work: live camera sessions, video import and re-analysis jobs."""
from __future__ import annotations

import itertools
import logging
import os
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np

from . import render
from .service import Service

log = logging.getLogger("crackmon")


def parse_source(source: str) -> int | str:
    """A local camera index, or an rtsp/http(s) stream URL. File paths and other
    protocols are rejected so the API cannot be used to read local files."""
    source = source.strip()
    if source.isdigit() and int(source) < 10:
        return int(source)
    parsed = urlparse(source)
    if parsed.scheme in ("rtsp", "http", "https") and parsed.hostname:
        return source
    raise ValueError("source must be a camera number (0-9) or an rtsp/http URL")


class LiveSession:
    def __init__(self, service: Service, tid: int, source: int | str, interval: float, record: bool):
        self.service, self.tid, self.source = service, tid, source
        self.interval = interval
        self.error: str | None = None
        self.frames_analysed = 0
        self.recording_path = None
        self._record = record
        self._latest: np.ndarray | None = None
        self._overlay: tuple[np.ndarray, dict] | None = None
        self._stop = threading.Event()
        self._new = threading.Condition()
        self._seq = 0
        self.started_at = time.time()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._analyser = threading.Thread(target=self._analyse, daemon=True)
        self._reader.start()
        self._analyser.start()

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def status(self) -> dict:
        return {
            "running": self.running,
            "test_id": self.tid,
            "interval": self.interval,
            "frames_analysed": self.frames_analysed,
            "recording": self.recording_path.name if self.recording_path else None,
            "error": self.error,
        }

    def stop(self) -> None:
        self._stop.set()
        with self._new:
            self._new.notify_all()
        self._reader.join(timeout=5)

    def _read(self) -> None:
        writer = None
        backend = cv2.CAP_DSHOW if isinstance(self.source, int) and os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.source, backend)
        try:
            if not cap.isOpened():
                self.error = "could not open the video source"
                return
            failures = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures > 50:
                        self.error = "the video source stopped sending frames"
                        return
                    time.sleep(0.1)
                    continue
                failures = 0
                if self._record and writer is None:
                    folder = self.service.store.test_dir(self.tid)
                    folder.mkdir(parents=True, exist_ok=True)
                    self.recording_path = folder / f"recording-{int(self.started_at)}.mp4"
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    fps = fps if 1 <= fps <= 60 else 15.0
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(self.recording_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if writer is not None:
                    writer.write(frame)
                with self._new:
                    self._latest = frame
                    self._seq += 1
                    self._new.notify_all()
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            self._stop.set()
            with self._new:
                self._new.notify_all()

    def _analyse(self) -> None:
        next_at = time.time() + 1.0  # let the camera settle exposure first
        while not self._stop.wait(0.2):
            if time.time() < next_at or self._latest is None:
                continue
            next_at = time.time() + self.interval
            frame = self._latest.copy()
            try:
                stored = self.service.add_image(self.tid, frame, time.time(), "live")
                self.frames_analysed += 1
                if stored["result"]:
                    path = self.service.store.frame_path(self.tid, stored["id"], "mask.png")
                    self._overlay = (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), stored["result"])
            except KeyError:
                self.error = "the test was deleted"
                self._stop.set()
            except Exception:
                log.exception("live analysis failed")
                self.error = "analysis failed; see the server log"

    def mjpeg(self):
        seen = 0
        while not self._stop.is_set():
            with self._new:
                self._new.wait_for(lambda: self._seq != seen or self._stop.is_set(), timeout=2)
                seen, frame = self._seq, self._latest
            if frame is None:
                continue
            if self._overlay is not None:
                mask, result = self._overlay
                frame = render.draw_cracks(frame, mask, result)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            time.sleep(0.08)


class Jobs:
    def __init__(self):
        self._jobs: dict[int, dict] = {}
        self._ids = itertools.count(1)

    def get(self, job_id: int) -> dict | None:
        return self._jobs.get(job_id)

    def start(self, kind: str, tid: int, work) -> dict:
        job = {"id": next(self._ids), "kind": kind, "test_id": tid, "status": "running", "done": 0, "total": 0, "error": None}
        self._jobs[job["id"]] = job

        def progress(done: int, total: int) -> None:
            job["done"], job["total"] = done, total

        def run() -> None:
            try:
                work(progress)
                job["status"] = "done"
            except ValueError as exc:
                job.update(status="failed", error=str(exc))
            except Exception:
                log.exception("%s job failed", kind)
                job.update(status="failed", error="unexpected error; see the server log")

        threading.Thread(target=run, daemon=True).start()
        return job


def import_video(service: Service, tid: int, path, every_s: float, start_ts: float, progress, max_frames: int = 600) -> None:
    """Analyse one frame every `every_s` seconds of video time.

    Timing comes from each frame's own timestamp: browser recordings (WebM) and
    some phone videos report a meaningless frame rate and frame count.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("not a readable video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 25.0
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = min(max_frames, int(count / fps / every_s) + 1) if 0 < count < 10_000_000 else 0
        index = taken = 0
        next_at = 0.0
        while taken < max_frames:
            if not cap.grab():
                break
            position = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if position <= 0 and index > 0:
                position = index / fps
            index += 1
            if position + 1e-3 < next_at:
                continue
            ok, frame = cap.retrieve()
            if ok:
                service.add_image(tid, frame, start_ts + position, "video")
                taken += 1
                progress(taken, max(total, taken))
                next_at = position + every_s
        if taken == 0:
            raise ValueError("no frames could be read from the video")
    finally:
        cap.release()
        path.unlink(missing_ok=True)
