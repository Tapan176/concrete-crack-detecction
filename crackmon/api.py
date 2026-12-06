"""HTTP API and static dashboard."""
from __future__ import annotations

import csv
import hmac
import io
import logging
import tempfile
import time
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, config, render, series
from .capture import Jobs, LiveSession, import_video, parse_source
from .service import Service
from .store import READING_FIELDS, Store

log = logging.getLogger("crackmon")


class Setup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    roi: tuple[int, int, int, int] | None = None
    exclusions: list[tuple[int, int, int, int]] = Field(default_factory=list, max_length=50)
    edge_margin: float | None = Field(None, ge=0, le=0.3)
    min_contrast: float | None = Field(None, ge=1, le=100)
    sensitivity: float | None = Field(None, ge=1, le=20)
    min_length_px: float | None = Field(None, ge=4, le=2000)
    line_width_px: int | None = Field(None, ge=3, le=61)


class TestFields(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    specimen_id: str | None = Field(None, max_length=80)
    operator: str | None = Field(None, max_length=80)
    notes: str | None = Field(None, max_length=4000)
    status: Literal["active", "completed"] | None = None
    analysis_mode: Literal["sequence", "single"] | None = None
    load_config: Literal["four_point", "three_point"] | None = None
    fck_mpa: float | None = Field(None, gt=0, le=200)
    width_mm: float | None = Field(None, gt=0, le=5000)
    depth_mm: float | None = Field(None, gt=0, le=5000)
    span_mm: float | None = Field(None, gt=0, le=100000)
    shear_span_mm: float | None = Field(None, gt=0, le=50000)
    ram_diameter_mm: float | None = Field(None, gt=0, le=2000)
    mm_per_px: float | None = Field(None, gt=0, le=1000)
    baseline_frame_id: int | None = None
    setup: Setup | None = None


class TestCreate(TestFields):
    name: str = Field(min_length=1, max_length=120)


class TestUpdate(TestFields):
    name: str | None = Field(None, min_length=1, max_length=120)


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    ts: float | None = None  # unix seconds; defaults to arrival time
    load_kn: float | None = Field(None, ge=-10, le=100000)
    pressure_bar: float | None = Field(None, ge=-1, le=5000)
    deflection_mm: float | None = Field(None, ge=-1000, le=1000)
    strain_ue: float | None = Field(None, ge=-1e6, le=1e6)
    temperature_c: float | None = Field(None, ge=-60, le=150)
    humidity_pct: float | None = Field(None, ge=0, le=100)


class LiveStart(BaseModel):
    test_id: int
    source: str = Field("0", max_length=500)
    interval_s: float = Field(5.0, ge=1, le=600)
    record: bool = False


def _csv_cell(value):
    """Stop spreadsheet programs from executing user text as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _jpeg(img: np.ndarray) -> Response:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, "could not encode image")
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, "file is too large")
    return data


def create_app(
    data_dir: Path | None = None,
    model_path: Path | None = None,
    api_key: str | None = None,
    allowed_hosts: list[str] | None = None,
) -> FastAPI:
    store = Store(data_dir or config.DATA_DIR)
    model_path = Path(model_path or config.MODEL_PATH)
    classifier = None
    model_kind = None
    if config.ROBOFLOW_MODEL:
        if not config.ROBOFLOW_API_KEY:
            raise RuntimeError("CRACKMON_ROBOFLOW_MODEL is set but ROBOFLOW_API_KEY is not")
        from .vision.roboflow_gate import RoboflowGate

        classifier = RoboflowGate(config.ROBOFLOW_MODEL, config.ROBOFLOW_API_KEY, config.ROBOFLOW_CONFIDENCE)
        model_kind = "roboflow"
    elif model_path.exists():
        from .vision.classifier import CrackClassifier

        classifier = CrackClassifier(model_path)
        model_kind = "onnx"
    else:
        log.warning("model not found at %s; running without the AI layer", model_path)
    service = Service(store, classifier)
    jobs = Jobs()
    live: dict[str, LiveSession] = {}
    key = config.API_KEY if api_key is None else api_key

    app = FastAPI(title="Crack Monitor", version=__version__)
    app.state.service = service

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            # browsers send Origin on cross-site writes; devices and scripts do not
            origin = request.headers.get("origin")
            if request.method not in ("GET", "HEAD") and origin and urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-origin request refused"}, 403)
            if key:
                given = request.headers.get("x-api-key") or request.cookies.get("crackmon_key") or ""
                if not hmac.compare_digest(given.encode(), key.encode()):
                    return JSONResponse({"detail": "API key required"}, 401)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response

    if allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    def need_test(tid: int) -> dict:
        test = store.get_test(tid)
        if test is None:
            raise HTTPException(404, "test not found")
        return test

    def need_frame(fid: int) -> dict:
        frame = store.get_frame(fid)
        if frame is None:
            raise HTTPException(404, "frame not found")
        return frame

    def check_baseline(tid: int, fid: int | None) -> None:
        if fid is not None:
            frame = store.get_frame(fid)
            if frame is None or frame["test_id"] != tid:
                raise HTTPException(422, "baseline frame does not belong to this test")

    # ---- status and tests
    @app.get("/api/status")
    def status():
        session = live.get("current")
        return {
            "version": __version__,
            "model_loaded": classifier is not None,
            "model_kind": model_kind,
            "live": session.status() if session else None,
        }

    @app.get("/api/tests")
    def list_tests():
        return store.list_tests()

    @app.post("/api/tests", status_code=201)
    def create_test(body: TestCreate):
        fields = body.model_dump(exclude_none=True)
        fields.pop("baseline_frame_id", None)
        return store.create_test(fields)

    @app.get("/api/tests/{tid}")
    def get_test(tid: int):
        test = need_test(tid)
        frames = store.list_frames(tid)
        test["frames"] = [
            {
                "id": f["id"],
                "ts": f["ts"],
                "source": f["source"],
                "width": f["width"],
                "height": f["height"],
                "analysed": f["result"] is not None,
                "crack_count": f["result"]["crack_count"] if f["result"] else None,
            }
            for f in frames
        ]
        return test

    @app.patch("/api/tests/{tid}")
    def update_test(tid: int, body: TestUpdate):
        need_test(tid)
        fields = body.model_dump(exclude_unset=True)
        for required in ("name", "status", "analysis_mode", "load_config", "specimen_id", "operator", "notes"):
            if fields.get(required, "") is None:
                fields.pop(required)
        check_baseline(tid, fields.get("baseline_frame_id"))
        return store.update_test(tid, fields)

    @app.delete("/api/tests/{tid}", status_code=204)
    def delete_test(tid: int):
        need_test(tid)
        session = live.get("current")
        if session and session.tid == tid:
            session.stop()
        service.delete_test(tid)

    @app.post("/api/tests/{tid}/reanalyse", status_code=202)
    def reanalyse(tid: int):
        need_test(tid)
        return jobs.start("reanalyse", tid, lambda progress: service.reanalyse(tid, progress))

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    # ---- frames
    @app.post("/api/tests/{tid}/frames", status_code=201)
    async def upload_frames(
        tid: int,
        files: list[UploadFile] = File(...),
        source: Literal["upload", "capture"] = Form("upload"),
    ):
        from starlette.concurrency import run_in_threadpool

        need_test(tid)
        if len(files) > 200:
            raise HTTPException(413, "upload at most 200 images at a time")
        # oldest first, so that the first image of a new test becomes the baseline
        named = sorted(files, key=lambda f: (service.timestamp_from_name(f.filename) or float("inf"), f.filename or ""))
        added, errors = [], []
        for upload in named:
            data = await _read_limited(upload, config.MAX_IMAGE_BYTES)
            try:
                img = service.decode(data)
            except ValueError as exc:
                errors.append({"file": upload.filename, "error": str(exc)})
                continue
            ts = service.timestamp_from_name(upload.filename) if source == "upload" else None
            frame = await run_in_threadpool(service.add_image, tid, img, ts, source, data)
            added.append(frame["id"])
        if not added and errors:
            raise HTTPException(422, errors[0]["error"])
        return {"added": added, "errors": errors}

    @app.post("/api/tests/{tid}/video", status_code=202)
    async def upload_video(
        tid: int,
        file: UploadFile = File(...),
        every_s: float = Form(5.0, ge=0.1, le=3600),
    ):
        need_test(tid)
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv"):
            raise HTTPException(422, "unsupported video type")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=store.dir)
        size = 0
        try:
            with tmp:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > config.MAX_VIDEO_BYTES:
                        raise HTTPException(413, "video is too large")
                    tmp.write(chunk)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
        existing = store.list_frames(tid)
        # continue the timeline after what is already in the test
        start_ts = existing[-1]["ts"] + every_s if existing else time.time()
        return jobs.start(
            "video",
            tid,
            lambda progress: import_video(service, tid, Path(tmp.name), every_s, start_ts, progress),
        )

    @app.delete("/api/frames/{fid}", status_code=204)
    def delete_frame(fid: int):
        need_frame(fid)
        store.delete_frame(fid)

    @app.get("/api/frames/{fid}")
    def get_frame(fid: int):
        return need_frame(fid)

    @app.get("/api/frames/{fid}/image")
    def frame_image(fid: int, layer: Literal["original", "cracks", "density", "ai", "firstseen"] = "original"):
        frame = need_frame(fid)
        tid, result = frame["test_id"], frame["result"]
        img = service.load_image(tid, fid)
        if img is None:
            raise HTTPException(404, "image file is missing")
        if layer == "original" or result is None:
            return _jpeg(img)

        def read(kind):
            path = store.frame_path(tid, fid, kind)
            return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None

        mask = read("mask.png")
        if mask is None:
            return _jpeg(img)
        if layer == "cracks":
            return _jpeg(render.draw_cracks(img, mask, result))
        if layer == "ai":
            heat = read("heat.png")
            if heat is None:
                raise HTTPException(409, "no AI heatmap: the model was not loaded for this frame")
            return _jpeg(render.draw_heat(img, heat, result))
        data, first = series.build(store, need_test(tid))
        index = next((i for i, f in enumerate(data["frames"]) if f["id"] == fid), None)
        if first is None or index is None:
            return _jpeg(render.draw_cracks(img, mask, result) if layer == "firstseen" else render.draw_density(img, mask, result))
        if layer == "density":
            upto = (((first >= 0) & (first <= index)) * 255).astype(np.uint8)
            return _jpeg(render.draw_density(img, upto, result))
        return _jpeg(render.draw_first_seen(img, first, colour_fractions(data), result, index))

    def colour_fractions(data: dict) -> list[float]:
        """Position of each frame on the colour ramp: by load when known, else by time."""
        frames = data["frames"]
        key_name = "load_kn" if all(f["load_kn"] is not None for f in frames) else "t"
        values = [f[key_name] for f in frames]
        lo, hi = min(values), max(values)
        return [0.0 if hi <= lo else (v - lo) / (hi - lo) for v in values]

    # ---- readings
    @app.post("/api/tests/{tid}/readings", status_code=201)
    def add_readings(tid: int, body: list[Reading], source: Literal["sensor", "manual"] = "manual"):
        need_test(tid)
        if not body or len(body) > 5000:
            raise HTTPException(422, "send between 1 and 5000 readings")
        now = time.time()
        rows = [{**r.model_dump(), "ts": r.ts if r.ts is not None else now} for r in body]
        if any(all(r[k] is None for k in READING_FIELDS) for r in rows):
            raise HTTPException(422, "a reading has no values")
        return {"added": store.add_readings(tid, rows, source)}

    @app.post("/api/sensor", status_code=201)
    def sensor_push(body: Reading):
        """For the IoT node: attaches to the running live test, else the newest active test."""
        session = live.get("current")
        tid = session.tid if session and session.running else next(
            (t["id"] for t in store.list_tests() if t["status"] == "active" and not t["is_demo"]), None
        )
        if tid is None:
            raise HTTPException(409, "no active test to attach readings to")
        row = {**body.model_dump(), "ts": body.ts if body.ts is not None else time.time()}
        if all(row[k] is None for k in READING_FIELDS):
            raise HTTPException(422, "the reading has no values")
        store.add_readings(tid, [row], "sensor")
        return {"test_id": tid}

    @app.post("/api/tests/{tid}/readings/csv", status_code=201)
    async def import_csv(tid: int, file: UploadFile = File(...)):
        """Columns: time_s (seconds after the baseline frame) plus any reading fields."""
        need_test(tid)
        text = (await _read_limited(file, 5 * 1024 * 1024)).decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        names = {(n or "").strip().lower(): n for n in reader.fieldnames or []}
        if "time_s" not in names or not any(k in names for k in READING_FIELDS):
            raise HTTPException(422, f"CSV needs a time_s column and at least one of: {', '.join(READING_FIELDS)}")
        t0 = series.build(store, need_test(tid))[0]["t0"]
        rows = []
        for line, raw in enumerate(reader, 2):
            try:
                values = {k: float(raw[n]) for k, n in names.items() if k in READING_FIELDS and (raw[n] or "").strip()}
                reading = Reading(ts=t0 + float(raw[names["time_s"]]), **values)
            except (ValueError, TypeError) as exc:
                raise HTTPException(422, f"line {line}: invalid value") from exc
            if values:
                rows.append(reading.model_dump())
            if len(rows) > 100_000:
                raise HTTPException(413, "too many rows")
        if not rows:
            raise HTTPException(422, "the CSV has no readings")
        return {"added": store.add_readings(tid, rows, "csv")}

    @app.delete("/api/tests/{tid}/readings", status_code=204)
    def clear_readings(tid: int):
        need_test(tid)
        store.clear_readings(tid)

    # ---- results
    @app.get("/api/tests/{tid}/series")
    def get_series(tid: int):
        return series.build(store, need_test(tid))[0]

    @app.get("/api/tests/{tid}/export/{what}.csv")
    def export_csv(tid: int, what: Literal["frames", "readings", "cracks"]):
        data = series.build(store, need_test(tid))[0]
        rows = data[what]
        out = io.StringIO()
        if rows:
            columns = [c for c in rows[0] if c not in ("warnings", "bbox")]
            writer = csv.writer(out)
            writer.writerow(columns)
            for row in rows:
                writer.writerow([_csv_cell(row.get(c)) for c in columns])
        return Response(
            out.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="test-{tid}-{what}.csv"'},
        )

    # ---- live camera
    @app.post("/api/live/start", status_code=201)
    def live_start(body: LiveStart):
        need_test(body.test_id)
        current = live.get("current")
        if current and current.running:
            raise HTTPException(409, "a live session is already running")
        try:
            source = parse_source(body.source)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        live["current"] = LiveSession(service, body.test_id, source, body.interval_s, body.record)
        return live["current"].status()

    @app.post("/api/live/stop")
    def live_stop():
        session = live.get("current")
        if session:
            session.stop()
        return session.status() if session else {"running": False}

    @app.get("/api/live/stream")
    def live_stream():
        session = live.get("current")
        if not session or not session.running:
            raise HTTPException(409, "no live session")
        return StreamingResponse(session.mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")

    # ---- dashboard
    @app.get("/")
    def index():
        if not (config.WEB_DIR / "index.html").exists():
            return JSONResponse({"detail": "Dashboard not built. Run: npm --prefix frontend install && npm --prefix frontend run build"}, 503)
        return FileResponse(config.WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=config.WEB_DIR, check_dir=False), name="static")
    return app
