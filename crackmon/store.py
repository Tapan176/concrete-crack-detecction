"""SQLite records plus per-test image files."""
from __future__ import annotations

import json
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    name TEXT NOT NULL,
    specimen_id TEXT DEFAULT '',
    operator TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    analysis_mode TEXT NOT NULL DEFAULT 'sequence',
    load_config TEXT NOT NULL DEFAULT 'four_point',
    fck_mpa REAL, width_mm REAL, depth_mm REAL, span_mm REAL, shear_span_mm REAL,
    ram_diameter_mm REAL,
    mm_per_px REAL,
    setup TEXT NOT NULL DEFAULT '{}',
    baseline_frame_id INTEGER,
    is_demo INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    test_id INTEGER NOT NULL REFERENCES tests(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    source TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    result TEXT
);
CREATE INDEX IF NOT EXISTS ix_frames ON frames(test_id, ts);
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    test_id INTEGER NOT NULL REFERENCES tests(id) ON DELETE CASCADE,
    ts REAL NOT NULL,
    source TEXT NOT NULL,
    load_kn REAL, pressure_bar REAL, deflection_mm REAL, strain_ue REAL,
    temperature_c REAL, humidity_pct REAL
);
CREATE INDEX IF NOT EXISTS ix_readings ON readings(test_id, ts);
"""

TEST_FIELDS = (
    "name", "specimen_id", "operator", "notes", "status", "analysis_mode", "load_config",
    "fck_mpa", "width_mm", "depth_mm", "span_mm", "shear_span_mm", "ram_diameter_mm",
    "mm_per_px", "setup", "baseline_frame_id", "is_demo",
)
READING_FIELDS = ("load_kn", "pressure_bar", "deflection_mm", "strain_ue", "temperature_c", "humidity_pct")


class Store:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "crackmon.db"
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        try:
            with c:
                yield c
        finally:
            c.close()

    # ---- tests
    @staticmethod
    def _test(row) -> dict:
        d = dict(row)
        d["setup"] = json.loads(d["setup"] or "{}")
        return d

    def create_test(self, fields: dict) -> dict:
        data = {k: v for k, v in fields.items() if k in TEST_FIELDS and v is not None}
        if "setup" in data:
            data["setup"] = json.dumps(data["setup"])
        data["created_at"] = time.time()
        cols = ",".join(data)
        with self._conn() as c:
            cur = c.execute(f"INSERT INTO tests ({cols}) VALUES ({','.join('?' * len(data))})", list(data.values()))
            tid = cur.lastrowid
        return self.get_test(tid)

    def get_test(self, tid: int) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM tests WHERE id=?", (tid,)).fetchone()
        return self._test(row) if row else None

    def list_tests(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT t.*, (SELECT COUNT(*) FROM frames f WHERE f.test_id=t.id) AS frame_count "
                "FROM tests t ORDER BY t.created_at DESC"
            ).fetchall()
        return [self._test(r) for r in rows]

    def update_test(self, tid: int, fields: dict) -> dict:
        data = {k: v for k, v in fields.items() if k in TEST_FIELDS}
        if "setup" in data:
            data["setup"] = json.dumps(data["setup"] or {})
        if data:
            sets = ",".join(f"{k}=?" for k in data)
            with self._conn() as c:
                c.execute(f"UPDATE tests SET {sets}, revision=revision+1 WHERE id=?", [*data.values(), tid])
        return self.get_test(tid)

    def delete_test(self, tid: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM tests WHERE id=?", (tid,))
        shutil.rmtree(self.test_dir(tid), ignore_errors=True)

    def _bump(self, c, tid: int) -> None:
        c.execute("UPDATE tests SET revision=revision+1 WHERE id=?", (tid,))

    # ---- frames
    def test_dir(self, tid: int) -> Path:
        return self.dir / "tests" / str(int(tid))

    def frame_path(self, tid: int, fid: int, kind: str = "jpg") -> Path:
        """kind: jpg (original), mask.png, heat.png"""
        d = self.test_dir(tid)
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{int(fid)}.{kind}"

    @staticmethod
    def _frame(row) -> dict:
        d = dict(row)
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def add_frame(self, tid: int, ts: float, source: str, width: int, height: int) -> dict:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO frames (test_id, ts, source, width, height) VALUES (?,?,?,?,?)",
                (tid, ts, source, width, height),
            )
            self._bump(c, tid)
            fid = cur.lastrowid
        return self.get_frame(fid)

    def get_frame(self, fid: int) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM frames WHERE id=?", (fid,)).fetchone()
        return self._frame(row) if row else None

    def list_frames(self, tid: int) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM frames WHERE test_id=? ORDER BY ts, id", (tid,)).fetchall()
        return [self._frame(r) for r in rows]

    def set_result(self, fid: int, result: dict | None) -> None:
        with self._conn() as c:
            c.execute("UPDATE frames SET result=? WHERE id=?", (json.dumps(result) if result else None, fid))
            row = c.execute("SELECT test_id FROM frames WHERE id=?", (fid,)).fetchone()
            if row:
                self._bump(c, row["test_id"])

    def delete_frame(self, fid: int) -> None:
        frame = self.get_frame(fid)
        if not frame:
            return
        tid = frame["test_id"]
        with self._conn() as c:
            c.execute("DELETE FROM frames WHERE id=?", (fid,))
            c.execute("UPDATE tests SET baseline_frame_id=NULL WHERE id=? AND baseline_frame_id=?", (tid, fid))
            self._bump(c, tid)
        for kind in ("jpg", "mask.png", "heat.png"):
            self.frame_path(tid, fid, kind).unlink(missing_ok=True)

    # ---- readings
    def add_readings(self, tid: int, rows: list[dict], source: str) -> int:
        values = [
            (tid, r["ts"], r.get("source") or source, *[r.get(k) for k in READING_FIELDS]) for r in rows
        ]
        with self._conn() as c:
            c.executemany(
                f"INSERT INTO readings (test_id, ts, source, {','.join(READING_FIELDS)}) "
                f"VALUES ({','.join('?' * (3 + len(READING_FIELDS)))})",
                values,
            )
            self._bump(c, tid)
        return len(values)

    def list_readings(self, tid: int) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM readings WHERE test_id=? ORDER BY ts, id", (tid,)).fetchall()
        return [dict(r) for r in rows]

    def clear_readings(self, tid: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM readings WHERE test_id=?", (tid,))
            self._bump(c, tid)
