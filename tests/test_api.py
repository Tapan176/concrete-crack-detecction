import math
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crackmon import mechanics
from crackmon.api import create_app
from crackmon.capture import parse_source

# generated per run: no key-shaped literal in the source for secret scanners to flag
SECRET = secrets.token_urlsafe(16)

SEQUENCE = sorted((Path(__file__).resolve().parents[1] / "data" / "sample" / "flexural-2023-04-04").glob("*.jpg"))


@pytest.fixture()
def client(tmp_path):
    # no model: these tests cover storage, series logic and guards
    return TestClient(create_app(data_dir=tmp_path, model_path=tmp_path / "none.onnx", api_key=""))


def upload(client, tid, paths):
    files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in paths]
    response = client.post(f"/api/tests/{tid}/frames", files=files)
    assert response.status_code == 201, response.text
    return response.json()["added"]


def make_beam(client, **extra):
    body = {"name": "B1", "setup": {"roi": [0, 132, 640, 121]}, **extra}
    response = client.post("/api/tests", json=body)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_full_flow(client):
    tid = make_beam(client, fck_mpa=30, width_mm=150, depth_mm=200, span_mm=1800, shear_span_mm=600, mm_per_px=3.0)
    # baseline, two uncracked, then three cracked frames; deliberately unsorted
    chosen = [SEQUENCE[i] for i in (0, 12, 1, 10, 2, 11)]
    ids = upload(client, tid, chosen)
    assert client.get(f"/api/tests/{tid}").json()["baseline_frame_id"] == ids[0]

    csv_text = "time_s,load_kn,deflection_mm\n0,0,0\n100,20,1\n200,40,2.5\n320,60,6\n"
    r = client.post(f"/api/tests/{tid}/readings/csv", files={"file": ("a.csv", csv_text, "text/csv")})
    assert r.json() == {"added": 4}

    data = client.get(f"/api/tests/{tid}/series").json()
    counts = [f["crack_count"] for f in data["frames"]]
    assert counts[0] == 0 and counts[-1] >= 7
    assert counts == sorted(counts) or counts[-1] >= max(counts) - 2
    s = data["summary"]
    assert s["peak_load_kn"] == 60 and not s["peak_passed"]
    assert s["first_crack_load_kn"] > 0
    assert s["deflection_source"] == "sensor" and s["max_deflection_mm"] == 6
    # 3 mm per pixel cannot resolve a 0.3 mm limit: must not claim a pass
    assert s["serviceability"] == "unverifiable"

    last = data["frames"][-1]["id"]
    for layer in ("original", "cracks", "density", "firstseen"):
        image = client.get(f"/api/frames/{last}/image", params={"layer": layer})
        assert image.status_code == 200 and image.content[:2] == b"\xff\xd8", layer
    assert client.get(f"/api/frames/{last}/image", params={"layer": "ai"}).status_code == 409
    for what in ("frames", "readings", "cracks"):
        assert len(client.get(f"/api/tests/{tid}/export/{what}.csv").text.splitlines()) > 1

    assert client.delete(f"/api/tests/{tid}").status_code == 204
    assert client.get(f"/api/tests/{tid}").status_code == 404


def test_no_roi_means_no_analysis(client):
    tid = client.post("/api/tests", json={"name": "x"}).json()["id"]
    upload(client, tid, SEQUENCE[:2])
    assert [f["analysed"] for f in client.get(f"/api/tests/{tid}").json()["frames"]] == [False, False]
    client.patch(f"/api/tests/{tid}", json={"setup": {"roi": [0, 132, 640, 121]}})
    job = client.post(f"/api/tests/{tid}/reanalyse").json()
    for _ in range(200):
        state = client.get(f"/api/jobs/{job['id']}").json()
        if state["status"] != "running":
            break
    assert state["status"] == "done"
    assert [f["analysed"] for f in client.get(f"/api/tests/{tid}").json()["frames"]] == [False, True]


def test_peak_passed_and_pressure_conversion(client):
    tid = make_beam(client, ram_diameter_mm=100)
    rows = [{"ts": 1000 + i, "pressure_bar": p} for i, p in enumerate([0, 40, 80, 50])]
    assert client.post(f"/api/tests/{tid}/readings", json=rows).status_code == 201
    s = client.get(f"/api/tests/{tid}/series").json()["summary"]
    assert s["peak_load_kn"] == pytest.approx(80e5 * math.pi * 0.05**2 / 1000)
    assert s["peak_passed"]


def test_bad_input_is_rejected(client):
    tid = make_beam(client)
    assert client.post("/api/tests", json={"name": "x", "width_mm": -1}).status_code == 422
    assert client.post("/api/tests", json={"name": "x", "is_demo": 1}).status_code == 422
    assert client.post(f"/api/tests/{tid}/frames", files={"files": ("a.jpg", b"not an image")}).status_code == 422
    assert client.post(f"/api/tests/{tid}/readings", json=[{}]).status_code == 422
    assert client.post(f"/api/tests/{tid}/readings", json=[{"humidity_pct": 200}]).status_code == 422
    other = make_beam(client)
    fid = upload(client, other, SEQUENCE[:1])[0]
    assert client.patch(f"/api/tests/{tid}", json={"baseline_frame_id": fid}).status_code == 422


def test_cross_origin_write_refused(client):
    response = client.post("/api/tests", json={"name": "x"}, headers={"origin": "http://evil.example"})
    assert response.status_code == 403
    assert client.post("/api/tests", json={"name": "x"}, headers={"origin": "http://testserver"}).status_code == 201


def test_api_key(tmp_path):
    c = TestClient(create_app(data_dir=tmp_path, model_path=tmp_path / "none", api_key=SECRET))
    assert c.get("/api/tests").status_code == 401
    assert c.get("/api/tests", headers={"x-api-key": "wrong"}).status_code == 401
    assert c.get("/api/tests", headers={"x-api-key": SECRET}).status_code == 200


def test_csv_formula_is_neutralised(client):
    tid = make_beam(client)
    client.post(f"/api/tests/{tid}/readings", params={"source": "manual"}, json=[{"load_kn": -1}])
    text = client.get(f"/api/tests/{tid}/export/readings.csv").text
    assert "manual" in text and ",-1.0," in text  # numbers stay numbers


@pytest.mark.parametrize("bad", ["C:\\secret.txt", "file:///etc/passwd", "../x", "99", "gopher://h/x", "http://"])
def test_live_source_rejects_files(bad):
    with pytest.raises(ValueError):
        parse_source(bad)


def test_live_source_accepts_camera_and_streams():
    assert parse_source("0") == 0
    assert parse_source("rtsp://10.0.0.2:554/stream") == "rtsp://10.0.0.2:554/stream"


def test_mechanics():
    ref = mechanics.beam_reference(
        {"load_config": "four_point", "width_mm": 150, "depth_mm": 150, "span_mm": 450, "shear_span_mm": 150, "fck_mpa": 25}
    )
    # third-point loading of a prism: stress = P L / (b d^2)
    assert ref["stress_mpa_per_kn"] == pytest.approx(1000 * 450 / (150 * 150**2))
    assert ref["rupture_modulus_mpa"] == pytest.approx(3.5)
    assert ref["cracking_load_kn"] == pytest.approx(3.5 / ref["stress_mpa_per_kn"])


def test_coarse_camera_still_reports_an_exceeded_width():
    from crackmon.series import _summary

    test = {"analysis_mode": "sequence", "mm_per_px": 0.5, "load_config": "four_point"}
    crack = {"kind": "flexural", "length_px": 100, "length_mm": 50, "width_mm": 3.0}
    wide = _summary(test, [], [crack], [], [{}])
    assert wide["width_floor_mm"] == 2.5 and wide["serviceability"] == "exceeds"
    # too coarse to prove a hairline is within the limit
    assert _summary(test, [], [{**crack, "width_mm": None}], [], [{}])["serviceability"] == "unverifiable"


def test_roboflow_model_needs_its_key(tmp_path, monkeypatch):
    from crackmon import config

    monkeypatch.setattr(config, "ROBOFLOW_MODEL", "proj/1")
    monkeypatch.setattr(config, "ROBOFLOW_API_KEY", "")
    with pytest.raises(RuntimeError, match="ROBOFLOW_API_KEY"):
        create_app(data_dir=tmp_path, model_path=tmp_path / "none.onnx", api_key="")


def test_status_never_exposes_roboflow_key(tmp_path, monkeypatch):
    from crackmon import config

    monkeypatch.setattr(config, "ROBOFLOW_MODEL", "")
    c = TestClient(create_app(data_dir=tmp_path, model_path=tmp_path / "none.onnx", api_key=""))
    body = c.get("/api/status").json()
    assert body["model_kind"] is None and "key" not in str(body).lower()
