"""Create two demo tests from the sample photographs.

The photographs are real (flexural test, 4 April 2023, plus a close-up of a
cracked surface). NO load or sensor data survived from that day, so the load,
temperature and humidity values are SIMULATED and the specimen dimensions are
ILLUSTRATIVE. The dashboard labels the test accordingly.

    python tools/seed_demo.py
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crackmon import config  # noqa: E402
from crackmon.service import Service  # noqa: E402
from crackmon.store import Store  # noqa: E402

SEQUENCE = ROOT / "data" / "sample" / "flexural-2023-04-04"
CLOSEUP = ROOT / "data" / "sample" / "closeup"
DEMO_NAME = "Demo: flexural test, 4 Apr 2023"


def main() -> None:
    classifier = None
    if config.MODEL_PATH.exists():
        from crackmon.vision.classifier import CrackClassifier

        classifier = CrackClassifier(config.MODEL_PATH)
    else:
        print("model not found; seeding without the AI layer")
    service = Service(Store(config.DATA_DIR), classifier)

    for test in service.store.list_tests():
        if test["is_demo"]:
            service.delete_test(test["id"])

    beam = service.store.create_test(
        {
            "name": DEMO_NAME,
            "specimen_id": "DEMO-B1",
            "operator": "demo",
            "notes": "Real photographs. Load, temperature, humidity and specimen dimensions are simulated/illustrative.",
            "load_config": "four_point",
            "fck_mpa": 30,
            "width_mm": 150,
            "depth_mm": 200,
            "span_mm": 1800,
            "shear_span_mm": 600,
            "setup": {"roi": [0, 132, 640, 121]},
            "is_demo": 1,
        }
    )
    files = sorted(SEQUENCE.glob("frame*.jpg"))
    for path in files:
        raw = path.read_bytes()
        service.add_image(beam["id"], service.decode(raw), service.timestamp_from_name(path.name), "upload", raw)
        print("analysed", path.name)

    t0 = service.timestamp_from_name(files[0].name)
    duration = service.timestamp_from_name(files[-1].name) - t0
    readings = []
    for i in range(int(duration // 5) + 2):
        t = min(i * 5.0, duration)
        readings.append(
            {
                "ts": t0 + t,
                "load_kn": round(60 * (t / duration), 2),
                "temperature_c": round(31 + 0.6 * math.sin(t / 90), 2),
                "humidity_pct": round(48 + 1.5 * math.sin(t / 70 + 1), 2),
            }
        )
    service.store.add_readings(beam["id"], readings, "simulated")
    service.store.update_test(beam["id"], {"status": "completed"})

    wall = service.store.create_test(
        {"name": "Demo: close-up surface inspection", "analysis_mode": "single", "is_demo": 1, "status": "completed"}
    )
    for path in sorted(CLOSEUP.glob("*.jpg")):
        raw = path.read_bytes()
        service.add_image(wall["id"], service.decode(raw), None, "upload", raw)
        print("analysed", path.name)
    print(f"done. data in {config.DATA_DIR}")


if __name__ == "__main__":
    main()
