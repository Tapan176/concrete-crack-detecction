import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dataset_prepare", ROOT / "tools" / "dataset_prepare.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def test_whole_sources_share_a_split():
    names = [f"beam{i}" for i in range(8)]
    split = prep.assign_splits(names, seed=1)
    assert set(split) == set(names)
    assert {"train", "valid", "test"} <= set(split.values())


def test_too_few_sources_never_pretend_to_split(capsys):
    assert set(prep.assign_splits(["a", "b"], seed=1).values()) == {"train"}
    assert "WARNING" in capsys.readouterr().err


def test_export_writes_valid_coco_and_manifest(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    src = tmp_path / "beam"
    src.mkdir()
    base = (rng.normal(150, 3, (200, 300))).clip(0, 255).astype(np.uint8)
    cracked = base.copy()
    cv2.line(cracked, (150, 20), (150, 180), 60, 3)
    for name, img in (("f1", base), ("f2", cracked)):
        cv2.imwrite(str(src / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(out), "--source", f"b1={src}"])
    prep.main()

    coco = json.loads((out / "preannotations.coco.json").read_text())
    assert [i["file_name"] for i in coco["images"]] == ["b1__f1.jpg", "b1__f2.jpg"]
    assert all(a["image_id"] == 2 for a in coco["annotations"]), "baseline frame must have no proposals"
    assert coco["annotations"], "the drawn crack should be proposed"
    for a in coco["annotations"]:
        assert len(a["segmentation"][0]) >= 6 and a["area"] > 0
    assert (out / "manifest.csv").read_text().splitlines()[0] == "file,source,split"


def test_rejects_unsafe_source_names(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path), "--source", "a__b=" + str(tmp_path)])
    with pytest.raises(SystemExit):
        prep.main()
