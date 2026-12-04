from pathlib import Path

import cv2
import numpy as np
import pytest

from crackmon import config
from crackmon.analysis import analyse
from crackmon.vision.alignment import align
from crackmon.vision.cracks import DetectParams, crack_mask, measure

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample"
SEQUENCE = sorted((SAMPLES / "flexural-2023-04-04").glob("*.jpg"))
BEAM = {"analysis_mode": "sequence", "setup": {"roi": [0, 132, 640, 121]}}


def synthetic_crack(width: int, angle: float) -> np.ndarray:
    big = np.full((1600, 1600), 190, np.uint8)
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * 600
    c = np.array([800, 800])
    cv2.line(big, tuple((c - d).astype(int)), tuple((c + d).astype(int)), 50, width * 4, cv2.LINE_AA)
    return cv2.GaussianBlur(cv2.resize(big, (400, 400), interpolation=cv2.INTER_AREA), (3, 3), 0.8)


@pytest.mark.parametrize("width", [3, 8, 18])
@pytest.mark.parametrize("angle", [90, 45, 10])
def test_measures_known_line(width, angle):
    img = synthetic_crack(width, angle)
    p = DetectParams(line_width_px=25)
    cracks, _ = measure(crack_mask(img, p), p, img)
    assert len(cracks) == 1
    assert cracks[0].width_px == pytest.approx(width, abs=1.0)
    assert cracks[0].length_px == pytest.approx(300, rel=0.12)
    assert cracks[0].angle_deg == pytest.approx(angle, abs=3)


def test_round_blob_is_not_a_crack():
    img = np.full((200, 200), 190, np.uint8)
    cv2.circle(img, (100, 100), 9, 40, -1)
    p = DetectParams(line_width_px=25)
    assert measure(crack_mask(img, p), p, img)[0] == []


def test_alignment_recovers_a_known_sag():
    rng = np.random.default_rng(1)
    base = np.full((300, 600), 120, np.uint8)
    face = cv2.GaussianBlur(rng.integers(150, 230, (100, 600), dtype=np.uint8), (0, 0), 2)
    base[100:200] = face
    sag = 12 * np.sin(np.pi * np.arange(600) / 599)
    ys, xs = np.mgrid[0:300, 0:600].astype(np.float32)
    bent = cv2.remap(base, xs, (ys - sag[None, :] - 5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    result = align(base, bent, (0, 92, 600, 116))
    assert result.deflection[300] == pytest.approx(12, abs=1.0)
    assert np.median(result.shift_y[:20]) == pytest.approx(5, abs=1.5)


def read(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def test_real_sequence_uncracked_frame_is_clean():
    out = analyse(read(SEQUENCE[2]), read(SEQUENCE[0]), BEAM)
    assert out.result["crack_count"] == 0
    assert abs(out.result["deflection_px"]) < 1.5


def test_real_sequence_loaded_frame_shows_cracks_and_sag():
    out = analyse(read(SEQUENCE[-1]), read(SEQUENCE[0]), BEAM)
    assert 7 <= out.result["crack_count"] <= 12
    assert 8 < out.result["deflection_px"] < 14
    # the crack that opens first sits under the right-hand loading point
    assert any(abs(c["cx"] - 444) < 8 for c in out.result["cracks"])


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="model not converted")
def test_model_separates_labelled_tiles():
    from crackmon.vision.classifier import CrackClassifier

    clf = CrackClassifier(config.MODEL_PATH)
    positive, _ = clf.predict([read(p) for p in sorted((SAMPLES / "tiles" / "positive").glob("*.jpg"))])
    negative, _ = clf.predict([read(p) for p in sorted((SAMPLES / "tiles" / "negative").glob("*.jpg"))])
    assert positive.min() > 0.9
    assert negative.max() < 0.1
