"""Turn lab photographs and video into a dataset ready for Roboflow annotation.

    python tools/dataset_prepare.py --out datasets/lab \
        --source beam-2023-04-04=data/sample/flexural-2023-04-04 \
        --source beam-b2=D:/footage/beam2.mp4 --every-s 10

A SOURCE is one physical specimen / test session (folder of images, or a video).
Frames from one source never end up in two splits: neighbouring frames of the
same beam are near-duplicates, so splitting frame by frame would leak the test
set into training and the metrics would be meaningless.

Writes, under --out:
  images/<source>__<frame>.jpg     the frames
  preannotations.coco.json         PROPOSED crack polygons (COCO, one class "crack")
  manifest.csv                     file, source, split

The proposals come from this project's own classical detector, so they carry its
mistakes (shadows, rig edges, widths under ~5 px). They are a head start for a
human annotator, never ground truth. Do not train on them unreviewed: the model
would only learn to imitate the detector.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crackmon.analysis import analyse  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MIN_AREA_PX = 12


def read_source(path: Path, every_s: float):
    """Yield (frame_name, BGR image) for a folder of images or a video."""
    if path.is_dir():
        for p in sorted(path.iterdir()):
            if p.suffix.lower() in IMAGE_SUFFIXES:
                img = cv2.imread(str(p))
                if img is not None:
                    yield p.stem, img
        return
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise SystemExit(f"{path}: not a folder, image folder or video")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"{path}: cannot open video")
    next_at, index = 0.0, 0
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t + 1e-3 >= next_at:
                ok, frame = cap.retrieve()
                if ok:
                    yield f"t{t:08.2f}s", frame
                    next_at = t + every_s
            index += 1
    finally:
        cap.release()


def propose(frame: np.ndarray, baseline: np.ndarray | None, roi) -> list[list[float]]:
    """Polygons (flat x,y lists in full-frame pixels) of detected cracks."""
    H, W = frame.shape[:2]
    test = {"analysis_mode": "sequence" if baseline is not None else "single", "setup": {"roi": roi} if roi else {}}
    result = analyse(frame, baseline, test, classifier=None)
    x, y, w, h = result.result["roi"]
    mask = cv2.resize(result.mask, (w, h), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((H, W), np.uint8)
    full[y : y + h, x : x + w] = mask
    full = cv2.dilate(full, np.ones((3, 3), np.uint8))  # hairline masks are 1-2 px; give the polygon some body
    contours, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA_PX:
            continue
        c = cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2)
        if len(c) >= 3:
            polygons.append([float(v) for pt in c for v in pt])
    return polygons


def assign_splits(sources: list[str], seed: int) -> dict[str, str]:
    """Whole sources go to one split. Needs at least 3 sources to be meaningful."""
    if len(sources) < 3:
        print(
            f"WARNING: {len(sources)} source(s). A leak-free train/valid/test split needs at least 3 independent "
            "beams or sessions (ideally 8+). Everything is marked 'train'; do NOT report accuracy from this data.",
            file=sys.stderr,
        )
        return {s: "train" for s in sources}
    order = sources[:]
    random.Random(seed).shuffle(order)
    n = len(order)
    n_test = max(1, round(n * 0.15))
    n_valid = max(1, round(n * 0.2))
    split = {}
    for i, s in enumerate(order):
        split[s] = "test" if i < n_test else "valid" if i < n_test + n_valid else "train"
    return split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--source", action="append", required=True, metavar="NAME=PATH", help="repeat once per specimen/session")
    ap.add_argument("--every-s", type=float, default=10.0, help="seconds between frames taken from a video")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="beam region; restricts proposals")
    ap.add_argument("--no-proposals", action="store_true", help="export images and manifest only")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    sources: dict[str, Path] = {}
    for item in args.source:
        name, _, p = item.partition("=")
        if not name or not p or "__" in name or any(ch in name for ch in r'\/:*?"<>| '):
            raise SystemExit(f"bad --source '{item}': use NAME=PATH, NAME without spaces or '__'")
        if name in sources:
            raise SystemExit(f"duplicate source name {name}")
        sources[name] = Path(p)

    images_dir = args.out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    split_of = assign_splits(list(sources), args.seed)

    coco = {"info": {"description": "PROPOSED labels, not reviewed"}, "images": [], "annotations": [], "categories": [{"id": 1, "name": "crack"}]}
    rows, ann_id = [], 1
    for name, path in sources.items():
        baseline = None
        count = 0
        for frame_name, frame in read_source(path, args.every_s):
            if baseline is None:
                baseline = frame  # the first frame is the unloaded beam
            file = f"{name}__{frame_name}.jpg"
            cv2.imwrite(str(images_dir / file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            H, W = frame.shape[:2]
            image_id = len(coco["images"]) + 1
            coco["images"].append({"id": image_id, "file_name": file, "width": W, "height": H})
            if not args.no_proposals and count > 0:  # the baseline frame has no new cracks by definition
                for poly in propose(frame, baseline, args.roi):
                    xs, ys = poly[0::2], poly[1::2]
                    box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
                    area = 0.5 * abs(sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs))))
                    coco["annotations"].append(
                        {"id": ann_id, "image_id": image_id, "category_id": 1, "segmentation": [poly], "bbox": box, "area": area, "iscrowd": 0}
                    )
                    ann_id += 1
            rows.append((file, name, split_of[name]))
            count += 1
        print(f"{name}: {count} frames -> {split_of[name]}")

    (args.out / "preannotations.coco.json").write_text(json.dumps(coco))
    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "split"])
        w.writerows(rows)
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} proposed polygons -> {args.out}")


if __name__ == "__main__":
    main()
