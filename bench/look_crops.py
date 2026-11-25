"""Cut out pictures of the players inside rallies, for training and checking the look model.

    uv run --project pipeline python bench/look_crops.py            # all bench clips + BR01-08

For each rally (from the labels: serve to rally end), about CROPS_PER_S pictures a second of
each followed player (clearshot.follow, by position: inside a rally the numbers hold), only
when their box overlaps nobody else's. Each picture is resized to CROP_H x CROP_W.
Saved per clip to train/outputs/look_crops/<clip>.npz (git-ignored): crops, and for each crop
its rally index, player number and frame. A clip already done is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from clearshot.follow import follow
from clearshot.phase0.pose import iou_matrix
from labels import load

OUT = ROOT / "train" / "outputs" / "look_crops"
CROP_H, CROP_W = 96, 48
CROPS_PER_S = 3.0
ALONE_IOU = 0.05


def clip_list(outputs: str = "f2575d7") -> list[tuple[str, Path, Path]]:
    out = []
    for lab in sorted((BENCH / "labels").glob("[0-9]*.json")):
        fj = BENCH / "outputs" / outputs / lab.stem / "frames.json"
        if fj.exists():
            out.append((lab.stem, fj, lab))
    for lab in sorted((ROOT / "train" / "labels").glob("BR*.json")):
        fj = ROOT / "train" / "outputs" / lab.stem / "frames.json"
        if fj.exists():
            out.append((lab.stem, fj, lab))
    return out


def wanted(
    doc: dict, labels, per_s: float = CROPS_PER_S
) -> dict[int, list[tuple[int, int, int]]]:
    """{frame: [(person index, rally index, player number)]} of the pictures to cut."""
    poses, fps = doc["poses"], doc["video"]["fps"]
    tracks = follow(poses, fps)
    step = max(1, round(fps / doc["pose_stride"] / per_s))
    out: dict[int, list] = {}
    for r_i, r in enumerate(labels.rallies):
        a, b = r.hits[0].frame, r.end_frame
        idx = [i for i, p in enumerate(poses) if a <= p["frame"] <= b][::step]
        for i in idx:
            people = poses[i]["people"]
            boxes = np.array([q["box"] for q in people], float).reshape(-1, 4)
            overlap = iou_matrix(boxes, boxes) - np.eye(len(boxes))
            for j, k in tracks[i].items():
                if overlap[j].max(initial=0.0) < ALONE_IOU:
                    out.setdefault(poses[i]["frame"], []).append((j, r_i, k))
    return out


def cut(item: tuple[str, Path, Path], per_s: float = CROPS_PER_S, prefix: str = "") -> str:
    name, fj, lab = item
    path = OUT / f"{prefix}{name}.npz"
    if path.exists():
        return f"{name}: exists, skipped"
    doc = json.loads(fj.read_text())
    want = wanted(doc, load(lab), per_s)
    by_frame = {p["frame"]: p for p in doc["poses"]}
    cap = cv2.VideoCapture(str(ROOT / doc["video"]["path"]))
    crops, meta = [], []
    f, last = 0, max(want, default=-1)
    while f <= last:
        if f in want:
            ok, img = cap.read()
            if not ok:
                break
            H, W = img.shape[:2]
            for j, r_i, k in want[f]:
                x1, y1, x2, y2 = by_frame[f]["people"][j]["box"]
                x1, y1 = max(int(x1), 0), max(int(y1), 0)
                x2, y2 = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
                if x2 - x1 < 8 or y2 - y1 < 16:
                    continue
                crops.append(
                    cv2.resize(
                        img[y1:y2, x1:x2],
                        (CROP_W, CROP_H),
                        interpolation=cv2.INTER_AREA,
                    )
                )
                meta.append((r_i, k, f))
        elif not cap.grab():
            break
        f += 1
    cap.release()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        crops=np.array(crops, np.uint8).reshape(-1, CROP_H, CROP_W, 3),
        meta=np.array(meta, int).reshape(-1, 3),
    )
    return f"{name}: {len(crops)} pictures"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--per-s", type=float, default=CROPS_PER_S, help="pictures a second")
    ap.add_argument("--prefix", default="", help="saved as <prefix><clip>.npz")
    ap.add_argument("--clips", nargs="*", help="only these clips")
    args = ap.parse_args()
    clips = [c for c in clip_list() if not args.clips or c[0] in args.clips]
    with Pool(args.jobs) as pool:
        for line in pool.starmap(cut, [(c, args.per_s, args.prefix) for c in clips]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
