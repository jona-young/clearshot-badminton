"""Cut pictures of the hitters you clicked, named by the labelled player, for the look model.

    uv run --project pipeline python bench/hitter_crops.py      # BR01-08 and the bench clips

For every hitter click (train/labels/hitters/<clip>.json: the hitter's box at a hit) the
picture of that box, plus the same person on up to AROUND body-point frames either side (the
box overlapping it most, as the hit pictures in bench/hit_who.py). Each picture is named by the
labelled player of that hit (p1-p4), so pictures of one name are one person all match, and the
two partners of a team are told apart even right after they cross.
Saved per clip to train/outputs/look_crops/hitters_<clip>.npz (git-ignored): crops, and per
crop its player (1-4), the hit frame and its own frame. A clip already done is skipped.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from clearshot.phase0.pose import iou_matrix
from labels import load
from look_crops import CROP_H, CROP_W, OUT, clip_list

HITTERS = ROOT / "train" / "labels" / "hitters"
AROUND = 2


def wanted(doc: dict, labels, clicks: dict) -> dict[int, list[tuple[list, int, int]]]:
    """{frame: [(box, player 1-4, hit frame)]} of the pictures to cut."""
    poses = doc["poses"]
    pf = np.array([p["frame"] for p in poses])
    player = {h.frame: int(h.player_id[1]) for r in labels.rallies for h in r.hits}
    out: dict[int, list] = {}
    for hit, ck in clicks.items():
        p = player.get(int(hit))
        if p is None:
            continue
        out.setdefault(ck["frame"], []).append((ck["box"], p, int(hit)))
        i0 = int(np.argmin(np.abs(pf - ck["frame"])))
        for step in (-1, 1):
            i, box = i0, ck["box"]
            for _ in range(AROUND):
                i += step
                if not 0 <= i < len(poses) or not poses[i]["people"]:
                    break
                boxes = np.array([q["box"] for q in poses[i]["people"]], float)
                ov = iou_matrix(np.array([box], float), boxes)[0]
                if ov.max() < 0.3:
                    break
                box = poses[i]["people"][int(ov.argmax())]["box"]
                out.setdefault(int(pf[i]), []).append((box, p, int(hit)))
    return out


def cut(item: tuple[str, Path, Path]) -> str:
    name, fj, lab = item
    path = OUT / f"hitters_{name}.npz"
    if path.exists():
        return f"{name}: exists, skipped"
    if not (HITTERS / f"{name}.json").exists():
        return f"{name}: no hitter clicks"
    doc = json.loads(fj.read_text())
    clicks = json.loads((HITTERS / f"{name}.json").read_text())["hitters"]
    want = wanted(doc, load(lab), clicks)
    cap = cv2.VideoCapture(str(ROOT / doc["video"]["path"]))
    crops, meta = [], []
    f, last = 0, max(want, default=-1)
    while f <= last:
        if f in want:
            ok, img = cap.read()
            if not ok:
                break
            H, W = img.shape[:2]
            for (x1, y1, x2, y2), p, hit in want[f]:
                x1, y1 = max(int(x1), 0), max(int(y1), 0)
                x2, y2 = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
                if x2 - x1 < 8 or y2 - y1 < 16:
                    continue
                pic = cv2.resize(img[y1:y2, x1:x2], (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)
                crops.append(pic)
                meta.append((p, hit, f))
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
    with Pool(4) as pool:
        for msg in pool.imap_unordered(cut, clip_list()):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
