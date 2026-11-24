"""How well players keep one number: phase0's tracker numbers vs clearshot.follow.

    uv run --project pipeline python bench/follow_check.py

Per clip (bench outputs and the training matches):
  numbers per rally   how many numbers the people in the play area use during a rally,
                      on average (4 players: 4 is perfect)
  net crossings       times a number is on one side of the net and then the other inside
                      a rally (players don't cross mid-rally, so each is a mistake)
On clips with player boxes (001): name breaks along each labelled player (the scorecard's
"ID switches"), inside rallies and between them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from clearshot.follow import follow, in_play_area
from labels import load
from score import BOX_IOU, iou


def numbered(
    poses: list[dict], fps: float, new: bool
) -> list[list[tuple[int, list, list]]]:
    """Per pose frame: (number, box, foot_m) of the people in the play area with a number."""
    tracks = follow(poses, fps) if new else None
    out = []
    for i, p in enumerate(poses):
        row = []
        for j, q in enumerate(p["people"]):
            if q.get("foot_m") is None or not in_play_area(q["foot_m"]):
                continue
            k = tracks[i].get(j) if new else q.get("id")
            if k is not None:
                row.append((k, q["box"], q["foot_m"]))
        out.append(row)
    return out


def rally_counts(rows, frames: np.ndarray, rallies) -> tuple[float, int]:
    per, cross = [], 0
    for a, b in rallies:
        side: dict[int, bool] = {}
        nums = set()
        for i in np.flatnonzero((frames >= a) & (frames <= b)):
            for k, _, f in rows[i]:
                nums.add(k)
                near = f[1] < 0
                if k in side and side[k] != near and abs(f[1]) > 0.5:
                    cross += 1
                if abs(f[1]) > 0.5:
                    side[k] = near
        per.append(len(nums))
    return float(np.mean(per)) if per else 0.0, cross


def breaks(labels, boxes: dict, rallies) -> tuple[int, int, float]:
    """Name breaks along each labelled player (as the scorecard's ID switches), split into
    inside rallies and between them, and the share of labelled boxes matched."""
    inside = between = matched = total = 0
    for track in labels.player_boxes.tracks:
        last = None
        for s in track.samples:
            if s.frame not in boxes:
                continue
            total += 1
            best = max(
                boxes[s.frame], key=lambda kb: iou(s.bbox_px, kb[1]), default=None
            )
            if best is None or iou(s.bbox_px, best[1]) < BOX_IOU:
                continue
            matched += 1
            if last is not None and best[0] != last:
                if any(a <= s.frame <= b for a, b in rallies):
                    inside += 1
                else:
                    between += 1
            last = best[0]
    return inside, between, matched / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", default="f2575d7")
    args = ap.parse_args()
    clips = []
    for lab in sorted((BENCH / "labels").glob("[0-9]*.json")):
        fj = BENCH / "outputs" / args.outputs / lab.stem / "frames.json"
        if fj.exists():
            clips.append((lab.stem, fj, lab))
    for lab in sorted((ROOT / "train" / "labels").glob("BR*.json")):
        fj = ROOT / "train" / "outputs" / lab.stem / "frames.json"
        if fj.exists():
            clips.append((lab.stem, fj, lab))

    print("                 numbers per rally     net crossings      name breaks (001)")
    print("  clip           tracker  follow      tracker  follow    tracker  |  follow")
    for name, fj, lab in clips:
        doc = json.loads(fj.read_text())
        labels = load(lab)
        fps = doc["video"]["fps"]
        poses = doc["poses"]
        frames = np.array([p["frame"] for p in poses])
        rallies = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
        old = numbered(poses, fps, new=False)
        new = numbered(poses, fps, new=True)
        (po, co), (pn, cn) = (
            rally_counts(old, frames, rallies),
            rally_counts(new, frames, rallies),
        )
        txt = ""
        if "players" in labels.parts:
            res = []
            for rows in (old, new):
                boxes = {
                    p["frame"]: [(k, b) for k, b, _ in r]
                    for p, r in zip(poses, rows, strict=True)
                }
                res.append(breaks(labels, boxes, rallies))
            txt = "  |  ".join(f"{i} in rallies + {o} between" for i, o, _ in res)
        print(
            f"  {name:12} {po:7.1f}  {pn:6.1f}      {co:6}  {cn:6}    {txt}",
            flush=True,
        )


if __name__ == "__main__":
    main()
