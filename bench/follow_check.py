"""How well players keep one number: phase0's tracker numbers vs clearshot.follow, by position
only and with the players' colours (read from the video once, saved as looks.npz next to
frames.json; BR matches take a few minutes each the first time).

    uv run --project pipeline python bench/follow_check.py

Per clip (bench outputs and the training matches):
  serves              at each labelled serve, the number of the server; serves that agree
                      with one fixed pairing of labelled players and numbers
  net crossings       times a number is on one side of the net and then the other inside
                      a rally (players don't cross mid-rally, so each is a mistake)
On clips with player boxes (001): name breaks along each labelled player (the scorecard's
"ID switches"), inside rallies and between them, leaving out moments when the detector saw
one box for two overlapping players.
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
from clearshot.looks import video_looks
from hit_sides import _dot_near, hit_sides
from labels import load
from scipy.optimize import linear_sum_assignment
from score import BOX_IOU, iou


def player_looks(video: Path, poses: list[dict], cache: Path) -> dict:
    """Colours of every person in the play area, read from the video once and saved."""
    if cache.exists():
        z = np.load(cache)
        return {
            (int(i), int(j)): v for (i, j), v in zip(z["keys"], z["looks"], strict=True)
        }
    looks = video_looks(
        video,
        poses,
        lambda q: (
            q.get("kpts") is not None
            and q.get("foot_m") is not None
            and in_play_area(q["foot_m"])
        ),
    )
    keys = np.array(list(looks), int).reshape(-1, 2)
    np.savez_compressed(cache, keys=keys, looks=np.array(list(looks.values())))
    return looks


def numbered(
    poses, fps: float, new: bool, looks=None
) -> list[list[tuple[int, list, list]]]:
    """Per pose frame: (number, box, foot_m) of the people in the play area with a number."""
    tracks = follow(poses, fps, looks) if new else None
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
    inside rallies and between them, and the share of labelled boxes matched. Moments when
    two labelled players match the same box (the detector saw one person where two overlap)
    are skipped: whichever name that box gets, one of them breaks."""
    found: dict[
        tuple[str, int], tuple[int, int]
    ] = {}  # (player, frame) -> (box index, name)
    total = 0
    for track in labels.player_boxes.tracks:
        for s in track.samples:
            if s.frame not in boxes:
                continue
            total += 1
            cands = boxes[s.frame]
            best = max(
                range(len(cands)),
                key=lambda c: iou(s.bbox_px, cands[c][1]),
                default=None,
            )
            if best is not None and iou(s.bbox_px, cands[best][1]) >= BOX_IOU:
                found[track.player_id, s.frame] = (best, cands[best][0])
    count: dict[tuple[int, int], int] = {}
    for (_, f), (c, _) in found.items():
        count[f, c] = count.get((f, c), 0) + 1
    inside = between = 0
    for track in labels.player_boxes.tracks:
        last = None
        for s in track.samples:
            hit = found.get((track.player_id, s.frame))
            if hit is None or count[s.frame, hit[0]] > 1:
                continue
            if last is not None and hit[1] != last:
                if any(a <= s.frame <= b for a, b in rallies):
                    inside += 1
                else:
                    between += 1
            last = hit[1]
    return inside, between, len(found) / max(total, 1)


def serve_check(doc: dict, rows, labels) -> tuple[int, int]:
    """At each labelled serve, the numbered person on the server's side with a wrist nearest
    the dot is taken as the server. Each labelled player is then paired with one number (the
    pairing that agrees with the most serves); returns (serves that agree, serves checked).
    Names that hold all match agree on every serve; names that get mixed up between rallies
    don't."""
    pf = np.array([p["frame"] for p in doc["poses"]])
    sides = dict(hit_sides(doc, labels))
    pairs = []
    for r in labels.rallies:
        serve = r.hits[0]
        near = sides.get(serve.frame)
        dot = _dot_near(doc["shuttle"], doc["video"]["start_frame"], serve.frame)
        if near is None or dot is None:
            continue
        i = int(np.argmin(np.abs(pf - serve.frame)))
        people = doc["poses"][i]["people"]
        best, who = np.inf, None
        for k, box, foot in rows[i]:
            if (foot[1] < 0) != near:
                continue
            q = next(q for q in people if q["box"] == box)
            h = max(box[3] - box[1], 1.0)
            for w in (9, 10):
                x, y, c = q["kpts"][w]
                d = np.hypot(x - dot[0], y - dot[1]) / h
                if c >= 0.3 and d < best:
                    best, who = d, k
        if who is not None:
            pairs.append((serve.player_id, who))
    if not pairs:
        return 0, 0
    players = sorted({a for a, _ in pairs})
    numbers = sorted({b for _, b in pairs})
    counts = np.zeros((len(players), len(numbers)), int)
    for a, b in pairs:
        counts[players.index(a), numbers.index(b)] += 1
    r_, c_ = linear_sum_assignment(-counts)
    return int(counts[r_, c_].sum()), len(pairs)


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

    print("  each column: tracker | position | +look")
    print(
        "  clip     net crossings in rallies   serves with the same name    name breaks (in + between)"
    )
    total = np.zeros(3, int)
    serves = np.zeros(3, int)
    served = np.zeros(3, int)
    for name, fj, lab in clips:
        doc = json.loads(fj.read_text())
        labels = load(lab)
        fps = doc["video"]["fps"]
        poses = doc["poses"]
        frames = np.array([p["frame"] for p in poses])
        rallies = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
        looks = player_looks(
            ROOT / doc["video"]["path"], poses, fj.with_name("looks.npz")
        )
        runs = [
            numbered(poses, fps, new=False),
            numbered(poses, fps, new=True),
            numbered(poses, fps, new=True, looks=looks),
        ]
        cross = [rally_counts(r, frames, rallies)[1] for r in runs]
        total += cross
        sv = [serve_check(doc, r, labels) for r in runs]
        serves += np.array([a for a, _ in sv])
        served += np.array([b for _, b in sv])
        txt = ""
        if "players" in labels.parts:
            res = []
            for rows in runs:
                boxes = {
                    p["frame"]: [(k, b) for k, b, _ in r]
                    for p, r in zip(poses, rows, strict=True)
                }
                res.append(breaks(labels, boxes, rallies))
            txt = " | ".join(f"{i} + {o}" for i, o, _ in res)
        sv_txt = " | ".join(f"{x:3}/{y:<3}" for x, y in sv)
        print(
            f"  {name:6} {cross[0]:5} | {cross[1]:3} | {cross[2]:3}    {sv_txt}    {txt}",
            flush=True,
        )
    sv_txt = " | ".join(f"{x:3}/{y:<3}" for x, y in zip(serves, served, strict=True))
    print(f"  {'all':6} {total[0]:5} | {total[1]:3} | {total[2]:3}    {sv_txt}")


if __name__ == "__main__":
    main()
