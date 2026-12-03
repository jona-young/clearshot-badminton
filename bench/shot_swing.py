"""A few numbers per labelled hit about the hitter's racket arm, for the shot type check.

The hitter: the dot nearest the hit's moment (the shuttle on the racket) gives a first guess,
the on-court person with a wrist nearest it. The hitter's side of the net then comes from the
whole rally (sides take turns hit by hit; a majority of the first guesses decides which side
starts), and the hitter is the person on that side with a wrist nearest the dot. The racket arm
is the one whose wrist is nearer the dot. (Picking from the first dot after the hit, as the
pipeline's hitter_lookup does, picked the partner or nobody for many smashes: the shuttle is
already far from the hitter by then.) Body points (phase0 frames.json, COCO order) come every
few frames; each number uses the pose nearest the time it needs. Picture y grows downwards,
so heights are turned round ("above" = positive). Lengths are in the hitter's box heights, so
near and far players compare.

Numbers per hit:
  found         1 if the hitter and their racket arm were found (else all 0)
  wrist_shldr   wrist above the shoulder at the hit
  wrist_nose    wrist above the nose at the hit
  elbow_shldr   elbow above the shoulder at the hit
  wrist_side    wrist out to the side of the hips' middle
  reach         wrist to shoulder distance
  up_speed      wrist's upward speed through the hit (0.15 s before to 0.1 s after), per s
  speed         wrist's total speed through the hit, per s
  back_up       wrist above the shoulder 0.3 s before the hit (the backswing)
  backswing     how far the wrist moved from 0.3 s before to the hit
Saved in bench/outputs/shot_swing/<match>.json (not in git), keyed by hit frame.

    uv run --project pipeline python bench/shot_swing.py BR01 BR06 BR12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from clearshot.phase0.shuttle_clean import from_block

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
OUTPUTS = (TRAIN / "clips").resolve().parent / "outputs"  # outputs live in the main checkout
SAVE = BENCH / "outputs" / "shot_swing"

NAMES = [
    "found", "wrist_shldr", "wrist_nose", "elbow_shldr", "wrist_side", "reach",
    "up_speed", "speed", "back_up", "backswing",
]  # fmt: skip
NOSE, SHOULDER, ELBOW, WRIST, HIP = 0, (5, 6), (7, 8), (9, 10), (11, 12)
BEFORE_S, AFTER_S, BACK_S = 0.15, 0.1, 0.3
LOOK_S = 0.1  # the dot nearest the hit is looked for this long either side


def run(match: str) -> str:
    labels = json.loads((TRAIN / "labels" / f"{match}.json").read_text())
    doc = json.loads((OUTPUTS / match / "frames.json").read_text())
    fps = doc["video"]["fps"]
    track = from_block(doc["shuttle"])
    x, y, vis = track.x, track.y, track.source > 0
    poses = {p["frame"]: p["people"] for p in doc["poses"]}
    keys = np.array(sorted(poses))

    def people_at(frame: float) -> list[dict]:
        return poses[int(keys[np.argmin(np.abs(keys - frame))])]

    def same_person(frame: float, pid: int) -> np.ndarray | None:
        for q in people_at(frame):
            if q["id"] == pid:
                return np.array(q["kpts"], float)
        return None

    def dot_at(f: int) -> np.ndarray | None:
        span = round(LOOK_S * fps)
        for d in sorted(range(-span, span + 1), key=abs):
            g = f + d
            if 0 <= g < len(vis) and vis[g]:
                return np.array([x[g], y[g]])
        return None

    def nearest(f: int, dot: np.ndarray, side: int | None) -> dict | None:
        """The on-court person (on side 0 near / 1 far, if given) with a wrist nearest the dot,
        in their own box heights."""
        best, best_d = None, np.inf
        for q in people_at(f):
            if not q.get("on_court") or (side is not None and (q["foot_m"][1] > 0) != side):
                continue
            k = np.array(q["kpts"], float)
            hgt = max(q["box"][3] - q["box"][1], 1.0)
            d = min(np.linalg.norm(k[w, :2] - dot) for w in WRIST) / hgt
            if d < best_d:
                best, best_d = q, d
        return best

    out: dict[str, list[float]] = {}
    for r in labels["rallies"]:
        hf = [h["frame"] for h in r["hits"]]
        dots = [dot_at(f) for f in hf]
        # side of the first hit: majority of first guesses, each turned back by its hit number
        votes = [0, 0]
        for j, (f, dot) in enumerate(zip(hf, dots, strict=True)):
            q = None if dot is None else nearest(f, dot, None)
            if q is not None:
                votes[int(q["foot_m"][1] > 0) ^ (j % 2)] += 1
        first = int(votes[1] > votes[0])
        for j, (f, dot) in enumerate(zip(hf, dots, strict=True)):
            out[str(f)] = [0.0] * len(NAMES)
            if dot is None:
                continue
            person = nearest(f, dot, first ^ (j % 2))
            if person is None:
                continue
            k = np.array(person["kpts"], float)
            hgt = person["box"][3] - person["box"][1]
            if hgt <= 0:
                continue
            arm = int(np.argmin([np.linalg.norm(k[w, :2] - dot) for w in WRIST]))
            s, e, w = SHOULDER[arm], ELBOW[arm], WRIST[arm]
            up = lambda a, b: (b[1] - a[1]) / hgt  # noqa: E731  a above b, in box heights
            hips_x = (k[HIP[0], 0] + k[HIP[1], 0]) / 2

            def wrist_at(t: float) -> np.ndarray | None:
                kk = same_person(f + t * fps, person["id"])
                return None if kk is None else kk[w, :2]

            before, after, back = wrist_at(-BEFORE_S), wrist_at(AFTER_S), wrist_at(-BACK_S)
            up_speed = speed = back_up = backswing = 0.0
            if before is not None and after is not None:
                d = (after - before) / hgt / (BEFORE_S + AFTER_S)
                up_speed, speed = float(-d[1]), float(np.linalg.norm(d))
            if back is not None:
                back_up = float((k[s, 1] - back[1]) / hgt)
                backswing = float(np.linalg.norm(k[w, :2] - back) / hgt)
            out[str(f)] = [
                1.0, up(k[w], k[s]), up(k[w], k[NOSE]), up(k[e], k[s]),
                float(abs(k[w, 0] - hips_x) / hgt), float(np.linalg.norm(k[w, :2] - k[s, :2]) / hgt),
                up_speed, speed, back_up, backswing,
            ]  # fmt: skip
    SAVE.mkdir(parents=True, exist_ok=True)
    (SAVE / f"{match}.json").write_text(
        json.dumps({"names": NAMES, "hits": out}, separators=(",", ":")) + "\n"
    )
    found = sum(v[0] for v in out.values())
    return f"{match}: hitter's arm found for {int(found)}/{len(out)} hits"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matches", nargs="+")
    for m in ap.parse_args().matches:
        print(run(m), flush=True)


if __name__ == "__main__":
    main()
