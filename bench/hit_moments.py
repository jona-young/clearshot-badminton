"""Pick the hard moments of a match for hit labelling: short windows where today's hit
detector is likely wrong. Labelling every hit inside these windows (instead of whole
matches) teaches the detector where it fails.

    uv run --project pipeline --extra cuda python bench/hit_moments.py BR09 BR10 BR11 BR12 BR13

Needs phase0 run (train/outputs/<match>/frames.json), weights/hit_detect.pt and the live/dead
detector. Only live play counts (the live/dead detector's chance >= LIVE_CUTOFF somewhere in
the window). Each moment is a window of WINDOW_S seconds, and one of:
  unsure   the detector rises to UNSURE_LO-0.5 (below the 0.5 cutoff): hit or not?
  hidden   no shuttle dot from the shuttle finder for at least GAP_S
  no_box   one side of the net has fewer than 2 people boxed inside the lines for at least GAP_S
  serve    the first sure hit after DEAD_S of dead time (serves are often found late)
  sure     a sure hit (>= 0.5), as a check that the easy ones stay right
Windows that overlap an earlier pick are skipped; picks are spread over the match.
The detector's sure hits inside each window are saved with it as drafts (frame, side).
Saved to train/outputs/hit_moments/<match>.json (git-ignored); label with
bench/moment_label.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from clearshot.hit_detect.features import STEP_HZ, features, peaks
from clearshot.hit_detect.model import HitNet
from clearshot.live_dead.run import live_per_frame
from clearshot.shot_finder import LIVE_CUTOFF

TRAIN = ROOT / "train"
OUT = TRAIN / "outputs" / "hit_moments"
WINDOW_S = 2.0
GAP_S = 0.25
DEAD_S = 3.0
UNSURE_LO = 0.15
MIN_GAP_S = 0.25
HALF_W_M, HALF_L_M = 3.05, 6.7  # half the doubles court
IN_M = 0.3  # feet this far outside the lines still count (spectators sit ~1 m away)
# moments per match, by kind (picked in this order)
QUOTA = {"serve": 8, "unsure": 25, "hidden": 12, "no_box": 8, "sure": 7}


def runs(flag: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """(start, end) index ranges where flag is True for at least min_len entries."""
    out, start = [], None
    for i, v in enumerate([*flag, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    return out


def spread(cands: list[int], n: int) -> list[int]:
    """Up to n of the candidate frames, evenly spread over their sorted order."""
    cands = sorted(cands)
    if len(cands) <= n:
        return cands
    return [cands[round(i)] for i in np.linspace(0, len(cands) - 1, n)]


def moments(match: str, net: HitNet, device: str) -> dict:
    doc = json.loads((TRAIN / "outputs" / match / "frames.json").read_text())
    fps = doc["video"]["fps"]
    f0 = doc["shuttle"]["frame"][0]
    n_frames = len(doc["shuttle"]["frame"])
    live = live_per_frame(doc)
    is_live = live >= LIVE_CUTOFF

    x, steps = features(doc)
    p_hit, p_near, _ = net.predict(x, device)
    gap = max(1, round(MIN_GAP_S * STEP_HZ))
    half = round(WINDOW_S / 2 * fps)

    def live_at(f: int) -> bool:
        i = f - f0
        return bool(is_live[max(0, i - half) : i + half + 1].any())

    def score_at(f: int) -> float:
        return float(p_hit[int(np.argmin(np.abs(steps - f)))])

    sure = [f for f in peaks(p_hit, steps, 0.5, gap) if live_at(f)]
    unsure = [
        f for f in peaks(p_hit, steps, UNSURE_LO, gap)
        if score_at(f) < 0.5 and live_at(f)
    ]  # fmt: skip

    # serve: first sure hit after DEAD_S of no live play
    dead = runs(~is_live, round(DEAD_S * fps))
    serve = []
    for _, b in dead:
        after = [f for f in sure if f > b + f0]
        if after and after[0] - (b + f0) < 3 * fps:
            serve.append(after[0])

    # hidden: no raw shuttle-finder dot for GAP_S during live play
    raw = np.array([s == "tracknet" for s in doc["shuttle_raw"]["source"]])
    hidden = [f0 + (a + b) // 2 for a, b in runs(~raw & is_live, round(GAP_S * fps))]

    # no_box: a side of the net with < 2 people boxed on court, during live play
    pose_f = np.array([p["frame"] for p in doc["poses"]])
    short = np.zeros(len(pose_f), bool)
    for i, p in enumerate(doc["poses"]):
        ys = [
            q["foot_m"][1] for q in p["people"]
            if q.get("foot_m") and abs(q["foot_m"][0]) <= HALF_W_M + IN_M
            and abs(q["foot_m"][1]) <= HALF_L_M + IN_M
        ]  # fmt: skip
        short[i] = sum(y < 0 for y in ys) < 2 or sum(y > 0 for y in ys) < 2
    short &= is_live[np.clip(pose_f - f0, 0, n_frames - 1)]
    stride = max(1, int(np.median(np.diff(pose_f))))
    no_box = [
        int((pose_f[a] + pose_f[b]) // 2) for a, b in runs(short, max(1, round(GAP_S * fps / stride)))
    ]  # fmt: skip

    cands = {
        "serve": serve,
        "unsure": unsure,
        "hidden": hidden,
        "no_box": no_box,
        "sure": sure,
    }
    picked: list[dict] = []
    taken: list[int] = []
    for kind, n in QUOTA.items():
        free = [f for f in cands[kind] if all(abs(f - t) > 2 * half for t in taken)]
        for f in spread(free, n):
            if all(abs(f - t) > 2 * half for t in taken):
                taken.append(f)
                picked.append({
                    "kind": kind, "frame": int(f), "start": int(max(f0, f - half)),
                    "end": int(min(f0 + n_frames - 1, f + half)),
                    "detector": round(score_at(f), 2),
                })  # fmt: skip
    for m in picked:  # the detector's sure hits in each window: drafts for the labeller
        m["drafts"] = [
            [g, "near" if p_near[int(np.argmin(np.abs(steps - g)))] >= 0.5 else "far"]
            for g in sure if m["start"] <= g <= m["end"]
        ]  # fmt: skip
    picked.sort(key=lambda m: m["frame"])
    found = {k: len(v) for k, v in cands.items()}
    return {
        "match": match,
        "fps": fps,
        "window_s": WINDOW_S,
        "found": found,
        "moments": picked,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "hit_detect.pt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = HitNet.load(args.weights, device)
    OUT.mkdir(parents=True, exist_ok=True)
    for m in args.matches:
        res = moments(m, net, device)
        (OUT / f"{m}.json").write_text(json.dumps(res, indent=1) + "\n")
        kinds = {k: sum(x["kind"] == k for x in res["moments"]) for k in QUOTA}
        print(f"{m}: {len(res['moments'])} moments {kinds}   (found {res['found']})")


if __name__ == "__main__":
    main()
