"""Score the pipeline's hits and names (clearshot.hit_names) on the bench clips, with no labels.

    uv run --project pipeline --extra cuda python bench/hit_names_bench.py
    uv run --project pipeline --extra cuda python bench/hit_names_bench.py --labelled-rallies

By default the pipeline finds the rallies itself (live/dead detector + hit detector), as it
will on a new video. With --labelled-rallies it is given the labelled serve and rally end of
each rally and the labelled serving side, as the old bench count was (bench/hit_who.py): the
gap between the two runs is what finding the rallies costs.

With --train, training matches BR09-13 instead: whole matches from 0-0 that no model in the
chain was trained on.

Labels are used only to score, plus each clip's kind of starting score (bench/labels/
starts.json, which the app will ask for). A hit is found when it is within HIT_TOL_S of a
labelled hit (one to one). The code's names are 1-4; each clip's names are matched one to one
to the labelled players p1-p4 in the way that makes the most found hits right.
Per clip and in all, out of the labelled hits: not found, found but no player picked, wrong
name, right; plus the hits reported that match no labelled hit (fake), and rallies found.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from clearshot.hit_names import hit_names  # noqa: E402
from hit_sides import TEAM  # noqa: E402
from hit_sides import rally_sides as team_sides  # noqa: E402
from labels import load  # noqa: E402
from score import HIT_TOL_S, match_frames  # noqa: E402

TRAIN = ROOT / "train"
UNEVEN = set(json.loads((BENCH / "labels" / "starts.json").read_text())["uneven"])


def score_clip(rallies, labels, fps: float) -> dict:
    truth = [(h.frame, h.player_id) for r in labels.rallies for h in r.hits]
    # only from the first labelled serve (BR12's labels start at 1:53)
    start = labels.rallies[0].hits[0].frame - round(0.5 * fps)
    rallies = [r for r in rallies if r.end_frame >= start]
    found = [h for r in rallies for h in r.hits if h.frame >= start]
    m = match_frames(
        [f for f, _ in truth], [h.frame for h in found], max(1, round(HIT_TOL_S * fps))
    )
    players = sorted({p for _, p in truth})
    names = sorted({h.player for h in found if h.player is not None})
    counts = np.zeros((len(names), len(players)), int)
    for i, j in m:
        if found[j].player is not None:
            counts[names.index(found[j].player), players.index(truth[i][1])] += 1
    rows, cols = linear_sum_assignment(-counts) if names else ([], [])
    to_label = {names[a]: players[b] for a, b in zip(rows, cols, strict=True)}
    t = {"labelled": len(truth), "found": len(m), "picked": 0, "right": 0,
         "fake": len(found) - len(m), "rallies": len(rallies),
         "rallies_labelled": len(labels.rallies)}  # fmt: skip
    for i, j in m:
        if found[j].player is not None:
            t["picked"] += 1
            t["right"] += to_label.get(found[j].player) == truth[i][1]
    return t


def line(name: str, d: dict) -> str:
    n = d["labelled"]
    return (
        f"  {name}: {n} hits = {n - d['found']} not found + {d['found'] - d['picked']} no player"
        f" + {d['picked'] - d['right']} wrong name + {d['right']} right ({d['right'] / n:.1%})"
        f"   | {d['fake']} fake hits, {d['rallies']} rallies found of {d['rallies_labelled']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--outputs", default="f2575d7", help="bench/outputs/<this>/<clip>/frames.json")
    ap.add_argument("--labelled-rallies", action="store_true",
                    help="give the pipeline the labelled rallies and serving side")  # fmt: skip
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--train", nargs="*", metavar="MATCH",
                    help="score these training matches instead (default BR09-13, which no model "
                         "in the chain was trained on)")  # fmt: skip
    args = ap.parse_args()
    total: dict[str, int] = {}
    t0 = time.monotonic()
    if args.train is not None:
        matches = args.train or [f"BR{i:02d}" for i in range(9, 14)]
        items = [(TRAIN / "labels" / f"{m}.json", TRAIN / "outputs" / m / "frames.json")
                 for m in matches]  # fmt: skip
    else:
        items = [(lab, BENCH / "outputs" / args.outputs / lab.stem / "frames.json")
                 for lab in sorted((BENCH / "labels").glob("[0-9]*.json"))
                 if not args.clips or lab.stem in args.clips]  # fmt: skip
    for lab, fj in items:
        doc = json.loads(fj.read_text())
        labels = load(lab)
        given = near = None
        if args.labelled_rallies:
            given = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
            a_near = [x["a_near"] for x in team_sides(doc, labels)]
            near = [
                a_near[k] == (TEAM[r.hits[0].player_id] == "A")
                for k, r in enumerate(labels.rallies)
            ]
        rallies = hit_names(doc, ROOT / doc["video"]["path"], lab.stem in UNEVEN, given, near)
        d = score_clip(rallies, labels, doc["video"]["fps"])
        for k, v in d.items():
            total[k] = total.get(k, 0) + v
        print(line(lab.stem, d), flush=True)
    how = (
        "labelled rallies and serving side"
        if args.labelled_rallies
        else "rallies found by the code"
    )
    print(f"\nAll ({how}), {time.monotonic() - t0:.0f} s")
    print(line("all", total))


if __name__ == "__main__":
    main()
