"""Name the players of every bench clip and training match (steps 1-5) and save the names.

    uv run --project pipeline --extra cuda python bench/player_names.py

For each clip: follow the players by position (clearshot.follow), let the look model learn the
match (clearshot.look_model.learn_match) and correct partners with the serve rules
(clearshot.serve_rules.apply_rules). The look model used never saw the clip's server clicks:
BR01-04 use weights/look_b.pt (trained on BR05-08), everything else weights/look_a.pt.

Saved to train/outputs/names/<clip>.json (git-ignored):
  rallies     per rally {player number: name 1-4}
  to_label    {name: labelled player p1-p4}: the one pairing that fits the server clicks best
              (the code's names are just 1-4; this says who they are, for training and scoring)
  check       servers and partners whose name holds all match (as bench/look_model.py)
The serve side comes from the labels (the server's team and which side it was on). Clips that
start mid-game on an uneven score are listed in bench/labels/starts.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
import follow_check as fc
from clearshot.follow import rally_sides, serve_fronts
from clearshot.look_model import LookNet, cosine, learn_match, rally_fingerprints
from clearshot.serve_rules import apply_rules
from hit_sides import rally_sides as team_sides
from labels import load
from look_crops import clip_list
from look_model import FOLD_A, TEAM, load_crops, true_score, truth

OUT = ROOT / "train" / "outputs" / "names"
UNEVEN = set(json.loads((BENCH / "labels" / "starts.json").read_text())["uneven"])


def to_label(pairings: list[dict], facts) -> dict[int, str]:
    players = sorted({p for *_, p in facts})
    names = sorted({int(pairings[r].get(k, k)) for r, k, _ in facts})
    counts = np.zeros((len(players), len(names)), int)
    for r, k, p in facts:
        counts[players.index(p), names.index(int(pairings[r].get(k, k)))] += 1
    rows, cols = linear_sum_assignment(-counts)
    return {names[c]: players[r] for r, c in zip(rows, cols, strict=True)}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {k: LookNet.load(ROOT / "weights" / f"look_{k}.pt", device) for k in "ab"}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fj, lab in clip_list():
        doc = json.loads(fj.read_text())
        labels = load(lab)
        poses, fps = doc["poses"], doc["video"]["fps"]
        rallies = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
        tracks = fc.follow(poses, fps)
        sides = rally_sides(poses, tracks, rallies)
        crops, meta = load_crops(name)
        net = nets["b" if name in FOLD_A else "a"]
        learned, linked = learn_match(net, crops, meta, len(rallies), device, sides)
        looks = rally_fingerprints(
            learned.fingerprints(crops, device), meta, len(rallies)
        )
        a_near = [x["a_near"] for x in team_sides(doc, labels)]
        serve_near = [
            a_near[r] == (TEAM[rr.hits[0].player_id] == "A")
            for r, rr in enumerate(labels.rallies)
        ]
        fronts = serve_fronts(poses, tracks, [f for f, _ in rallies], fps)
        team_of = {k: int(v) for k, v in sides[0].items()}
        named = apply_rules(
            linked, fronts, serve_near, team_of, looks, cosine, uneven=name in UNEVEN
        )
        facts = truth(name, poses, tracks, labels)
        ok, n = true_score(named, facts)
        doc_out = {
            "clip": name,
            "rallies": [{str(int(k)): int(v) for k, v in p.items()} for p in named],
            "to_label": {str(k): v for k, v in to_label(named, facts).items()},
            "check": [ok, n],
        }
        (OUT / f"{name}.json").write_text(json.dumps(doc_out, indent=1))
        print(f"{name}: names hold for {ok}/{n} servers and partners", flush=True)


if __name__ == "__main__":
    main()
