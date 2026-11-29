"""Train the look model on our own videos (no labels), then check whether it keeps the
players' names between rallies.

    uv run --project pipeline python bench/look_crops.py                 # pictures first
    uv run --project pipeline --extra cuda python bench/look_model.py    # train + check
    uv run --project pipeline --extra cuda python bench/look_model.py --load   # check only

Training uses the pictures of the training matches (--train, default BR01-08). Inside each
rally, pictures of one player number are one person and pictures of two numbers are two
people. With --clicks, the server clicks (train/labels/servers/) also name the server and
partner of each rally, so one player's pictures across all rallies of a match are one person.
Nothing is assumed across matches (the same people may play again).
Each step takes a few rallies, a few pictures of each number in them, and pulls each
picture's fingerprint towards the furthest picture of the same number and away from the
nearest picture of another number (by at least MARGIN).

The check (all bench clips and training matches; the bench clips are never trained on):
players are followed by position inside rallies, then rallies are linked by
  colours   each number's average colours in the rally (clearshot.looks)
  model     each number's average fingerprint in the rally
and the serve check of follow_check.py says at how many labelled serves the server keeps one
name all match. "position" is no linking at all.
The model is saved to weights/look.pt (weights never go in git).
"""

from __future__ import annotations

import argparse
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
from clearshot.follow import link_rallies, rally_sides, serve_fronts
from clearshot.look_model import LookNet, cosine, rally_fingerprints, train_step
from clearshot.looks import look_distance
from clearshot.phase0.pose import iou_matrix
from clearshot.serve_rules import apply_rules
from hit_sides import rally_sides as team_sides
from labels import load
from look_crops import OUT, clip_list


def load_crops(name: str):
    z = np.load(OUT / f"{name}.npz")
    return z["crops"], z["meta"]  # meta: rally index, number, frame


def groups(meta: np.ndarray, offset: int) -> list[list[np.ndarray]]:
    """Per rally: the picture indices (plus offset) of each number with enough pictures."""
    out = []
    for r in np.unique(meta[:, 0]):
        g = [
            np.flatnonzero((meta[:, 0] == r) & (meta[:, 1] == k)) + offset
            for k in np.unique(meta[meta[:, 0] == r, 1])
        ]
        g = [ix for ix in g if len(ix) >= 4]
        if len(g) >= 2:
            out.append(g)
    return out


def named_groups(name: str, fj: Path, lab: Path, meta: np.ndarray, offset: int) -> list:
    """The pictures of each clicked player (server or partner) across all rallies of a match:
    one group per match, with one list of picture indices (plus offset) per player."""
    doc = json.loads(fj.read_text())
    labels = load(lab)
    facts = truth(
        name, doc["poses"], fc.follow(doc["poses"], doc["video"]["fps"]), labels
    )
    who = {(r, k): p for r, k, p in facts}
    per: dict[str, list[int]] = {}
    for c, (r, k, _) in enumerate(meta):
        if (r, k) in who:
            per.setdefault(who[r, k], []).append(c + offset)
    g = [np.array(v) for v in per.values() if len(v) >= 4]
    return [g] if len(g) >= 2 else []


def train(
    crops: np.ndarray, grps: list, args, device: str, named: list = ()
) -> LookNet:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = LookNet(args.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    for it in range(1, args.iters + 1):
        picks = []
        if grps:
            picks = [grps[g] for g in rng.choice(len(grps), args.rallies, replace=False)]
        if named:  # whole matches: the same player across rallies is one person
            k = min(args.matches, len(named))
            picks += [named[g] for g in rng.choice(len(named), k, replace=False)]
        loss = train_step(net, opt, crops, picks, rng, device, far=args.far)
        sched.step()
        if it % 500 == 0 or it == args.iters:
            print(f"  step {it}/{args.iters}  loss {loss:.4f}", flush=True)
    return net


def colour_means(poses, tracks, looks, rallies) -> list[dict]:
    """Per rally: each number's average colours over moments it overlaps nobody."""
    out = []
    frames = np.array([p["frame"] for p in poses])
    for a, b in rallies:
        acc: dict[int, list] = {k: [] for k in range(1, 5)}
        for i in np.flatnonzero((frames >= a) & (frames <= b)):
            boxes = np.array([q["box"] for q in poses[i]["people"]], float).reshape(
                -1, 4
            )
            ov = iou_matrix(boxes, boxes) - np.eye(len(boxes))
            for j, k in tracks[i].items():
                if (i, j) in looks and ov[j].max(initial=0.0) < 0.05:
                    acc[k].append(looks[i, j])
        out.append(
            {k: np.nanmean(np.stack(v), axis=0) if v else None for k, v in acc.items()}
        )
    return out


def relabel(poses, rows, rallies, pairings):
    """Rows of follow_check.numbered with each number renamed by its rally's pairing; the
    time after a rally's end belongs to the next rally."""
    frames = np.array([p["frame"] for p in poses])
    ends = np.array([b for _, b in rallies])
    r_of = np.minimum(np.searchsorted(ends, frames), len(rallies) - 1)
    return [
        [(pairings[r_of[i]].get(k, k), b, f) for k, b, f in row]
        for i, row in enumerate(rows)
    ]


TEAM = {"p1": "A", "p2": "A", "p3": "B", "p4": "B"}
SERVERS = ROOT / "train" / "labels" / "servers"


def truth(name: str, poses, tracks, labels) -> list[tuple[int, int, str]]:
    """(rally, player number, labelled name) from the server clicks: the clicked box is the
    server, and the other followed player on the server's side is their partner."""
    path = SERVERS / f"{name}.json"
    if not path.exists():
        return []
    clicks = json.loads(path.read_text())["servers"]
    by_frame = {p["frame"]: i for i, p in enumerate(poses)}
    partner = {"p1": "p2", "p2": "p1", "p3": "p4", "p4": "p3"}
    out = []
    for r_i, r in enumerate(labels.rallies):
        c = clicks.get(str(r.hits[0].frame))
        if c is None or c["frame"] not in by_frame:
            continue
        i = by_frame[c["frame"]]
        people = poses[i]["people"]
        j = next((j for j, q in enumerate(people) if q["box"] == c["box"]), None)
        k = tracks[i].get(j)
        if k is None:
            continue
        server = r.hits[0].player_id
        out.append((r_i, k, server))
        near = people[j]["foot_m"][1] < 0
        mates = [
            kk for jj, kk in tracks[i].items()
            if kk != k and (people[jj]["foot_m"][1] < 0) == near
        ]  # fmt: skip
        if len(mates) == 1:
            out.append((r_i, mates[0], partner[server]))
    return out


def true_score(pairings: list[dict[int, int]], facts) -> tuple[int, int]:
    """Of the clicked servers and their partners, how many get the match-long name that one
    fixed pairing of names to labelled players gives them (the pairing that fits most)."""
    if not facts:
        return 0, 0
    players = sorted({p for *_, p in facts})
    names = sorted({pairings[r].get(k, k) for r, k, _ in facts})
    counts = np.zeros((len(players), len(names)), int)
    for r, k, p in facts:
        counts[players.index(p), names.index(pairings[r].get(k, k))] += 1
    rows, cols = linear_sum_assignment(-counts)
    return int(counts[rows, cols].sum()), len(facts)


FOLD_A, FOLD_B = [f"BR0{i}" for i in range(1, 5)], [f"BR0{i}" for i in range(5, 9)]


def check_folds(args, device: str) -> None:
    """Every match scored with a starting model that never saw its clicks: BR01-04 with the
    one trained on BR05-08 (weights/look_b.pt), everything else with the one trained on
    BR01-04 (weights/look_a.pt); then with that model after learning the match itself."""
    from clearshot.look_model import learn_match, rally_fingerprints

    nets = {"a": LookNet.load(ROOT / "weights" / "look_a.pt", device),
            "b": LookNet.load(ROOT / "weights" / "look_b.pt", device)}  # fmt: skip
    print("Servers and partners (from your clicks) whose name holds all match")
    print("  clip     position     colours      model     + learning   + serve rules")
    tot = np.zeros(5, int)
    n = 0
    for name, fj, lab in clip_list():
        doc = json.loads(fj.read_text())
        labels = load(lab)
        poses, fpsv = doc["poses"], doc["video"]["fps"]
        rallies = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
        tracks = fc.follow(poses, fpsv)
        facts = truth(name, poses, tracks, labels)
        looks = fc.player_looks(None, poses, fj.with_name("looks.npz"))
        crops, meta = load_crops(name)
        net = nets["b" if name in FOLD_A else "a"]
        sides = rally_sides(poses, tracks, rallies)
        before = rally_fingerprints(net.fingerprints(crops, device), meta, len(rallies))
        learned, after = learn_match(
            net, crops, meta, len(rallies), device, sides, steps=args.steps
        )
        after_looks = rally_fingerprints(
            learned.fingerprints(crops, device), meta, len(rallies)
        )
        # serve side from the labels: the server's team and which side it was on
        a_near = [x["a_near"] for x in team_sides(doc, labels)]
        serve_near = [
            a_near[r] == (TEAM[rr.hits[0].player_id] == "A")
            for r, rr in enumerate(labels.rallies)
        ]
        fronts = serve_fronts(poses, tracks, [f for f, _ in rallies], fpsv)
        team_of = {k: int(v) for k, v in sides[0].items()}
        ruled = apply_rules(after, fronts, serve_near, team_of, after_looks, cosine)
        res = [
            true_score([{}] * len(rallies), facts),
            true_score(
                link_rallies(
                    colour_means(poses, tracks, looks, rallies), look_distance, sides
                ),
                facts,
            ),
            true_score(link_rallies(before, cosine, sides), facts),
            true_score(after, facts),
            true_score(ruled, facts),
        ]
        tot += [a for a, _ in res]
        n += res[0][1]
        print(f"  {name:6} " + "  ".join(f"{a:4}/{b:<4}" for a, b in res), flush=True)
    print(f"  {'all':6} " + "  ".join(f"{a:4}/{n:<4}" for a in tot))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--train", nargs="*", default=[f"BR0{i}" for i in range(1, 9)])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--rallies", type=int, default=8, help="rallies per training step")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument(
        "--clicks", action="store_true",
        help="also learn from the server clicks: one player across all rallies of a match",
    )  # fmt: skip
    ap.add_argument(
        "--hitters", action="store_true",
        help="also learn from the hitter clicks (bench/hitter_crops.py): one player's pictures "
        "at their hits are one person all match",
    )  # fmt: skip
    ap.add_argument(
        "--far", action="store_true",
        help="make half the training pictures look far away (clearshot.look_model.far_look), so "
        "players are known from both ends: the camera sees near backs and far fronts",
    )  # fmt: skip
    ap.add_argument(
        "--no-rallies", dest="use_rallies", action="store_false",
        help="don't learn from 'same number in a rally = same person' (partners' numbers can "
        "swap mid-rally)",
    )  # fmt: skip
    ap.add_argument(
        "--matches", type=int, default=4, help="whole matches per training step"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", action="store_true")
    ap.add_argument(
        "--folds", action="store_true",
        help="score every match with a starting model that never saw its clicks, before and "
        "after learning the match (needs weights/look_a.pt and look_b.pt)",
    )  # fmt: skip
    ap.add_argument(
        "--steps", type=int, default=300, help="training steps per round, per match"
    )
    ap.add_argument("--save", type=Path, default=ROOT / "weights" / "look.pt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.folds:
        check_folds(args, device)
        return
    clips = clip_list()
    if args.load:
        net = LookNet.load(args.save, device)
    else:
        all_crops, grps, named, off = [], [], [], 0
        where = {n: (fj, lab) for n, fj, lab in clips}
        for name in args.train:
            c, m = load_crops(name)
            if args.use_rallies:
                grps += groups(m, off)
            if args.clicks:
                named += named_groups(name, *where[name], m, off)
            all_crops.append(c)
            off += len(c)
            if args.hitters:
                c, m = load_crops(f"hitters_{name}")
                g = [np.flatnonzero(m[:, 0] == p) + off for p in (1, 2, 3, 4)]
                g = [ix for ix in g if len(ix) >= 4]
                if len(g) >= 2:
                    named.append(g)
                all_crops.append(c)
                off += len(c)
        crops = np.concatenate(all_crops)
        print(
            f"training on {', '.join(args.train)}: {len(crops)} pictures, {len(grps)} rallies"
        )
        if args.clicks or args.hitters:
            print(f"  with {len(named)} groups of named players (whole matches)")
        net = train(crops, grps, args, device, named)
        net.save(
            args.save,
            trained_on=args.train,
            clicks=args.clicks,
            hitters=args.hitters,
            far=args.far,
        )
        print(f"saved {args.save}")

    print("\nServers and partners (from your clicks) whose name holds all match")
    print("  clip     position     colours      model")
    tot = np.zeros(3, int)
    n = 0
    for name, fj, lab in clips:
        doc = json.loads(fj.read_text())
        labels = load(lab)
        poses, fpsv = doc["poses"], doc["video"]["fps"]
        rallies = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
        tracks = fc.follow(poses, fpsv)
        facts = truth(name, poses, tracks, labels)
        looks = fc.player_looks(None, poses, fj.with_name("looks.npz"))
        crops, meta = load_crops(name)
        fp = net.fingerprints(crops, device)
        res = [true_score([{}] * len(rallies), facts)]
        for means, dist in (
            (colour_means(poses, tracks, looks, rallies), look_distance),
            (rally_fingerprints(fp, meta, len(rallies)), cosine),
        ):
            res.append(true_score(link_rallies(means, dist), facts))
        tot += [a for a, _ in res]
        n += res[0][1]
        tag = "" if name in args.train else "   (not trained on)"
        print(
            f"  {name:6} " + "  ".join(f"{a:4}/{b:<4}" for a, b in res) + tag,
            flush=True,
        )
    print(f"  {'all':6} " + "  ".join(f"{a:4}/{n:<4}" for a in tot))


if __name__ == "__main__":
    main()
