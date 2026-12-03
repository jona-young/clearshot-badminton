"""Two-match check of the shot type labels: train a small model on one match, test on the other.

Not the shot type model. It answers one question: are the labelled types different enough in
what the video shows (the dot's path, the hitter's body) that a model can tell them apart?
Pairs it mixes up a lot point to a labelling rule that isn't clear, or to a difference the
video doesn't show.

Per labelled hit (serves and unsure left out), from phase0 frames.json, using the hit
detector's per-step numbers (30 steps a second):
  dot      the dot's columns from 0.1 s before the hit to 1 s after, zeroed after the next hit
  hitter   on the labelled hitter's side (each team's side per rally by a majority of nearest-wrist
           guesses), the place whose wrist is nearest the dot in the picture:
           its columns from 0.2 s before the hit to 0.1 s after, and which place it is
  receiver the feet of the next hitter (same way) at the next hit (where the shuttle went)
  time     seconds to the next hit (or rally end), and whether it is the rally's last hit
  flights  with --flights: the hit's 3D flight in metres (speed, angle, heights; shot_flights.py)
  swing    with --swing: the hitter's racket arm at the hit (heights, speed; shot_swing.py)
Model: 2-layer network, 5 seeds averaged. First within each match (5 folds of whole rallies, so
the camera is the same), then across matches (train on all the other matches, test on one). The
dot and body numbers are positions in the picture, so across different camera views the model
carries over badly; give matches filmed from the same place (BR01, BR06, BR12: same gym, corner
camera) to see whether more matches help.

    uv run --project pipeline --extra cuda python bench/shot_check.py BR01 BR06 BR12
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from clearshot.hit_detect.features import NAMES, features

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
OUTPUTS = (TRAIN / "clips").resolve().parent / "outputs"  # outputs live in the main checkout

TYPES = ["clear", "lift", "drop", "block", "net_shot", "smash", "net_kill", "drive", "push"]
DOT_BEFORE, DOT_AFTER = 3, 30  # steps
HIT_BEFORE, HIT_AFTER = 6, 3
N_DOT = 6
SLOT_W = (len(NAMES) - N_DOT) // 4
SEEDS = 5
HALF_M = 6.7  # feet are stored as a share of half the court's length
FOLDS = 5


def _slot_cols(slot: int) -> slice:
    return slice(N_DOT + slot * SLOT_W, N_DOT + (slot + 1) * SLOT_W)


def _nearest_slot(row: np.ndarray, side: int | None = None) -> int | None:
    """The present place whose wrist is nearest the dot at this step (only places 2*side and
    2*side+1 if side is given: 0 near, 1 far), or None."""
    if row[0] == 0:
        return None
    best, best_d = None, np.inf
    for s in range(4) if side is None else (2 * side, 2 * side + 1):
        c = row[_slot_cols(s)]
        if c[0] == 0:
            continue
        # per wrist: sh_x, sh_y, dot_x, dot_y, vx, vy after present, foot x, foot y, height
        for w in (4, 10):
            dx, dy = c[w + 2], c[w + 3]
            d = np.hypot(dx, dy) * c[3]  # body heights -> share of the picture (near players are big)
            if (dx or dy) and d < best_d:
                best, best_d = s, d
    return best


def _window(x: np.ndarray, k: int, before: int, after: int) -> np.ndarray:
    idx = np.clip(np.arange(k - before, k + after + 1), 0, len(x) - 1)
    return x[idx]


def hits_of(
    match: str, flights: bool = False, swing: bool = False, places: bool = False,
    toes: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hits x numbers, type index per hit, rally number per hit) for the labelled, typed hits.
    flights: also the hit's 3D flight numbers in metres (bench/shot_flights.py).
    swing: also the hitter's racket arm numbers (bench/shot_swing.py).
    places: also how far the hitter and the next hitter stand from the net, in metres (each with
    a found flag), from their feet on the court.
    toes: also front and back toe distance from the net of the hitter and the next hitter
    (26-point tracker, bench/outputs/shot_toes, experiments/shot_types/toes_all.py). Added last."""
    fl = sw = tz = None
    if toes:
        tz = json.loads((BENCH / "outputs" / "shot_toes" / f"{match}.json").read_text())
    if flights:
        fl = json.loads((BENCH / "outputs" / "shot_flights" / f"{match}.json").read_text())
    if swing:
        sw = json.loads((BENCH / "outputs" / "shot_swing" / f"{match}.json").read_text())
    labels = json.loads((TRAIN / "labels" / f"{match}.json").read_text())
    shots = json.loads((TRAIN / "labels" / "shots" / f"{match}.json").read_text())
    types = {int(f): t for f, t in shots["types"]}
    doc = json.loads((OUTPUTS / match / "frames.json").read_text())
    x, frames = features(doc)
    fps = doc["video"]["fps"]
    step = lambda f: int(np.clip(np.searchsorted(frames, f), 0, len(frames) - 1))  # noqa: E731

    team = {q["id"]: q["team"] for q in labels["players"]}

    def pick(k: int, side: int | None) -> int | None:
        for dk in (0, -1, 1, -2, 2):
            s = _nearest_slot(x[min(max(k + dk, 0), len(x) - 1)], side)
            if s is not None:
                return s
        return None

    rows, ys, fs = [], [], []
    for ri, r in enumerate(labels["rallies"]):
        hf = [h["frame"] for h in r["hits"]]
        # which side each team is on this rally: majority of the nearest-wrist guesses
        votes = Counter()
        for h in r["hits"]:
            s = pick(step(h["frame"]), None)
            if s is not None:
                votes[(team[h["player_id"]], s // 2)] += 1
        a_near = votes[("A", 0)] + votes[("B", 1)] >= votes[("A", 1)] + votes[("B", 0)]
        side_of = lambda pid: int((team[pid] == "A") != a_near)  # noqa: E731
        for j, f in enumerate(hf):
            t = types.get(f)
            if t not in TYPES:
                continue
            last = j == len(hf) - 1
            nxt = r["end_frame"] if last else hf[j + 1]
            k, kn = step(f), step(nxt)

            dot = _window(x[:, :N_DOT], k, DOT_BEFORE, DOT_AFTER).copy()
            dot[np.arange(-DOT_BEFORE, DOT_AFTER + 1) > kn - k] = 0

            s = pick(k, side_of(r["hits"][j]["player_id"]))
            hitter = np.zeros((HIT_BEFORE + HIT_AFTER + 1, SLOT_W), np.float32)
            place = np.zeros(5, np.float32)
            if s is None:
                place[4] = 1
            else:
                place[s] = 1
                hitter = _window(x[:, _slot_cols(s)], k, HIT_BEFORE, HIT_AFTER)

            recv = np.zeros(3, np.float32)
            sn = None if last else pick(kn, side_of(r["hits"][j + 1]["player_id"]))
            if sn is not None:
                recv = np.array([1.0, *x[kn, _slot_cols(sn)][1:3]], np.float32)

            time = np.array([(nxt - f) / fps, float(last)], np.float32)
            row = [dot.ravel(), hitter.ravel(), place, recv, time]
            if fl is not None:
                row.append(np.array(fl["hits"][str(f)], np.float32))
            if sw is not None:
                row.append(np.array(sw["hits"][str(f)], np.float32))
            if places:
                here = [0.0, 0.0] if s is None else [1.0, abs(float(x[k, _slot_cols(s)][2])) * HALF_M]
                there = [0.0, 0.0] if sn is None else [1.0, abs(float(x[kn, _slot_cols(sn)][2])) * HALF_M]
                row.append(np.array(here + there, np.float32))
            if toes:
                row.append(np.array(tz["hits"].get(str(f), [0.0] * 6), np.float32))
            rows.append(np.concatenate(row))
            ys.append(TYPES.index(t))
            fs.append(ri)
    return np.stack(rows).astype(np.float32), np.array(ys), np.array(fs)


def train_predict(xa, ya, xb, seed: int, device: str) -> np.ndarray:
    """Train on (xa, ya), return class probabilities for xb."""
    torch.manual_seed(seed)
    mu, sd = xa.mean(0), xa.std(0) + 1e-6
    ta = torch.tensor((xa - mu) / sd, device=device)
    tb = torch.tensor((xb - mu) / sd, device=device)
    tya = torch.tensor(ya, device=device)
    counts = np.bincount(ya, minlength=len(TYPES)).astype(np.float32)
    w = torch.tensor(np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(TYPES), 0),
                     device=device).clamp(max=10)  # fmt: skip
    net = nn.Sequential(
        nn.Linear(xa.shape[1], 128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, len(TYPES)),
    ).to(device)  # fmt: skip
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    for _ in range(300):
        net.train()
        perm = torch.randperm(len(ta), device=device)
        for i in range(0, len(ta), 64):
            b = perm[i : i + 64]
            opt.zero_grad()
            loss_fn(net(ta[b]), tya[b]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(tb), 1).cpu().numpy()


def report(name: str, y: np.ndarray, p: np.ndarray) -> Counter:
    print(f"\n{name}: {int((p == y).sum())}/{len(y)} right ({(p == y).mean():.0%})")
    print(f"  {'type':10} {'hits':>5} {'right':>6}   most often called instead")
    for c, t in enumerate(TYPES):
        m = y == c
        if not m.any():
            continue
        wrong = Counter(TYPES[q] for q in p[m] if q != c).most_common(2)
        w = ", ".join(f"{u} {n}" for u, n in wrong)
        print(f"  {t:10} {m.sum():5d} {(p[m] == c).mean():6.0%}   {w}")
    return Counter(tuple(sorted((TYPES[a], TYPES[b]))) for a, b in zip(y, p) if a != b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("matches", nargs="+", help="two or more labelled matches")
    ap.add_argument(
        "--flights", action="store_true", help="add 3D flight numbers (bench/shot_flights.py)"
    )
    ap.add_argument(
        "--swing", action="store_true", help="add racket arm numbers (bench/shot_swing.py)"
    )
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    data = {m: hits_of(m, args.flights, args.swing) for m in args.matches}
    for m, (x, y, _) in data.items():
        print(f"{m}: {len(y)} typed hits (serves and unsure left out), {x.shape[1]} numbers each")

    pairs: Counter = Counter()
    for m, (x, y, rally) in data.items():  # same camera: 5 folds of whole rallies
        fold = rally % FOLDS
        prob = np.zeros((len(y), len(TYPES)), np.float32)
        for k in range(FOLDS):
            te = fold == k
            prob[te] = np.mean(
                [train_predict(x[~te], y[~te], x[te], s, device) for s in range(SEEDS)], 0
            )
        pairs += report(f"within {m} (train on 4/5 of its rallies, test on the rest)", y, prob.argmax(1))
        base = Counter(y).most_common(1)[0][0]
        print(f"  (always guessing the most common type, {TYPES[base]}: {(y == base).mean():.0%})")

    print("\nPairs mixed up most within a match, all matches together (either way round):")
    for (a, b), n in pairs.most_common(8):
        print(f"  {a} / {b}: {n}")

    print("\n--- across matches (train on all the others, test on one) ---")
    pairs = Counter()
    for te in args.matches:
        tr = [m for m in args.matches if m != te]
        xa = np.concatenate([data[m][0] for m in tr])
        ya = np.concatenate([data[m][1] for m in tr])
        xb, yb, _ = data[te]
        prob = np.mean([train_predict(xa, ya, xb, s, device) for s in range(SEEDS)], 0)
        pairs += report(f"train {'+'.join(tr)} -> test {te}", yb, prob.argmax(1))
        base = Counter(ya).most_common(1)[0][0]
        print(f"  (always guessing the most common type, {TYPES[base]}: {(yb == base).mean():.0%})")

    print("\nPairs mixed up most across matches, all tests together (either way round):")
    for (a, b), n in pairs.most_common(8):
        print(f"  {a} / {b}: {n}")


if __name__ == "__main__":
    main()
