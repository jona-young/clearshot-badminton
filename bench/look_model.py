"""Train the look model on our own videos (no labels), then check whether it keeps the
players' names between rallies.

    uv run --project pipeline python bench/look_crops.py                 # pictures first
    uv run --project pipeline --extra cuda python bench/look_model.py    # train + check
    uv run --project pipeline --extra cuda python bench/look_model.py --load   # check only

Training uses the pictures of the training matches (--train, default BR01-08). Inside each
rally, pictures of one player number are one person and pictures of two numbers are two
people; nothing is assumed across rallies or matches (the same people may play again).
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

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
import follow_check as fc
from clearshot.follow import link_rallies
from clearshot.look_model import LookNet, to_tensor
from clearshot.looks import look_distance
from clearshot.phase0.pose import iou_matrix
from labels import load
from look_crops import OUT, clip_list

MARGIN = 0.3
PER_NUMBER = 8  # pictures of each number per rally in a training step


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


def augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Mirror half the pictures, change brightness a little, shift by a few pixels."""
    n = len(x)
    flip = torch.from_numpy(rng.random(n) < 0.5).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = x * torch.from_numpy(rng.uniform(0.8, 1.2, (n, 1, 1, 1))).float().to(x.device)
    pad = 4
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="replicate")
    dy, dx = rng.integers(0, 2 * pad + 1, 2)
    return xp[:, :, dy : dy + x.shape[2], dx : dx + x.shape[3]].clamp(0, 1)


def train(crops: np.ndarray, grps: list, args, device: str) -> LookNet:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = LookNet(args.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    net.train()
    for it in range(1, args.iters + 1):
        idx, grp, num = [], [], []
        for gi, g in enumerate(rng.choice(len(grps), args.rallies, replace=False)):
            for k, ix in enumerate(grps[g]):
                idx += list(rng.choice(ix, PER_NUMBER, replace=len(ix) < PER_NUMBER))
                grp += [gi] * PER_NUMBER
                num += [k] * PER_NUMBER
        x = augment(to_tensor(crops[np.array(idx)], device), rng)
        f = net(x)
        grp_t = torch.tensor(grp, device=device)
        num_t = torch.tensor(num, device=device)
        d = torch.cdist(f, f)
        same_rally = grp_t[:, None] == grp_t[None]
        same = same_rally & (num_t[:, None] == num_t[None])
        other = same_rally & ~same
        pos = torch.where(same, d, torch.zeros_like(d)).max(1).values
        neg = torch.where(other, d, torch.full_like(d, 9.0)).min(1).values
        loss = torch.relu(MARGIN + pos - neg).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0 or it == args.iters:
            print(f"  step {it}/{args.iters}  loss {loss.item():.4f}", flush=True)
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


def model_means(fps: np.ndarray, meta: np.ndarray, n_rallies: int) -> list[dict]:
    out = []
    for r in range(n_rallies):
        d = {}
        for k in range(1, 5):
            m = (meta[:, 0] == r) & (meta[:, 1] == k)
            v = fps[m].mean(0) if m.any() else None
            d[k] = None if v is None else v / max(np.linalg.norm(v), 1e-6)
        out.append(d)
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


def cosine(a, b) -> float:
    return float(1.0 - np.dot(a, b))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--train", nargs="*", default=[f"BR0{i}" for i in range(1, 9)])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--rallies", type=int, default=8, help="rallies per training step")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--save", type=Path, default=ROOT / "weights" / "look.pt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clips = clip_list()
    if args.load:
        net = LookNet.load(args.save, device)
    else:
        all_crops, grps, off = [], [], 0
        for name in args.train:
            c, m = load_crops(name)
            grps += groups(m, off)
            all_crops.append(c)
            off += len(c)
        crops = np.concatenate(all_crops)
        print(
            f"training on {', '.join(args.train)}: {len(crops)} pictures, {len(grps)} rallies"
        )
        net = train(crops, grps, args, device)
        net.save(args.save, trained_on=args.train)
        print(f"saved {args.save}")

    print("\nServes where the server keeps one name all match")
    print("  clip     position   colours    model")
    tot = np.zeros(3, int)
    n = 0
    for name, fj, lab in clips:
        doc = json.loads(fj.read_text())
        labels = load(lab)
        poses, fpsv = doc["poses"], doc["video"]["fps"]
        rallies = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
        tracks = fc.follow(poses, fpsv)
        rows = fc.numbered(poses, fpsv, new=True)
        looks = fc.player_looks(None, poses, fj.with_name("looks.npz"))
        crops, meta = load_crops(name)
        fp = net.fingerprints(crops, device)
        res = [fc.serve_check(doc, rows, labels)]
        for means, dist in (
            (colour_means(poses, tracks, looks, rallies), look_distance),
            (model_means(fp, meta, len(rallies)), cosine),
        ):
            res.append(
                fc.serve_check(
                    doc,
                    relabel(poses, rows, rallies, link_rallies(means, dist)),
                    labels,
                )
            )
        tot += [a for a, _ in res]
        n += res[0][1]
        tag = "" if name in args.train else "   (not trained on)"
        print(
            f"  {name:6} " + "  ".join(f"{a:3}/{b:<3}" for a, b in res) + tag,
            flush=True,
        )
    print(f"  {'all':6} " + "  ".join(f"{a:3}/{n:<3}" for a in tot))


if __name__ == "__main__":
    main()
