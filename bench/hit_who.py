"""Train the "which of these two players hit it" model, then test it on the bench clips.

    uv run --project pipeline --extra cuda python bench/hit_who.py           # train + test
    uv run --project pipeline --extra cuda python bench/hit_who.py --load    # test only

Training examples: every labelled hit on the training matches (train/labels/BR*.json). The
side of the net comes from hit_sides.py; the two candidates are the two followed players on
that side; the saved player names (bench/player_names.py, steps 1-5) say which candidate is
the labelled hitter. Hits where neither (or both) candidates carry the hitter's name are left
out. Clues: clearshot.hit_detect.who.

Test on the bench clips (never trained on): the hits the hit detector finds (weights/
hit_detect.pt, cutoff 0.5, dead time dropped by the live/dead detector, as hit_detect.py),
matched to labelled hits within 0.1 s. For each, the hitter by this model and by the nearest
wrist rule, named through the saved player names and compared with the labelled hitter; and,
where you clicked the hitter (train/labels/hitters/), compared with the person you clicked.
The model is saved to weights/hit_who.pt (weights never go in git).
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
import hit_detect as hd
from clearshot.follow import follow
from clearshot.hit_detect.model import HitNet
from clearshot.hit_detect.who import CLUES, N_IN, K, WhoNet, candidates, pair_inputs
from clearshot.live_dead.run import live_per_frame
from hit_prefill import picker_doc
from hit_sides import hit_sides
from labels import load
from score import HIT_TOL_S, match_frames

TRAIN = ROOT / "train"
HITTERS = TRAIN / "labels" / "hitters"
_DX = [t * len(CLUES) + CLUES.index("dot_dx") for t in range(K)]


class Names:
    """A clip's saved player names: followed number in a rally -> labelled player."""

    def __init__(self, clip: str, labels) -> None:
        d = json.loads((hd.NAMES_DIR / f"{clip}.json").read_text())
        self.pairings = [{int(k): v for k, v in p.items()} for p in d["rallies"]]
        self.to_label = {int(k): v for k, v in d["to_label"].items()}
        self.ends = np.array([r.end_frame for r in labels.rallies])

    def of(self, number: int, f: int) -> str | None:
        r = min(int(np.searchsorted(self.ends, f)), len(self.ends) - 1)
        return self.to_label.get(self.pairings[r].get(int(number)))


def examples(clip: str):
    """(pairs, which candidate hit) for every usable labelled hit of a training match."""
    labels = load(TRAIN / "labels" / f"{clip}.json")
    doc = picker_doc(clip)
    tracks = follow(doc["poses"], doc["video"]["fps"])
    pf = np.array([p["frame"] for p in doc["poses"]])
    names = Names(clip, labels)
    side = dict(hit_sides(doc, labels))
    xs, ys = [], []
    for r in labels.rallies:
        for h in r.hits:
            near = side.get(h.frame)
            if near is None:
                continue
            cands = candidates(doc["poses"], tracks, h.frame, near)
            if len(cands) != 2:
                continue
            hit = [names.of(k, h.frame) == h.player_id for k in cands]
            if sum(hit) != 1:
                continue
            xs.append(pair_inputs(doc, tracks, cands, h.frame, pf))
            ys.append(hit.index(True))
    return xs, ys


def train(xs: np.ndarray, ys: np.ndarray, args, device: str) -> WhoNet:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = WhoNet(args.width, args.dropout).to(device)
    flat = xs.reshape(-1, N_IN)
    net.mean.copy_(torch.from_numpy(flat.mean(0)))
    net.std.copy_(torch.from_numpy(flat.std(0) + 1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    x_all = torch.from_numpy(xs).to(device)
    y_all = torch.from_numpy(ys).to(device)
    net.train()
    for it in range(1, args.iters + 1):
        idx = torch.from_numpy(rng.integers(0, len(xs), args.batch)).to(device)
        x, y = x_all[idx].clone(), y_all[idx].clone()
        swap = torch.from_numpy(rng.random(len(x)) < 0.5).to(device)
        x[swap] = x[swap].flip(1)  # candidates in random order
        y = torch.where(swap, 1 - y, y)
        flip = torch.from_numpy(rng.random(len(x)) < 0.5).to(device)
        x[flip][
            ..., _DX
        ] *= -1  # left/right mirror: the shuttle's side of the body flips
        loss = torch.nn.functional.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0 or it == args.iters:
            print(f"  step {it}/{args.iters}  loss {loss.item():.4f}", flush=True)
    return net


def test(net: WhoNet, device: str, outputs: str) -> None:
    det = HitNet.load(ROOT / "weights" / "hit_detect.pt", device)
    t = dict.fromkeys(
        ("found", "model", "wrist", "cap", "clicked", "model_c", "wrist_c"), 0
    )
    for lab in sorted((BENCH / "labels").glob("[0-9]*.json")):
        fj = BENCH / "outputs" / outputs / lab.stem / "frames.json"
        doc = json.loads(fj.read_text())
        labels = load(lab)
        c = hd.load_match(doc, labels, lab.stem)
        c["live"] = live_per_frame(doc)
        c["p_hit"], c["p_near"], c["p_who"] = det.predict(c["x"], device)
        found = hd.live(c, hd.detect(c, hd.SIDE_CUTOFF))
        fps = c["fps"]
        lead = round(0.5 * fps)
        windows = [(r.hits[0].frame - lead, r.end_frame) for r in labels.rallies]
        found = [h for h in found if any(a <= h[0] <= b for a, b in windows)]
        truth = c["hits_who"]
        m = match_frames(
            [f for f, _ in truth], [h[0] for h in found], max(1, round(HIT_TOL_S * fps))
        )
        poses, tracks = doc["poses"], c["tracks"]
        pf = np.array([p["frame"] for p in poses])
        names = Names(lab.stem, labels)
        clicks = {}
        if (HITTERS / f"{lab.stem}.json").exists():
            clicks = json.loads((HITTERS / f"{lab.stem}.json").read_text())["hitters"]
        for i, j in m:
            f, near = found[j][0], found[j][1]
            player = truth[i][1]
            t["found"] += 1
            cands = candidates(poses, tracks, f, near)
            if len(cands) != 2:
                continue
            pair = pair_inputs(doc, tracks, cands, f, pf)
            pick = cands[net.pick(pair, device)]
            wrist = cands[int(np.argmax(pair[:, -1]))] if pair[:, -1].any() else None
            t["model"] += names.of(pick, f) == player
            t["wrist"] += wrist is not None and names.of(wrist, f) == player
            t["cap"] += any(names.of(k, f) == player for k in cands)
            ck = clicks.get(str(truth[i][0]))
            if ck:  # the person you clicked, as a followed number
                pi = int(np.argmin(np.abs(pf - ck["frame"])))
                pj = next(
                    (
                        q
                        for q, p in enumerate(poses[pi]["people"])
                        if p["box"] == ck["box"]
                    ),
                    None,
                )
                num = tracks[pi].get(pj)
                if num is not None:
                    t["clicked"] += 1
                    t["model_c"] += pick == num
                    t["wrist_c"] += wrist == num
    n = t["found"]
    pct = lambda a, b: f"{a / b:5.1%} ({a}/{b})" if b else "  -  "
    print(f"\nWho hit, of the {n} bench hits the hit detector found")
    print(f"  which-of-2 model                 {pct(t['model'], n)}")
    print(f"  nearest wrist                    {pct(t['wrist'], n)}")
    print(f"  best possible with these names   {pct(t['cap'], n)}")
    if t["clicked"]:
        c_ = t["clicked"]
        print(f"\nAgainst the person you clicked ({c_} hits so far; no names involved)")
        print(f"  which-of-2 model                 {pct(t['model_c'], c_)}")
        print(f"  nearest wrist                    {pct(t['wrist_c'], c_)}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--outputs", default="f2575d7")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--save", type=Path, default=ROOT / "weights" / "hit_who.pt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.load:
        net = WhoNet.load(args.save, device)
    else:
        xs, ys = [], []
        for lab in sorted((TRAIN / "labels").glob("BR*.json")):
            x, y = examples(lab.stem)
            xs += x
            ys += y
            print(f"  {lab.stem}: {len(x)} usable hits", flush=True)
        xs_a, ys_a = np.stack(xs), np.array(ys, np.int64)
        print(f"training on {len(xs_a)} hits ({device})")
        net = train(xs_a, ys_a, args, device)
        net.save(args.save)
        print(f"saved {args.save}")
    test(net, device, args.outputs)


if __name__ == "__main__":
    main()
