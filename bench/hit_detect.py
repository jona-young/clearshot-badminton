"""Train the hit detector on the training matches with every hit labelled, then test it on
the bench clips against the shot finder's hits.

    uv run --project pipeline --extra cuda python bench/hit_detect.py
    # each training match held out in turn; no bench, nothing saved
    uv run --project pipeline --extra cuda python bench/hit_detect.py --cv
    # test the saved model again with other outputs or cutoffs
    uv run --project pipeline --extra cuda python bench/hit_detect.py --load

Training uses the matches in train/labels/ whose labels have every hit ("hits" part), with
their dots redone by the shuttle picker (hit_prefill.picker_doc). Only time from 1 s before
the serve to 1 s after the rally end is trained on: outside rallies nobody labelled hits.

On the bench clips (never trained on), the detector's hits are scored like the scorecard
(within 0.1 s of a labelled hit) for a few cutoffs, next to the shot finder's hits from
bench/outputs/<--outputs>/<clip>/match.json.
The model is saved to weights/hit_detect.pt (weights never go in git).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from clearshot.hit_detect.features import NAMES, STEP_HZ, features, hit_targets, peaks
from clearshot.hit_detect.model import HitNet
from clearshot.live_dead.run import live_per_frame
from clearshot.shot_finder import LIVE_AFTER_S, LIVE_BEFORE_S, LIVE_CUTOFF
from hit_prefill import picker_doc
from labels import Part, load
from score import Prediction, ratio, score_hits

from bench import prediction

TRAIN = ROOT / "train"
CUTOFFS = (0.3, 0.4, 0.5, 0.6)
MIN_GAP_S = 0.25  # labelled hits are never closer than 0.28 s


def load_match(doc: dict, labels_json: Path):
    """Inputs, target bump, mask, step frames, labels."""
    x, frames = features(doc)
    labels = load(labels_json)
    fps = doc["video"]["fps"]
    rallies = [([h.frame for h in r.hits], r.end_frame) for r in labels.rallies]
    y, mask = hit_targets(frames, fps, rallies)
    return x, y, mask, frames, labels


_X_COLS = [
    i for i, k in enumerate(NAMES) if k.endswith(("foot_x", "sh_x", "dot_x", "vx"))
]
_DU = NAMES.index("dot_du")
_U = NAMES.index("dot_u")
_SEEN = NAMES.index("dot_seen")
_SWAP = [  # left wrist <-> right wrist, near0 <-> near1, far0 <-> far1
    NAMES.index(n.replace("lw_", "RW_").replace("rw_", "lw_").replace("RW_", "rw_")
                .replace("0_", "X_").replace("1_", "0_").replace("X_", "1_"))
    for n in NAMES
]  # fmt: skip


def mirror(x: torch.Tensor) -> torch.Tensor:
    """Swap left and right: x positions flip sign, the dot's place across the court flips,
    left and right wrists swap, and the two players on each side swap slots (slots go by x)."""
    x = x.clone()
    x[..., _X_COLS] = -x[..., _X_COLS]
    x[..., _DU] = -x[..., _DU]
    seen = x[..., _SEEN] > 0
    x[..., _U] = torch.where(seen, 1.0 - x[..., _U], x[..., _U])
    return x[..., _SWAP]


def train(data: dict, args, device: str) -> HitNet:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    xs = [d[0] for d in data.values()]
    ys = [d[1] for d in data.values()]
    ms = [d[2] for d in data.values()]
    allx = np.concatenate([x[m > 0] for x, m in zip(xs, ms, strict=True)])
    net = HitNet(len(NAMES), args.ch, args.dropout).to(device)
    net.mean.copy_(torch.from_numpy(allx.mean(0)))
    net.std.copy_(torch.from_numpy(allx.std(0) + 1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    n = round(args.chunk_s * STEP_HZ)
    # chunks start where they overlap labelled time
    starts = [
        np.flatnonzero(np.convolve(m, np.ones(n), "full")[n - 1 :] > 0) for m in ms
    ]
    starts = [s[s <= len(m) - n] for s, m in zip(starts, ms, strict=True)]
    weights = np.array([len(s) for s in starts], float)
    weights /= weights.sum()
    net.train()
    for it in range(1, args.iters + 1):
        bx, by, bm = [], [], []
        for m in rng.choice(len(xs), size=args.batch, p=weights):
            s = rng.choice(starts[m])
            bx.append(xs[m][s : s + n])
            by.append(ys[m][s : s + n])
            bm.append(ms[m][s : s + n])
        x = torch.from_numpy(np.stack(bx)).to(device)
        y = torch.from_numpy(np.stack(by)).to(device)
        mk = torch.from_numpy(np.stack(bm)).to(device)
        if rng.random() < 0.5:
            x = mirror(x)
        logit = net(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logit,
            y,
            reduction="none",
            pos_weight=torch.tensor(args.pos_weight, device=device),
        )
        loss = (loss * mk).sum() / mk.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not args.quiet and (it % 500 == 0 or it == args.iters):
            print(f"  step {it}/{args.iters}  loss {loss.item():.4f}", flush=True)
    return net


def detect(net: HitNet, x, frames, cut: float, device: str) -> list[int]:
    p = net.predict(x, device)
    return peaks(p, frames, cut, max(1, round(MIN_GAP_S * STEP_HZ)))


def pct(v) -> str:
    return "  –  " if v is None else f"{v:5.1%}"


def hit_score(clips, hits_of) -> tuple[int, int, int, int]:
    """matched, predicted (inside rallies), labelled, between rallies; summed over clips."""
    tot = np.zeros(4, int)
    for c in clips:
        s = score_hits(c["labels"], replace(c["pred"], hits=hits_of(c)))
        tot += (s["matched"], s["predicted"], s["labelled"], s["between"])
    return tuple(int(v) for v in tot)


def line(name: str, t) -> str:
    m, p, lab, between = t
    return (
        f"  {name:22} {pct(ratio(m, lab))} ({m}/{lab})   {pct(ratio(m, p))}   "
        f"fake {p - m:3}   missed {lab - m:3}   between {between}"
    )


def cross_check(matches: dict, args, device: str) -> None:
    """Each training match held out once: how a model trained on the others does on it."""
    print(f"width {args.ch}, dropout {args.dropout}, {args.iters} steps")
    held = {}
    for name, (x, _, _, frames, labels) in matches.items():
        net = train({k: v for k, v in matches.items() if k != name}, args, device)
        held[name] = (net.predict(x, device), frames, labels)
    for cut in CUTOFFS:
        tot = np.zeros(4, int)
        print(f"\ncutoff {cut}")
        for name, (p, frames, labels) in held.items():
            hits = peaks(p, frames, cut, max(1, round(MIN_GAP_S * STEP_HZ)))
            s = score_hits(labels, Prediction(shuttle={}, hits=hits))
            t = (s["matched"], s["predicted"], s["labelled"], s["between"])
            tot += t
            print(line(f"{name} held out", t))
        print(line("all", tuple(tot)))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--outputs", default="f2575d7", help="bench/outputs/<this>/ to test on"
    )
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--chunk-s", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--load", action="store_true", help="test the saved model, don't train"
    )
    ap.add_argument("--save", type=Path, default=ROOT / "weights" / "hit_detect.pt")
    args = ap.parse_args()
    args.quiet = args.cv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    matches = {}
    for lab in sorted((TRAIN / "labels").glob("BR*.json")):
        if Part.hits not in load(lab).parts:
            continue
        matches[lab.stem] = load_match(picker_doc(lab.stem), lab)
        n = sum(len(r.hits) for r in matches[lab.stem][4].rallies)
        print(f"  {lab.stem}: {n} labelled hits (serves included)")
    if args.cv:
        cross_check(matches, args, device)
        return
    if args.load:
        net = HitNet.load(args.save, device)
        print(f"loaded {args.save}")
    else:
        print(f"training on {', '.join(matches)}  ({device})")
        net = train(matches, args, device)
        net.save(args.save, trained_on=list(matches))
        print(f"saved {args.save}")

    # ---- bench clips: never trained on -----------------------------------------------------
    out_dir = BENCH / "outputs" / args.outputs
    clips = []
    for lab in sorted((BENCH / "labels").glob("[0-9]*.json")):
        fj = out_dir / lab.stem / "frames.json"
        if not fj.exists():
            continue
        doc = json.loads(fj.read_text())
        x, frames = features(doc)
        clips.append(
            {
                "name": lab.stem,
                "labels": load(lab),
                "pred": prediction(fj),
                "x": x,
                "frames": frames,
                "live": live_per_frame(doc),
            }
        )
    print(f"\nBench hits (outputs {args.outputs}), within 0.1 s of a labelled hit")
    print("  who                    recall            precision")
    print(line("shot finder", hit_score(clips, lambda c: c["pred"].hits)))
    for cut in CUTOFFS:
        for c in clips:
            c[cut] = detect(net, c["x"], c["frames"], cut, device)
        print(line(f"detector, cutoff {cut}", hit_score(clips, lambda c, k=cut: c[k])))
    print("\nSame, keeping only hits the live/dead detector says are in live play")
    print(
        "(the shot finder's own rule: live chance >= 0.3 from 0.2 s before to 0.6 s after)"
    )
    for cut in CUTOFFS:
        print(
            line(
                f"detector, cutoff {cut}",
                hit_score(clips, lambda c, k=cut: live(c, c[k])),
            )
        )


def live(clip: dict, hits: list[int]) -> list[int]:
    """The hits the live/dead detector lets through, by the shot finder's rule."""
    p, fps = clip["live"], clip["labels"].clip.fps
    a, b = round(LIVE_BEFORE_S * fps), round(LIVE_AFTER_S * fps)
    return [
        h for h in hits if p[max(0, h - a) : h + b + 1].max(initial=0.0) >= LIVE_CUTOFF
    ]


if __name__ == "__main__":
    main()
