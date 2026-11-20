"""Train the live/dead detector on the training matches, then test it on the bench clips.

    # train on every match in train/ (phase0 output in train/outputs/<match>/frames.json)
    uv run --project pipeline --extra cuda python bench/live_dead.py
    # compare model sizes without touching the bench: each match held out in turn
    uv run --project pipeline --extra cuda python bench/live_dead.py --cv --ch 16 --iters 1500
    # hold one match out to see how it does on a match it never saw
    uv run --project pipeline --extra cuda python bench/live_dead.py --val BR03

Live = from a rally's serve to its rally end; everything else is dead.
The bench clips are never trained on. On them the script reports:
  - how much of the live time and of the dead time the detector gets right
  - the scorecard's hit numbers when the shot finder's hits are dropped wherever the
    detector says dead (hits from bench/outputs/<--outputs>/<clip>/match.json), for a few
    cutoffs
The model is saved to weights/live_dead.pt (weights never go in git).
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
from clearshot.live_dead.features import NAMES, STEP_HZ, features, live_steps
from clearshot.live_dead.model import LiveDeadNet
from labels import load
from score import ratio, score_hits

from bench import prediction

TRAIN = ROOT / "train"
CUTOFFS = (0.3, 0.5, 0.7)


def load_match(frames_json: Path, labels_json: Path, drop: tuple[str, ...] = ()):
    """Inputs, live (1) / dead (0) per step, step frames, labels. Columns named in `drop`
    are set to 0, so the model can't use them."""
    doc = json.loads(frames_json.read_text())
    x, frames = features(doc)
    for name in drop:
        x[:, NAMES.index(name)] = 0.0
    labels = load(labels_json)
    y = live_steps(frames, [(r.hits[0].frame, r.end_frame) for r in labels.rallies])
    return x, y, frames, labels


def train(data: dict, args, device: str) -> LiveDeadNet:
    iters, seed = args.iters, args.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs = [x for x, *_ in data.values()]
    ys = [y for _, y, *_ in data.values()]
    allx = np.concatenate(xs)
    net = LiveDeadNet(len(NAMES), args.ch, args.dropout).to(device)
    net.mean.copy_(torch.from_numpy(allx.mean(0)))
    net.std.copy_(torch.from_numpy(allx.std(0) + 1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    n = round(args.chunk_s * STEP_HZ)
    weights = np.array([len(x) for x in xs], float)
    weights /= weights.sum()  # longer matches give more chunks
    net.train()
    for it in range(1, iters + 1):
        bx, by = [], []
        for m in rng.choice(len(xs), size=args.batch, p=weights):
            s = rng.integers(0, len(xs[m]) - n)
            bx.append(xs[m][s : s + n])
            by.append(ys[m][s : s + n])
        x = torch.from_numpy(np.stack(bx)).to(device)
        y = torch.from_numpy(np.stack(by)).to(device)
        if rng.random() < 0.5:  # mirror left/right: the court looks the same
            x = mirror(x)
        loss = loss_fn(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not args.quiet and (it % 500 == 0 or it == iters):
            print(f"  step {it}/{iters}  loss {loss.item():.3f}")
    return net


_X_COLS = [i for i, k in enumerate(NAMES) if k.endswith("_x")]
_U_COL = NAMES.index("dot_u")


def mirror(x: torch.Tensor) -> torch.Tensor:
    """Swap left and right: feet x and the dot's place across the court flip sides."""
    x = x.clone()
    x[..., _X_COLS] = -x[..., _X_COLS]
    seen = x[..., NAMES.index("dot_seen")] > 0
    x[..., _U_COL] = torch.where(seen, 1.0 - x[..., _U_COL], x[..., _U_COL])
    return x


def time_scores(p: np.ndarray, y: np.ndarray, cut: float = 0.5) -> dict:
    live = y > 0
    said = p >= cut
    return {
        "live_right": ratio(int((said & live).sum()), int(live.sum())),
        "dead_right": ratio(int((~said & ~live).sum()), int((~live).sum())),
    }


def pct(v) -> str:
    return "  –  " if v is None else f"{v:5.1%}"


def cross_check(matches: dict, args, device: str) -> None:
    """Each match held out once: how a model trained on the others does on it."""
    print(f"width {args.ch}, dropout {args.dropout}, {args.iters} steps")
    print("  held out   live    dead   (trained-on matches: live, dead)")
    held, fit = [], []
    for name, (x, y, *_) in matches.items():
        rest = {k: v for k, v in matches.items() if k != name}
        net = train(rest, args, device)
        s = time_scores(net.predict(x, device), y)
        t = [time_scores(net.predict(a, device), b) for a, b, *_ in rest.values()]
        tl = np.mean([u["live_right"] for u in t])
        td = np.mean([u["dead_right"] for u in t])
        held.append((s["live_right"], s["dead_right"]))
        fit.append((tl, td))
        print(
            f"  {name:8} {pct(s['live_right'])}   {pct(s['dead_right'])}   ({pct(tl)}, {pct(td)})"
        )
    h, f = np.mean(held, axis=0), np.mean(fit, axis=0)
    print(f"  average  {pct(h[0])}   {pct(h[1])}   ({pct(f[0])}, {pct(f[1])})")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--val", nargs="*", default=[], help="training matches to hold out")
    ap.add_argument(
        "--outputs", default="caf665f", help="bench/outputs/<this>/ to test on"
    )
    ap.add_argument(
        "--cv",
        action="store_true",
        help="hold out each training match in turn and report on it; no bench, nothing saved",
    )
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--ch", type=int, default=32, help="model width (channels)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--chunk-s", type=float, default=30.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--before-s",
        type=float,
        default=0.2,
        help="a hit is kept if the detector says live from this long before it ...",
    )
    ap.add_argument(
        "--after-s",
        type=float,
        default=0.2,
        help="... to this long after it (the detector turns live a little after a serve)",
    )
    ap.add_argument(
        "--drop",
        nargs="*",
        default=[],
        choices=NAMES,
        help="inputs to hide from the model, e.g. dot_v (the dot's height in the picture)",
    )
    ap.add_argument(
        "--load",
        action="store_true",
        help="test the saved model (--save path) instead of training a new one",
    )
    ap.add_argument("--save", type=Path, default=ROOT / "weights" / "live_dead.pt")
    args = ap.parse_args()
    args.quiet = args.cv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    matches = {}
    for lab in sorted((TRAIN / "labels").glob("*.json")):
        fj = TRAIN / "outputs" / lab.stem / "frames.json"
        if not fj.exists():
            print(f"  {lab.stem}: no phase0 output yet, skipped")
            continue
        matches[lab.stem] = load_match(fj, lab, tuple(args.drop))
    if args.cv:
        cross_check(matches, args, device)
        return
    train_set = {k: v for k, v in matches.items() if k not in args.val}
    val_set = {k: v for k, v in matches.items() if k in args.val}
    if not train_set:
        raise SystemExit("no training matches with phase0 output")
    if args.load:
        net = LiveDeadNet.load(args.save, device)
        print(f"loaded {args.save}")
    else:
        print(f"training on {', '.join(train_set)}  ({device})")
        net = train(train_set, args, device)
    if not args.val and not args.load:
        net.save(args.save, trained_on=list(train_set), dropped=list(args.drop))
        print(f"saved {args.save}")

    print("\nTime called right (cutoff 0.5)       live    dead")
    for name, (x, y, *_) in {**train_set, **val_set}.items():
        s = time_scores(net.predict(x, device), y)
        tag = "held out" if name in val_set else "trained"
        print(
            f"  {name:8} {tag:9}                 {pct(s['live_right'])}   {pct(s['dead_right'])}"
        )

    # ---- bench clips: never trained on -----------------------------------------------------
    out_dir = BENCH / "outputs" / args.outputs
    clips = []
    for lab in sorted((BENCH / "labels").glob("*.json")):
        fj = out_dir / lab.stem / "frames.json"
        if fj.exists():
            x, y, frames, labels = load_match(fj, lab, tuple(args.drop))
            p_steps = net.predict(x, device)
            n = labels.clip.frame_count
            p = np.interp(
                np.arange(n), frames, p_steps
            )  # chance of live on every frame
            clips.append((lab.stem, fj, labels, p, time_scores(p_steps, y)))
    if not clips:
        return
    print(f"\nBench clips (outputs {args.outputs})")
    for name, *_, s in clips:
        print(
            f"  {name:8}                           {pct(s['live_right'])}   {pct(s['dead_right'])}"
        )

    print(
        "\nHits, dropping those where the detector says dead "
        f"(from {args.before_s} s before to {args.after_s} s after)"
    )
    print("  cutoff   hits found   precision   fake hits between rallies")
    for cut in (None, *CUTOFFS):
        matched = predicted = labelled = between = 0
        for _name, fj, labels, p, _ in clips:
            pred = prediction(fj)
            if cut is not None:
                a = round(args.before_s * labels.clip.fps)
                b = round(args.after_s * labels.clip.fps)
                keep = [
                    h
                    for h in pred.hits
                    if p[max(0, h - a) : min(len(p), h + b + 1)].max() >= cut
                ]
                pred = replace(pred, hits=keep)
            s = score_hits(labels, pred)
            matched += s["matched"]
            predicted += s["predicted"]
            labelled += s["labelled"]
            between += s["between"]
        label = "none" if cut is None else f"{cut:.1f}"
        print(
            f"  {label:6}   {pct(ratio(matched, labelled))}       "
            f"{pct(ratio(matched, predicted))}      {between}"
        )


if __name__ == "__main__":
    main()
