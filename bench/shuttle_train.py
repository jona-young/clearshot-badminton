"""Fine-tune the shuttle finder (TrackNet) on the labelled stretches of the training matches.

    # hold one match out: train on the rest, then compare stock vs fine-tuned on it
    uv run --project pipeline --extra cuda python bench/shuttle_train.py --val BR05
    # final model: train on every labelled match, save weights/tracknetv3/TrackNet_ours.pt
    uv run --project pipeline --extra cuda python bench/shuttle_train.py --save

Matches are those with a train/labels/wip/shuttle/<match>.json. The bench clips are never
trained on. On the held-out match it reports, over the labelled frames:
  - shuttle visible: how often the model's pick is on it (within 1% of the image width),
    and how often it is among the up-to-4 spots the shuttle chain chooses from
  - shuttle not visible: how often the model reports nothing
Decoded frames are cached in train/outputs/shuttle_cache/ (not in git).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from clearshot.phase0.shuttle import ShuttleTracker
from clearshot.phase0.shuttle_train import evaluate, load_match, train
from clearshot.weights import weights_dir

TRAIN = Path(__file__).resolve().parent.parent / "train"


def show(name: str, c: dict) -> None:
    pc = lambda a, b: f"{a}/{b} ({a / b:.1%})" if b else "-"  # noqa: E731
    print(
        f"{name:12} visible: pick right {pc(c['pick_right'], c['seen'])}, "
        f"among spots {pc(c['in_cands'], c['seen'])}   "
        f"not visible: nothing reported {pc(c['hidden_ok'], c['hidden'])}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--val", nargs="*", default=[], help="matches held out for testing")
    ap.add_argument("--only", nargs="*", help="use only these matches")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save", action="store_true", help="save weights/tracknetv3/TrackNet_ours.pt")
    args = ap.parse_args()

    matches = sorted(p.stem for p in (TRAIN / "labels" / "wip" / "shuttle").glob("*.json"))
    if args.only:
        matches = [m for m in matches if m in args.only]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = TRAIN / "outputs" / "shuttle_cache"
    meds, tr, va = {}, [], []
    for m in matches:
        print(f"loading {m}", flush=True)
        meds[m], st = load_match(TRAIN, m, cache, dev)
        (va if m in args.val else tr).extend(st)
    print(f"train: {sorted({s.match for s in tr})}  held out: {sorted({s.match for s in va})}")

    tracker = ShuttleTracker(device=dev)
    tol = 0.01 * 1920
    if va:
        show("stock", evaluate(tracker, va, meds, tol))
    train(tracker.tracknet, tr, meds, args.epochs, args.lr, args.batch, dev)
    if va:
        show("fine-tuned", evaluate(tracker, va, meds, tol))
        show("(train set)", evaluate(tracker, tr, meds, tol))
    if args.save:
        out = weights_dir() / "tracknetv3" / "TrackNet_ours.pt"
        ckpt = torch.load(
            weights_dir() / "tracknetv3" / "TrackNet_best.pt", map_location="cpu", weights_only=True
        )
        ckpt["model"] = {k: v.cpu() for k, v in tracker.tracknet.state_dict().items()}
        ckpt["param_dict"]["fine_tuned_on"] = matches
        torch.save(ckpt, out)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
