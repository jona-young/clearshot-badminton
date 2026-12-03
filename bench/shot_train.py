"""Train the shot type model on bench/shot_table.py's tables; score it, or save it for the pipeline.

Check (default): each test match once unseen: the model is trained on all the other matches given
and scored on that one (hits labelled unsure are left out). Prints right / hits per match, all
together, and the biggest mix-ups.
--save: train once on every match given and write weights/shot_type.pt (match_build reads it).

    uv run --project pipeline --extra cuda python bench/shot_train.py \\
        --test BR01 BR03 BR05 BR06 BR07 BR08 BR09 BR10 BR11 BR12 --also BR02
    uv run --project pipeline --extra cuda python bench/shot_train.py --save \\
        --test BR01 BR03 BR05 BR06 BR07 BR08 BR09 BR10 BR11 BR12 --also BR02

--also: matches only ever trained on (BR02: its camera stands near the middle of the baseline).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from clearshot.shot_type import MODEL, TYPES, ShotTypeModel
from clearshot.weights import weights_dir

TABLES = Path(__file__).resolve().parent / "outputs" / "shot_table"


def table(match: str, tables: Path = TABLES) -> tuple[np.ndarray, np.ndarray]:
    t = np.load(tables / f"{match}.npz")
    keep = np.isin(t["type"], TYPES)
    return t["x"][keep], np.array([TYPES.index(s) for s in t["type"][keep]])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--test", nargs="+", required=True, help="matches scored unseen")
    ap.add_argument("--also", nargs="*", default=[], help="matches only trained on")
    ap.add_argument(
        "--save", action="store_true", help=f"train on all, save weights/{MODEL}"
    )
    ap.add_argument("--tables", type=Path, default=TABLES, help="where the tables are")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {m: table(m, args.tables) for m in args.test + args.also}
    if args.save:
        xa = np.concatenate([x for x, _ in data.values()])
        ya = np.concatenate([y for _, y in data.values()])
        ShotTypeModel.train(xa, ya, device).save(weights_dir() / MODEL)
        print(
            f"saved {weights_dir() / MODEL}: trained on {len(ya)} hits of {len(data)} matches"
        )
        return
    right = total = 0
    mix: Counter = Counter()
    for te in args.test:
        tr = [m for m in data if m != te]
        xa = np.concatenate([data[m][0] for m in tr])
        ya = np.concatenate([data[m][1] for m in tr])
        xb, yb = data[te]
        p = ShotTypeModel.train(xa, ya, device).chances(xb, device).argmax(1)
        r = int((p == yb).sum())
        right, total = right + r, total + len(yb)
        mix += Counter(
            tuple(sorted((TYPES[a], TYPES[b])))
            for a, b in zip(yb, p, strict=True)
            if a != b
        )
        print(
            f"test {te}: {r}/{len(yb)} = {r / len(yb):.1%}  (trained on {len(ya)} hits)",
            flush=True,
        )
    print(f"\nall {len(args.test)} unseen: {right}/{total} = {right / total:.1%}")
    for (a, b), v in mix.most_common(10):
        print(f"  {v:3d}  {a} / {b}")


if __name__ == "__main__":
    main()
