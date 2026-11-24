"""Train the hit detector on the training matches with every hit labelled, then test it on
the bench clips against the shot finder.

    uv run --project pipeline --extra cuda python bench/hit_detect.py
    # each training match held out in turn; no bench, nothing saved
    uv run --project pipeline --extra cuda python bench/hit_detect.py --cv
    # test the saved model again
    uv run --project pipeline --extra cuda python bench/hit_detect.py --load

Training uses the matches in train/labels/ whose labels have every hit ("hits" part), with
their dots redone by the shuttle picker (hit_prefill.picker_doc). Only time from 1 s before
the serve to 1 s after the rally end is trained on: outside rallies nobody labelled hits.
The detector learns two things per step: is a hit right here, and is the hitter on the near
side of the net. The side of each labelled hit comes from hit_sides.py.

On the bench clips (never trained on) it reports, next to the shot finder (hits from
bench/outputs/<--outputs>/<clip>/match.json):
  - hits found within 0.1 s of a labelled hit, for a few cutoffs, then with hits in dead time
    dropped by the live/dead detector (the shot finder's own rule)
  - of the hits found, how many name the right side of the net
The model is saved to weights/hit_detect.pt (weights never go in git).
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
from clearshot.hit_detect.features import NAMES, STEP_HZ, features, hit_targets, peaks
from clearshot.hit_detect.model import HitNet
from clearshot.live_dead.run import live_per_frame
from clearshot.shot_finder import LIVE_AFTER_S, LIVE_BEFORE_S, LIVE_CUTOFF
from hit_prefill import picker_doc
from hit_sides import hit_sides
from labels import Part, load
from score import HIT_TOL_S, match_frames, ratio

TRAIN = ROOT / "train"
CUTOFFS = (0.3, 0.4, 0.5, 0.6)
SIDE_CUTOFF = 0.5  # the cutoff the side is scored at
MIN_GAP_S = 0.25  # labelled hits are never closer than 0.28 s
NEAR = {"p1": True, "p2": True, "p3": False, "p4": False}  # the shot finder's names


def load_match(doc: dict, labels) -> dict:
    """Inputs per step, what the detector should say, and the labels."""
    x, frames = features(doc)
    fps = doc["video"]["fps"]
    rallies = [([h.frame for h in r.hits], r.end_frame) for r in labels.rallies]
    y, mask = hit_targets(frames, fps, rallies)
    # side: taught at the steps around each labelled hit, weighted like the hit bump
    side = np.zeros(len(frames), np.float32)
    side_w = np.zeros(len(frames), np.float32)
    sides = hit_sides(doc, labels)
    for f, near in sides:
        if near is None:
            continue
        k = int(np.argmin(np.abs(frames - f)))
        for d in (-1, 0, 1):
            if 0 <= k + d < len(frames):
                w = float(np.exp(-0.5 * d * d))
                if w > side_w[k + d]:
                    side[k + d], side_w[k + d] = float(near), w
    return {"x": x, "y": y, "mask": mask, "side": side, "side_w": side_w,
            "frames": frames, "labels": labels, "sides": sides, "fps": fps}  # fmt: skip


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
    ds = list(data.values())
    allx = np.concatenate([d["x"][d["mask"] > 0] for d in ds])
    net = HitNet(len(NAMES), args.ch, args.dropout).to(device)
    net.mean.copy_(torch.from_numpy(allx.mean(0)))
    net.std.copy_(torch.from_numpy(allx.std(0) + 1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    n = round(args.chunk_s * STEP_HZ)
    # chunks start where they overlap labelled time
    starts = []
    for d in ds:
        s = np.flatnonzero(np.convolve(d["mask"], np.ones(n), "full")[n - 1 :] > 0)
        starts.append(s[s <= len(d["mask"]) - n])
    weights = np.array([len(s) for s in starts], float)
    weights /= weights.sum()
    pos_weight = torch.tensor(args.pos_weight, device=device)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    net.train()
    for it in range(1, args.iters + 1):
        batch = {k: [] for k in ("x", "y", "mask", "side", "side_w")}
        for m in rng.choice(len(ds), size=args.batch, p=weights):
            s = rng.choice(starts[m])
            for k, rows in batch.items():
                rows.append(ds[m][k][s : s + n])
        b = {k: torch.from_numpy(np.stack(v)).to(device) for k, v in batch.items()}
        x = mirror(b["x"]) if rng.random() < 0.5 else b["x"]
        logit = net(x)
        hit = bce(logit[:, 0], b["y"], reduction="none", pos_weight=pos_weight)
        hit = (hit * b["mask"]).sum() / b["mask"].sum().clamp(min=1)
        side = bce(logit[:, 1], b["side"], reduction="none")
        side = (side * b["side_w"]).sum() / b["side_w"].sum().clamp(min=1)
        loss = hit + args.side_weight * side
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not args.quiet and (it % 500 == 0 or it == args.iters):
            print(f"  step {it}/{args.iters}  hit loss {hit.item():.4f}  side loss "
                  f"{side.item():.4f}", flush=True)  # fmt: skip
    return net


def detect(p_hit, p_near, frames, cut: float) -> list[tuple[int, bool]]:
    """(frame, hitter on the near side) of each hit the detector finds."""
    out = []
    for f in peaks(p_hit, frames, cut, max(1, round(MIN_GAP_S * STEP_HZ))):
        k = int(np.argmin(np.abs(frames - f)))
        out.append((f, bool(p_near[k] >= 0.5)))
    return out


def live(c: dict, hits: list[tuple[int, bool]]) -> list[tuple[int, bool]]:
    """The hits the live/dead detector lets through, by the shot finder's rule."""
    p, fps = c["live"], c["fps"]
    a, b = round(LIVE_BEFORE_S * fps), round(LIVE_AFTER_S * fps)
    return [
        h
        for h in hits
        if p[max(0, h[0] - a) : h[0] + b + 1].max(initial=0.0) >= LIVE_CUTOFF
    ]


def score(cs: list[dict], hits_of) -> dict:
    """Summed over clips, scored like the scorecard: hits within 0.1 s of a labelled hit;
    hits between rallies (more than 0.5 s before a serve) don't count as fake, but are counted.
    Of the found hits whose labelled side is known, how many name the right side."""
    t = dict.fromkeys(
        ("matched", "predicted", "labelled", "between", "side_known", "side_right"), 0
    )
    for c in cs:
        truth = c["sides"]
        fps = c["fps"]
        lead = round(0.5 * fps)
        windows = [(r.hits[0].frame - lead, r.end_frame) for r in c["labels"].rallies]
        hits = hits_of(c)
        inside = [h for h in hits if any(a <= h[0] <= b for a, b in windows)]
        m = match_frames(
            [f for f, _ in truth],
            [f for f, _ in inside],
            max(1, round(HIT_TOL_S * fps)),
        )
        t["matched"] += len(m)
        t["predicted"] += len(inside)
        t["labelled"] += len(truth)
        t["between"] += len(hits) - len(inside)
        for i, j in m:
            if truth[i][1] is not None:
                t["side_known"] += 1
                t["side_right"] += truth[i][1] == inside[j][1]
    return t


def pct(v) -> str:
    return "  –  " if v is None else f"{v:5.1%}"


def line(name: str, t: dict, side: bool = False) -> str:
    m, p, lab = t["matched"], t["predicted"], t["labelled"]
    s = (f"   side right {pct(ratio(t['side_right'], t['side_known']))} "
         f"({t['side_right']}/{t['side_known']})") if side else ""  # fmt: skip
    return (f"  {name:24} {pct(ratio(m, lab))} ({m}/{lab})   {pct(ratio(m, p))}   "
            f"fake {p - m:3}   missed {lab - m:3}   between {t['between']:3}{s}")  # fmt: skip


def predict_all(net: HitNet, cs: list[dict], device: str) -> None:
    for c in cs:
        c["p_hit"], c["p_near"] = net.predict(c["x"], device)


def report(cs: list[dict], with_finder: bool) -> None:
    print("  who                      recall            precision")
    if with_finder:
        print(line("shot finder", score(cs, lambda c: c["finder"]), side=True))
    for cut in CUTOFFS:
        t = score(cs, lambda c, k=cut: detect(c["p_hit"], c["p_near"], c["frames"], k))
        print(line(f"detector, cutoff {cut}", t, side=cut == SIDE_CUTOFF))
    if not with_finder:
        return
    print("\n  Same, dropping hits the live/dead detector says are in dead time")
    for cut in CUTOFFS:
        t = score(
            cs,
            lambda c, k=cut: live(c, detect(c["p_hit"], c["p_near"], c["frames"], k)),
        )
        print(line(f"detector, cutoff {cut}", t, side=cut == SIDE_CUTOFF))


def cross_check(matches: dict, args, device: str) -> None:
    """Each training match held out once: how a model trained on the others does on it."""
    print(f"width {args.ch}, dropout {args.dropout}, {args.iters} steps")
    for name, d in matches.items():
        net = train({k: v for k, v in matches.items() if k != name}, args, device)
        predict_all(net, [d], device)
        print(f"\n{name} held out")
        report([d], with_finder=False)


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
    ap.add_argument("--side-weight", type=float, default=1.0)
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
        labels = load(lab)
        if Part.hits not in labels.parts:
            continue
        matches[lab.stem] = load_match(picker_doc(lab.stem), labels)
        n = sum(len(r.hits) for r in labels.rallies)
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
        c = load_match(doc, load(lab))
        c["live"] = live_per_frame(doc)
        shots = json.loads(fj.with_name("match.json").read_text())["rallies"]
        c["finder"] = [
            (s["hit_frame"], NEAR[s["hitter_id"]]) for r in shots for s in r["shots"]
        ]
        clips.append(c)
    predict_all(net, clips, device)
    print(f"\nBench hits (outputs {args.outputs}), within 0.1 s of a labelled hit")
    report(clips, with_finder=True)


if __name__ == "__main__":
    main()
