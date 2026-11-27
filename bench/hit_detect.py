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
Also the hard moments (train/labels/moments/, bench/moment_label.py): 2 s windows where every
hit and its side is labelled; only those windows are trained on. Off by default (--moments):
they gave no gain (3 seeds missed 25.7 bench hits on average with them, 21.7 without).
The detector learns three things per step: is a hit right here, is the hitter on the near
side of the net, and which of the 4 player places of the input holds the hitter. The side of
each labelled hit comes from hit_sides.py; the place from the saved player names
(bench/player_names.py, steps 1-5), which link the labelled player (p2) to a person.

On the bench clips (never trained on) it reports, next to the shot finder (hits from
bench/outputs/<--outputs>/<clip>/match.json):
  - hits found within 0.1 s of a labelled hit, for a few cutoffs, then with hits in dead time
    dropped by the live/dead detector (the shot finder's own rule)
  - of the hits found, how many name the right side of the net, and the right player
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
from clearshot.follow import follow
from clearshot.hit_detect.features import (
    NAMES,
    SLOTS,
    STEP_HZ,
    features,
    hit_targets,
    peaks,
    slot_people,
)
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
NAMES_DIR = TRAIN / "outputs" / "names"  # bench/player_names.py
MIRROR_SLOT = torch.tensor([1, 0, 3, 2])  # mirroring swaps the two places on each side


def load_match(doc: dict, labels, clip: str) -> dict:
    """Inputs per step, what the detector should say, and the labels.

    Who hit: each labelled hit names a player (p2). The saved names (bench/player_names.py)
    say which followed player number is p2 in that rally, and the followed number says which
    person, so which of the 4 player places of the input holds the hitter at that moment.
    Hits whose player can't be placed teach nothing about who hit."""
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
    c = {"x": x, "y": y, "mask": mask, "side": side, "side_w": side_w,
         "frames": frames, "labels": labels, "sides": sides, "fps": fps}  # fmt: skip
    c["tracks"] = follow(doc["poses"], fps)
    c["boxes"] = [[q["box"] for q in p["people"]] for p in doc["poses"]]
    c["slots"] = slot_people(doc, frames)
    c["ends"] = np.array([r.end_frame for r in labels.rallies])
    c["hits_who"] = [(h.frame, h.player_id) for r in labels.rallies for h in r.hits]
    # A match with no saved names (bench/player_names.py not run yet, e.g. BR09-13) teaches when and which
    # side, not who: its hits can't be tied to a person.
    names_path = NAMES_DIR / f"{clip}.json"
    names = json.loads(names_path.read_text()) if names_path.exists() else None
    c["pairings"] = (
        [{int(k): v for k, v in p.items()} for p in names["rallies"]] if names else []
    )
    c["to_label"] = {int(k): v for k, v in names["to_label"].items()} if names else {}
    who = np.full(len(frames), -1, np.int64)
    who_w = np.zeros(len(frames), np.float32)
    for f, player in c["hits_who"] if names else []:
        k = int(np.argmin(np.abs(frames - f)))
        slot = next(
            (s_ for s_ in range(len(SLOTS)) if who_name(c, k, s_) == player), None
        )
        if slot is None:
            continue
        for d in (-1, 0, 1):
            if 0 <= k + d < len(frames):
                w = float(np.exp(-0.5 * d * d))
                if w > who_w[k + d]:
                    who[k + d], who_w[k + d] = slot, w
    c["who"], c["who_w"] = who, who_w
    return c


def load_moments(doc: dict, mom: dict) -> dict:
    """Inputs per step and what the detector should say, from hard-moment labels
    (train/labels/moments/<match>.json, bench/moment_label.py): only the steps inside the
    windows marked done are trained on; every hit in them is labelled with its side of the
    net. No player names, so nothing about who hit."""
    x, frames = features(doc)
    fps = doc["video"]["fps"]
    done = [m for m in mom["moments"] if m["status"] == "done"]
    y, _ = hit_targets(frames, fps, [])
    mask = np.zeros(len(frames), np.float32)
    side = np.zeros(len(frames), np.float32)
    side_w = np.zeros(len(frames), np.float32)
    step_s = 1.0 / STEP_HZ
    t = frames / fps
    for m in done:
        mask[(frames >= m["start"]) & (frames <= m["end"])] = 1.0
        for f, s in m["hits"]:
            y = np.maximum(y, np.exp(-0.5 * ((t - f / fps) / step_s) ** 2))
            k = int(np.argmin(np.abs(frames - f)))
            for d in (-1, 0, 1):
                if 0 <= k + d < len(frames):
                    w = float(np.exp(-0.5 * d * d))
                    if w > side_w[k + d]:
                        side[k + d], side_w[k + d] = float(s == "near"), w
    n = len(frames)
    return {"x": x, "y": y, "mask": mask, "side": side, "side_w": side_w, "frames": frames,
            "fps": fps, "who": np.full(n, -1, np.int64), "who_w": np.zeros(n, np.float32)}  # fmt: skip


NEARBY_POSES = (
    3  # body-point frames either side to look for the person (0.25 s at 60 fps)
)


def _followed_nearby(c: dict, i: int, box) -> int | None:
    """The followed player number whose box overlaps `box` most on a nearby body-point frame."""
    from clearshot.phase0.pose import iou_matrix

    for d in sorted(range(-NEARBY_POSES, NEARBY_POSES + 1), key=abs):
        ii = i + d
        if d == 0 or not 0 <= ii < len(c["tracks"]) or not c["tracks"][ii]:
            continue
        js = list(c["tracks"][ii])
        ov = iou_matrix(
            np.array([box], float), np.array([c["boxes"][ii][j] for j in js], float)
        )[0]
        if ov.max() >= 0.3:
            return c["tracks"][ii][js[int(ov.argmax())]]
    return None


def who_name(c: dict, k: int, slot: int) -> str | None:
    """The labelled player (p1-p4) in player place `slot` at step k, through the followed
    number and that rally's saved names; None if nobody is there or the name is unknown."""
    at = c["slots"][k][slot]
    if at is None:
        return None
    if not c["pairings"]:  # no saved names for this match
        return None
    i, j = at
    number = c["tracks"][i].get(j)
    if (
        number is None
    ):  # not followed right here (lunging, jumping): look just around it
        number = _followed_nearby(c, i, c["boxes"][i][j])
    if number is None:
        return None
    r = min(int(np.searchsorted(c["ends"], c["frames"][k])), len(c["ends"]) - 1)
    name = c["pairings"][r].get(int(number))
    return c["to_label"].get(name)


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


def _slot_swap(a: str, b: str) -> list[int]:
    """Column order that swaps player places a and b (all their columns)."""
    return [
        NAMES.index(
            n.replace(f"{a}_", "X_").replace(f"{b}_", f"{a}_").replace("X_", f"{b}_")
        )
        for n in NAMES
    ]


_SWAP_NEAR, _SWAP_FAR = _slot_swap("near0", "near1"), _slot_swap("far0", "far1")


def swap_places(
    x: torch.Tensor, who: torch.Tensor, rng
) -> tuple[torch.Tensor, torch.Tensor]:
    """For each chunk, swap the two players on each side of the net half the time (and the
    hitter place with them), so places say nothing about who hits: the detector has to tell
    the hitter by how they move."""
    x, who = x.clone(), who.clone()
    for cols, (a, b) in ((_SWAP_NEAR, (0, 1)), (_SWAP_FAR, (2, 3))):
        pick = torch.from_numpy(rng.random(len(x)) < 0.5).to(x.device)
        x[pick] = x[pick][..., cols]
        w = who[pick]
        who[pick] = torch.where(w == a, b, torch.where(w == b, a, w))
    return x, who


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
        batch = {k: [] for k in ("x", "y", "mask", "side", "side_w", "who", "who_w")}
        for m in rng.choice(len(ds), size=args.batch, p=weights):
            s = rng.choice(starts[m])
            for k, rows in batch.items():
                rows.append(ds[m][k][s : s + n])
        b = {k: torch.from_numpy(np.stack(v)).to(device) for k, v in batch.items()}
        x, who = b["x"], b["who"]
        if rng.random() < 0.5:
            x = mirror(x)
            who = torch.where(who >= 0, MIRROR_SLOT.to(device)[who.clamp(min=0)], who)
        if args.swap_places:
            x, who = swap_places(x, who, rng)
        logit = net(x)
        hit = bce(logit[:, 0], b["y"], reduction="none", pos_weight=pos_weight)
        hit = (hit * b["mask"]).sum() / b["mask"].sum().clamp(min=1)
        side = bce(logit[:, 1], b["side"], reduction="none")
        side = (side * b["side_w"]).sum() / b["side_w"].sum().clamp(min=1)
        place = torch.nn.functional.cross_entropy(
            logit[:, 2:], who.clamp(min=0), reduction="none"
        )
        place = (place * b["who_w"]).sum() / b["who_w"].sum().clamp(min=1)
        loss = hit + args.side_weight * side + args.who_weight * place
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not args.quiet and (it % 500 == 0 or it == args.iters):
            print(f"  step {it}/{args.iters}  hit loss {hit.item():.4f}  side loss "
                  f"{side.item():.4f}  who loss {place.item():.4f}", flush=True)  # fmt: skip
    return net


_WRIST_DOT = [
    [NAMES.index(f"{slot}_{w}_dot_{xy}") for xy in ("x", "y")]
    for slot in SLOTS
    for w in ("lw", "rw")
]


def nearest_wrist(c: dict, k: int, near: bool) -> int | None:
    """The player place on that side with a wrist nearest the dot at step k (a simple rule to
    compare with: it fails when players overlap)."""
    best, out = np.inf, None
    for slot in (0, 1) if near else (2, 3):
        for w in range(2):
            dx, dy = c["x"][k, _WRIST_DOT[2 * slot + w]]
            if (dx or dy) and np.hypot(dx, dy) < best:
                best, out = float(np.hypot(dx, dy)), slot
    return out


def detect(c: dict, cut: float) -> list[tuple]:
    """(frame, hitter on the near side, hitter by the detector, hitter by the nearest-wrist
    rule) of each hit the detector finds; hitters as labelled players (p1-p4) or None."""
    out = []
    frames = c["frames"]
    for f in peaks(c["p_hit"], frames, cut, max(1, round(MIN_GAP_S * STEP_HZ))):
        k = int(np.argmin(np.abs(frames - f)))
        near = bool(c["p_near"][k] >= 0.5)
        side = (0, 1) if near else (2, 3)
        slot = max(side, key=lambda s_: c["p_who"][k, s_])
        wrist = nearest_wrist(c, k, near)
        out.append(
            (
                f,
                near,
                who_name(c, k, slot),
                None if wrist is None else who_name(c, k, wrist),
            )
        )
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
    Of the found hits whose labelled side is known, how many name the right side; of all the
    found hits, how many name the right player (by the detector, and by the nearest wrist)."""
    t = dict.fromkeys(
        ("matched", "predicted", "labelled", "between", "side_known", "side_right",
         "who_right", "wrist_right", "who_possible"), 0,
    )  # fmt: skip
    for c in cs:
        truth = c["sides"]
        fps = c["fps"]
        lead = round(0.5 * fps)
        windows = [(r.hits[0].frame - lead, r.end_frame) for r in c["labels"].rallies]
        hits = hits_of(c)
        inside = [h for h in hits if any(a <= h[0] <= b for a, b in windows)]
        m = match_frames(
            [f for f, _ in truth],
            [h[0] for h in inside],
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
            t["who_right"] += inside[j][2] == c["hits_who"][i][1]
            t["wrist_right"] += inside[j][3] == c["hits_who"][i][1]
            k = int(np.argmin(np.abs(c["frames"] - inside[j][0])))
            t["who_possible"] += any(
                who_name(c, k, s_) == c["hits_who"][i][1] for s_ in range(len(SLOTS))
            )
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
        c["p_hit"], c["p_near"], c["p_who"] = net.predict(c["x"], device)


def report(cs: list[dict], with_finder: bool) -> None:
    print("  who                      recall            precision")
    if with_finder:
        print(line("shot finder", score(cs, lambda c: c["finder"]), side=True))
    for cut in CUTOFFS:
        t = score(cs, lambda c, k=cut: detect(c, k))
        print(line(f"detector, cutoff {cut}", t, side=cut == SIDE_CUTOFF))
    if not with_finder:
        return
    print("\n  Same, dropping hits the live/dead detector says are in dead time")
    for cut in CUTOFFS:
        t = score(
            cs,
            lambda c, k=cut: live(c, detect(c, k)),
        )
        print(line(f"detector, cutoff {cut}", t, side=cut == SIDE_CUTOFF))
    who_table(cs, with_finder)


def who_table(cs: list[dict], with_finder: bool) -> None:
    """Of the hits found (cutoff SIDE_CUTOFF, dead time dropped), how many name the right
    player. The code's player names come from the saved names (steps 1-5), paired with p1-p4
    once per clip; "best possible" counts the found hits whose labelled player is in one of
    the 4 player places under the right name at all."""
    hits = lambda c: live(c, detect(c, SIDE_CUTOFF))
    t = score(cs, hits)
    m = t["matched"]
    print(
        f"\n  Who hit, of the {m} hits found (cutoff {SIDE_CUTOFF}, dead time dropped)"
    )
    if with_finder:
        f = score(cs, lambda c: c["finder"])
        print(f"  shot finder (names spots, not people)  {pct(ratio(f['who_right'], f['matched']))} "
              f"({f['who_right']}/{f['matched']} of its own {f['matched']} found)")  # fmt: skip
    print(
        f"  nearest wrist to the shuttle            {pct(ratio(t['wrist_right'], m))} ({t['wrist_right']}/{m})"
    )
    print(
        f"  hit detector                            {pct(ratio(t['who_right'], m))} ({t['who_right']}/{m})"
    )
    print(
        f"  best possible with these names          {pct(ratio(t['who_possible'], m))} ({t['who_possible']}/{m})"
    )


def cross_check(matches: dict, args, device: str) -> None:
    """Each training match held out once: how a model trained on the others does on it."""
    print(f"width {args.ch}, dropout {args.dropout}, {args.iters} steps")
    for name, d in matches.items():
        if "labels" not in d:  # hard moments only: no whole rallies to score
            continue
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
    ap.add_argument("--who-weight", type=float, default=1.0)
    ap.add_argument(
        "--no-swap-places", dest="swap_places", action="store_false",
        help="don't swap the two players on each side during training",
    )  # fmt: skip
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--moments", action="store_true",
        help="also train on the hard-moment labels (train/labels/moments/)",
    )  # fmt: skip
    ap.add_argument(
        "--hold", nargs="+", default=[], metavar="MATCH",
        help="training matches left out of training and scored after it, instead of the "
        "bench (to choose --iters without touching the bench)",
    )  # fmt: skip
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
        doc = picker_doc(lab.stem)
        matches[lab.stem] = load_match(doc, labels, lab.stem)
        if lab.stem in args.hold:
            matches[lab.stem]["live"] = live_per_frame(doc)
        n = sum(len(r.hits) for r in labels.rallies)
        print(f"  {lab.stem}: {n} labelled hits (serves included)")
    if args.moments:
        for lab in sorted((TRAIN / "labels" / "moments").glob("BR*.json")):
            mom = json.loads(lab.read_text())
            doc = json.loads((TRAIN / "outputs" / lab.stem / "frames.json").read_text())
            matches[lab.stem] = load_moments(doc, mom)
            done = [m for m in mom["moments"] if m["status"] == "done"]
            n = sum(len(m["hits"]) for m in done)
            print(f"  {lab.stem}: {len(done)} hard moments, {n} labelled hits")
    if args.cv:
        cross_check(matches, args, device)
        return
    held = {k: matches.pop(k) for k in args.hold}
    if args.load:
        net = HitNet.load(args.save, device)
        print(f"loaded {args.save}")
    else:
        print(f"training on {', '.join(matches)}  ({device})")
        net = train(matches, args, device)
        net.save(args.save, trained_on=list(matches))
        print(f"saved {args.save}")
    if held:
        predict_all(net, list(held.values()), device)
        print(f"\nHeld out {', '.join(held)} ({args.iters} steps), dead time dropped")
        for cut in (0.4, 0.5):
            t = score(list(held.values()), lambda c, k=cut: live(c, detect(c, k)))
            print(line(f"detector, cutoff {cut}", t))
        return

    # ---- bench clips: never trained on -----------------------------------------------------
    out_dir = BENCH / "outputs" / args.outputs
    clips = []
    for lab in sorted((BENCH / "labels").glob("[0-9]*.json")):
        fj = out_dir / lab.stem / "frames.json"
        if not fj.exists():
            continue
        doc = json.loads(fj.read_text())
        c = load_match(doc, load(lab), lab.stem)
        c["live"] = live_per_frame(doc)
        shots = json.loads(fj.with_name("match.json").read_text())["rallies"]
        c["finder"] = [
            (s["hit_frame"], NEAR[s["hitter_id"]], s["hitter_id"], s["hitter_id"])
            for r in shots
            for s in r["shots"]
        ]
        clips.append(c)
    predict_all(net, clips, device)
    print(f"\nBench hits (outputs {args.outputs}), within 0.1 s of a labelled hit")
    report(clips, with_finder=True)


if __name__ == "__main__":
    main()
