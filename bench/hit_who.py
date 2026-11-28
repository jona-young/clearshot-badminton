"""Train the "which of these two players hit it" model, then test it on the bench clips.

    uv run --project pipeline --extra cuda python bench/hit_who.py           # train + test
    uv run --project pipeline --extra cuda python bench/hit_who.py --load    # test only

Training examples: every labelled hit on the training matches (train/labels/BR*.json). The
side of the net comes from hit_sides.py; the two candidates are the two followed players on
that side; the hitter is the person you clicked (train/labels/hitters/), or with --names the
candidate the saved player names (bench/player_names.py, steps 1-5) give the labelled player.
Hits where the hitter isn't one of the two candidates are left out.
Clues: clearshot.hit_detect.who.

Test on the bench clips (never trained on): the hits the hit detector finds (weights/
hit_detect.pt, cutoff 0.5, dead time dropped by the live/dead detector, as hit_detect.py),
matched to labelled hits within HIT_TOL_S (score.py). For each, the hitter by this model and by the nearest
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
from clearshot import stretches
from clearshot.follow import follow, rally_sides
from clearshot.hit_detect.model import HitNet
from clearshot.hit_detect.who import (
    CLUES,
    N_IN,
    K,
    WhoNet,
    candidates,
    fill_at_hit,
    fill_by_look,
    pair_inputs,
)  # fmt: skip
from clearshot.live_dead.run import live_per_frame
from clearshot.look_model import LookNet, cosine, learn_match
from clearshot.phase0.pose import iou_matrix
from hit_prefill import picker_doc
from hit_sides import hit_sides
from labels import load
from look_crops import CROP_H, CROP_W
from look_model import load_crops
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


def clicked_number(poses, tracks, pf, click: dict | None) -> int | None:
    """The followed number of the person you clicked as the hitter (on the clicked frame, or
    the frames just around it if they weren't followed right then)."""
    if not click:
        return None
    from clearshot.phase0.pose import iou_matrix

    i0 = int(np.argmin(np.abs(pf - click["frame"])))
    box = np.array([click["box"]], float)
    for d in sorted(range(-3, 4), key=abs):
        i = i0 + d
        if not 0 <= i < len(poses) or not tracks[i]:
            continue
        js = list(tracks[i])
        ov = iou_matrix(
            box, np.array([poses[i]["people"][j]["box"] for j in js], float)
        )[0]
        if ov.max() >= (0.95 if d == 0 else 0.3):
            return tracks[i][js[int(ov.argmax())]]
    return None


def examples(clip: str, use_clicks: bool = True, fill: bool = True, look_fill: bool = False):
    """(pairs, which candidate hit) for every usable labelled hit of a training match. The
    hitter is the person you clicked (train/labels/hitters/), or without clicks the candidate
    the saved player names give the labelled player. With `fill`, the hitting side's missing
    players are filled in around each hit first (fill_at_hit), as in the test; with
    `look_fill` also players mid-jump (fill_by_look)."""
    labels = load(TRAIN / "labels" / f"{clip}.json")
    doc = picker_doc(clip)
    tracks = follow(doc["poses"], doc["video"]["fps"])
    look = Look(ROOT / doc["video"]["path"], "cuda" if torch.cuda.is_available() else "cpu") if look_fill else None
    pf = np.array([p["frame"] for p in doc["poses"]])
    names = Names(clip, labels)
    side = dict(hit_sides(doc, labels))
    clicks = {}
    if use_clicks and (HITTERS / f"{clip}.json").exists():
        clicks = json.loads((HITTERS / f"{clip}.json").read_text())["hitters"]
    xs, ys = [], []
    for r in labels.rallies:
        for h in r.hits:
            near = side.get(h.frame)
            if near is None:
                continue
            ft = tracks
            if fill:
                ft = fill_at_hit(doc["poses"], tracks, h.frame, near, doc["video"]["fps"])
            if look_fill:
                ft = fill_by_look(doc["poses"], ft, h.frame, near, doc["video"]["fps"], look)
            cands = candidates(doc["poses"], ft, h.frame, near)
            if len(cands) != 2:
                continue
            if clicks:
                num = clicked_number(doc["poses"], ft, pf, clicks.get(str(h.frame)))
                hit = [k == num for k in cands]
            else:
                hit = [names.of(k, h.frame) == h.player_id for k in cands]
            if sum(hit) != 1:
                continue
            xs.append(pair_inputs(doc, ft, cands, h.frame, pf))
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


class Look:
    """look(frame, box) -> fingerprint (length 1) of that box in a clip's video, by the look
    model trained on the hitter clicks (for fill_by_look)."""

    def __init__(self, video: Path, device: str) -> None:
        import cv2

        self.cv2, self.device = cv2, device
        self.cap = cv2.VideoCapture(str(video))
        self.net = LookNet.load(STRETCH_LOOK, device)
        self.frames: dict[int, np.ndarray] = {}
        self.memo: dict[tuple, np.ndarray] = {}

    def __call__(self, frame: int, box) -> np.ndarray:
        key = (frame, *np.round(box).astype(int))
        if key not in self.memo:
            if frame not in self.frames:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, frame)
                self.frames[frame] = self.cap.read()[1]
            img = self.frames[frame]
            H, W = img.shape[:2]
            x1, y1, x2, y2 = box
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
            pic = self.cv2.resize(img[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)], (CROP_W, CROP_H))
            v = self.net.fingerprints(pic[None], self.device)[0]
            self.memo[key] = v / max(float(np.linalg.norm(v)), 1e-9)
        return self.memo[key]


PICTURE_SURE = 0.8  # which-of-2 less sure than this: the picture model breaks the tie


def picture_scores(weights: Path, device: str) -> dict[str, list]:
    """Per bench clip, (moment, per player per frame contact chance) of the picture model
    (bench/picture_train3.py) at every flagged moment (bench/picture_cut3.py)."""
    import picture_train3 as pt

    pnet = pt.PictureNet3(False).to(device)
    pnet.load_state_dict(torch.load(weights, map_location=device))
    ms = [m for m in pt.load(pt.BENCH_CLIPS) if m["source"] in ("flag", "label")]
    out: dict[str, list] = {}
    for m, p in zip(ms, pt.predict(pnet, ms, device)):
        out.setdefault(m["match"], []).append((m, p))
    return out


def picture_pick(moments, poses, tracks, pf, cands, f: int) -> int | None:
    """Index into cands of the player whose racket-arm pictures score higher at frame f, from
    the flagged moment at f whose 2 players are the 2 candidates; None if there is none."""
    from clearshot.hit_detect.features import _slot_people

    if len(cands) != 2:
        return None
    for m, p in moments:
        if abs(m["frame"] - f) > 3:
            continue
        i0 = int(np.argmin(np.abs(pf - m["frame"])))
        people = poses[i0]["people"]
        slots = _slot_people(people)
        slots = slots[:2] if m["near"] else slots[2:]
        nums = [None if q is None else tracks[i0].get(next(j for j, qq in enumerate(people) if qq is q))
                for q in slots]  # fmt: skip
        if set(nums) != set(cands):
            continue
        t = int(np.argmin(np.abs(np.array(m["frames"]) - f)))
        a, b = max(0, t - 2), t + 3
        return cands.index(nums[int(p[1, a:b].max() > p[0, a:b].max())])
    return None


def test(
    net: WhoNet, device: str, outputs: str, fill: bool = True, any_count: bool = True,
    look_fill: bool = True, detectors: list[Path] | None = None, cutoff: float | None = None,
    picture: dict[str, list] | None = None,
) -> None:  # fmt: skip
    """Prints the funnel of all labelled bench hits: not found, hitter not followed at the
    hit, partner picked, right person but wrong name, right. A hitter counts as followed when
    the person you clicked has one of the two candidate numbers; with `fill`, numbers the
    follower left unused around the hit are filled in first (fill_at_hit), and with
    `look_fill` also by look, for players mid-jump (fill_by_look). With `any_count` the
    which-of-2 model also decides when 1 or 3 players are found on the hitting side.
    With several `detectors`, their scores are averaged (a panel of hit detectors).
    With `picture` (picture_scores), where which-of-2 is less sure than PICTURE_SURE, the
    picture model picks between the 2 candidates instead."""
    net.eval()  # scored directly below (the tie-break needs how sure it is)
    dets = [HitNet.load(w, device) for w in detectors or [ROOT / "weights" / "hit_detect.pt"]]
    cutoff = hd.SIDE_CUTOFF if cutoff is None else cutoff
    t = dict.fromkeys(
        ("labelled", "found", "followed", "person", "wrist", "named", "stretch"), 0
    )
    for lab in sorted((BENCH / "labels").glob("[0-9]*.json")):
        fj = BENCH / "outputs" / outputs / lab.stem / "frames.json"
        doc = json.loads(fj.read_text())
        labels = load(lab)
        t0 = dict(t)
        c = hd.load_match(doc, labels, lab.stem)
        c["live"] = live_per_frame(doc)
        outs = [d.predict(c["x"], device) for d in dets]
        c["p_hit"], c["p_near"], c["p_who"] = (np.mean([o[k] for o in outs], 0) for k in range(3))
        found = hd.live(c, hd.detect(c, cutoff))
        fps = c["fps"]
        lead = round(0.5 * fps)
        windows = [(r.hits[0].frame - lead, r.end_frame) for r in labels.rallies]
        found = [h for h in found if any(a <= h[0] <= b for a, b in windows)]
        truth = c["hits_who"]
        t["labelled"] += len(truth)
        m = match_frames(
            [f for f, _ in truth], [h[0] for h in found], max(1, round(HIT_TOL_S * fps))
        )
        poses = doc["poses"]
        pf = np.array([p["frame"] for p in poses])
        names = Names(lab.stem, labels)
        items = []  # right-person hits, for naming the picked hitter by look
        clicks = json.loads((HITTERS / f"{lab.stem}.json").read_text())["hitters"]
        look = Look(ROOT / doc["video"]["path"], device) if look_fill else None
        for i, j in m:
            f, near = found[j][0], found[j][1]
            player = truth[i][1]
            t["found"] += 1
            tracks = c["tracks"]
            if fill:
                tracks = fill_at_hit(poses, tracks, f, near, fps)
            if look_fill:
                tracks = fill_by_look(poses, tracks, f, near, fps, look)
            cands = candidates(poses, tracks, f, near, None if any_count else 2)
            num = clicked_number(poses, tracks, pf, clicks.get(str(truth[i][0])))
            if num not in cands or (not any_count and len(cands) != 2):
                continue
            t["followed"] += 1
            pair = pair_inputs(doc, tracks, cands, f, pf)
            with torch.no_grad():
                sure = torch.softmax(net(torch.from_numpy(pair[None]).to(device))[0], 0)
            k = int(sure.argmax())
            if picture is not None and float(sure.max()) < PICTURE_SURE:
                pp = picture_pick(picture.get(lab.stem, []), poses, tracks, pf, list(cands), f)
                k = k if pp is None else pp
            pick = cands[k]
            wrist = cands[int(np.argmax(pair[:, -1]))] if pair[:, -1].any() else None
            t["wrist"] += wrist == num
            if pick != num:
                continue
            t["person"] += 1
            r = min(int(np.searchsorted(names.ends, f)), len(names.ends) - 1)
            team = {names.pairings[r].get(int(k)) for k in cands} - {None}
            items.append((player, team, hitter_boxes(poses, tracks, pf, pick, f), r, pick, f))
        c_ = c["tracks"]
        serve_near = []  # the hit detector's side of the hit found at each serve (if any)
        for r_ in labels.rallies:
            near_f = [h for h in found if abs(h[0] - r_.hits[0].frame) <= HIT_TOL_S * fps]
            serve_near.append(near_f[0][1] if near_f else None)
        got = name_by_look(lab.stem, doc, labels, c_, names, items, device, serve_near)
        t["named"] += got["look"]
        t["stretch"] += got["stretch"]
        d = {k: t[k] - t0[k] for k in t}
        print(f"  {lab.stem}: {d['labelled']} hits = {d['labelled'] - d['found']} not found + "
              f"{d['found'] - d['followed']} not followed + {d['followed'] - d['person']} partner + "
              f"{d['person'] - d['stretch']} wrong name + {d['stretch']} right", flush=True)  # fmt: skip
    n, fo, pe, na = t["labelled"], t["found"], t["followed"], t["person"]
    print(f"\nAll {n} labelled bench hits")
    print(f"  {n - fo:4d}  not found by the hit detector")
    print(f"  {fo - pe:4d}  hitter not followed at the hit")
    print(f"  {pe - na:4d}  partner picked")
    for key, how in (("named", "hit pictures vs looks of the saved names"),
                     ("stretch", "stretches named by look (clearshot.stretches)")):  # fmt: skip
        print(f"  naming: {how}")
        print(f"    {na - t[key]:4d}  right person, wrong name")
        print(f"    {t[key]:4d}  right  ({t[key] / n:.1%})")
    print(f"  (nearest wrist instead of the which-of-2 model: right person {t['wrist']} of {pe})")


STRETCH_LOOK = ROOT / "weights" / "look_hit_nr.pt"  # look model trained on the hitter clicks
SERVE_REACH_S = 0.25  # pictures this close to a serve vote on the names
LOOK = ROOT / "weights" / "look_a.pt"  # the look model the naming starts from (--look)
HIT_POSES = 2  # body-point frames either side of the hit to take pictures of the hitter


def hitter_boxes(poses, tracks, pf, number: int, f: int) -> list[tuple[int, list]]:
    """(frame, box) of the picked hitter around frame f: their box on the body-point frame
    nearest f (or just around it, if not followed right then), then the boxes that overlap it
    most on the frames either side (by box, not by number, which can swap mid-rally)."""
    i0 = int(np.argmin(np.abs(pf - f)))
    start = None
    for d in sorted(range(-3, 4), key=abs):
        i = i0 + d
        if 0 <= i < len(poses):
            j = next((j for j, k in tracks[i].items() if k == number), None)
            if j is not None:
                start = (i, poses[i]["people"][j]["box"])
                break
    if start is None:
        return []
    out = [(int(pf[start[0]]), start[1])]
    for step in (-1, 1):
        i, box = start
        for _ in range(HIT_POSES):
            i += step
            if not 0 <= i < len(poses) or not poses[i]["people"]:
                break
            boxes = np.array([q["box"] for q in poses[i]["people"]], float)
            ov = iou_matrix(np.array([box], float), boxes)[0]
            if ov.max() < 0.3:
                break
            box = poses[i]["people"][int(ov.argmax())]["box"]
            out.append((int(pf[i]), box))
    return out


def name_by_look(clip, doc, labels, tracks, names, items, device, serve_near) -> dict[str, int]:
    """How many picked hitters get the right name, named two ways after the look model learns
    the match (as in steps 1-5):
      look     each name's look is the average fingerprint of all pictures the saved names
               give it; the hitter's pictures around the hit go to the closer of the two names
               of the hitting team.
      stretch  clearshot.stretches: the hitter's name in their stretch of the rally, the
               names passed along from the serve by comparing pictures at each break."""
    import cv2

    net = LookNet.load(LOOK, device)
    rallies = [(r.hits[0].frame, r.end_frame) for r in labels.rallies]
    crops, meta = load_crops(clip)
    learned, _ = learn_match(
        net,
        crops,
        meta,
        len(rallies),
        device,
        rally_sides(doc["poses"], tracks, rallies),
    )
    fp = learned.fingerprints(crops, device)
    sts = stretches.cut(doc["poses"], tracks, rallies, rally_sides(doc["poses"], tracks, rallies))
    dense, dmeta = load_crops(f"dense_{clip}")  # look_crops.py --per-s 12 --prefix dense_
    fps = doc["video"]["fps"]
    stretches.chain_names(
        sts, doc["poses"], LookNet.load(STRETCH_LOOK, device).fingerprints(dense, device), dmeta,
        names.pairings, [a for a, _ in rallies], SERVE_REACH_S * fps,
        [None if n is None else bool(n) for n in serve_near],
    )  # fmt: skip
    by_name: dict[int, list] = {}
    for c_, (r, k, _) in enumerate(meta):
        g = names.pairings[r].get(int(k))
        if g is not None:
            by_name.setdefault(g, []).append(fp[c_])
    looks = {g: np.mean(v, axis=0) for g, v in by_name.items()}
    want: dict[int, list] = {}
    for n_, (_, _, boxes, *_) in enumerate(items):
        for f, b in boxes:
            want.setdefault(f, []).append((n_, b))
    pics: dict[int, list] = {}
    cap = cv2.VideoCapture(str(ROOT / doc["video"]["path"]))
    f, last = 0, max(want, default=-1)
    while f <= last:
        if f in want:
            ok, img = cap.read()
            if not ok:
                break
            H, W = img.shape[:2]
            for n_, (x1, y1, x2, y2) in want[f]:
                x1, y1 = max(int(x1), 0), max(int(y1), 0)
                x2, y2 = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
                if x2 - x1 >= 8 and y2 - y1 >= 16:
                    pic = cv2.resize(
                        img[y1:y2, x1:x2],
                        (CROP_W, CROP_H),
                        interpolation=cv2.INTER_AREA,
                    )
                    pics.setdefault(n_, []).append(pic)
        elif not cap.grab():
            break
        f += 1
    cap.release()
    by_look: dict[int, str | None] = {}  # item -> name by the hit pictures vs the names' looks
    for n_, (player, team, *_) in enumerate(items):
        if n_ not in pics:
            continue
        v = learned.fingerprints(np.array(pics[n_]), device).mean(0)
        options = [g for g in team if g in looks] if len(team) == 2 else list(looks)
        if options:
            g = min(options, key=lambda g: cosine(v, looks[g]))
            by_look[n_] = names.to_label.get(g)
    right = sum(by_look.get(n_) == it[0] for n_, it in enumerate(items))
    # stretches; where no stretch holds the hitter (partners close all rally, or the follower
    # put 3 people on one side), the name by look instead
    by_stretch = 0
    for n_, (player, _, _, r, k, f) in enumerate(items):
        got = names.to_label.get(stretches.name_at(sts, doc["poses"], r, k, f))
        by_stretch += (got if got is not None else by_look.get(n_)) == player
    return {"look": right, "stretch": by_stretch}


def main() -> None:
    global LOOK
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
    ap.add_argument(
        "--names", dest="clicks", action="store_false",
        help="learn the hitter from the saved player names instead of your hitter clicks",
    )  # fmt: skip
    ap.add_argument(
        "--no-fill", dest="fill", action="store_false",
        help="don't fill in the hitting side's missing players around each hit",
    )  # fmt: skip
    ap.add_argument(
        "--two-only", dest="any_count", action="store_false",
        help="decide only when exactly 2 players are found on the hitting side",
    )  # fmt: skip
    ap.add_argument(
        "--no-look-fill", dest="look_fill", action="store_false",
        help="don't fill in players mid-jump by look (fill_by_look), in training or the test",
    )  # fmt: skip
    ap.add_argument("--look", type=Path, default=LOOK, help="look model to name players with")
    ap.add_argument("--save", type=Path, default=ROOT / "weights" / "hit_who.pt")
    ap.add_argument("--detect", type=Path, nargs="+",
                    help="hit detector weights for the test; several are averaged")  # fmt: skip
    ap.add_argument("--cutoff", type=float, help="hit detector cutoff (default 0.5)")
    ap.add_argument("--picture", type=Path, nargs="?", const=ROOT / "weights" / "picture3.pt",
                    help="break which-of-2's unsure picks with the picture model (picture_train3.py)")  # fmt: skip
    args = ap.parse_args()
    LOOK = args.look
    # same count every run: the graphics card's fast maths can add numbers in a different
    # order each run, so learning each match's players (learn_match) came out differently
    # even with the same seed (bench count 330-334 between identical runs)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.load:
        net = WhoNet.load(args.save, device)
    else:
        xs, ys = [], []
        for lab in sorted((TRAIN / "labels").glob("BR*.json")):
            x, y = examples(lab.stem, args.clicks, args.fill, args.look_fill)
            xs += x
            ys += y
            print(f"  {lab.stem}: {len(x)} usable hits", flush=True)
        xs_a, ys_a = np.stack(xs), np.array(ys, np.int64)
        print(f"training on {len(xs_a)} hits ({device})")
        net = train(xs_a, ys_a, args, device)
        net.save(args.save)
        print(f"saved {args.save}")
    picture = picture_scores(args.picture, device) if args.picture else None
    test(net, device, args.outputs, args.fill, args.any_count, args.look_fill, args.detect,
         args.cutoff, picture)  # fmt: skip


if __name__ == "__main__":
    main()
