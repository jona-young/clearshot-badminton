"""Every hit of a match, its rally, and which player hit it, from phase0's output and the video.

The same steps as the bench count (bench/hit_who.py with bench/player_names.py), with nothing
taken from labels:
  1. hits       a panel of hit detectors (scores averaged) finds each hit and its side of the
                net; hits where the live/dead detector says play is dead are dropped
  2. rallies    each stretch the live/dead detector calls live, holding at least one hit, is a
                rally; its first hit is the serve, and that hit's side is the serving side.
                A rally then carries on through hits the live/dead detector dropped while each
                comes within RALLY_PAUSE_S of the hit before (its score can dip mid-rally),
                keeping only those where the live score reaches CARRY_MIN_LIVE
  3. players    the follower (clearshot.follow) numbers the players; pictures of each are cut
                from the video; the look model learns the match and links the rallies; the
                serve rules name partners (clearshot.serve_rules); then each rally is cut
                into stretches where partners stay apart (clearshot.stretches), and each
                team's stretches are sorted by clothes colours (clearshot.clues)
  4. who hit    the which-of-2 model picks the hitter among the hitting side's players
                (clearshot.hit_detect.who); their name is the one their stretch gives them, or,
                where no stretch holds them, the closer by clothes colours of their
                team's two names, else the closer by look

Names are 1-4, the same for one person all match; the code doesn't know who they are.
`rallies` can be given instead of step 2 (the bench feeds the labelled rallies to compare).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from clearshot import stretches
from clearshot.clues import Clues, keep_refs, name_by_clues, persons
from clearshot.court import CourtPlane
from clearshot.follow import follow, rally_sides, serve_fronts
from clearshot.hit_detect.features import STEP_HZ, features, peaks
from clearshot.live_dead.run import live_per_frame
from clearshot.phase0.pose import iou_matrix
from clearshot.physics.calibrate import calibrate_court
from clearshot.serve_rules import apply_rules
from clearshot.shot_finder import LIVE_AFTER_S, LIVE_BEFORE_S, LIVE_CUTOFF
from clearshot.weights import weights_dir

# trained on dots from the shuttle picker retrained on 64 clicked stretches (BR01-08), with the dot flag
# "seen by the tracker or made up" working
HIT_DETECTORS = [f"hit_pick64_s{s}.pt" for s in range(5)]
HIT_CUTOFF = 0.4  # the panel's averaged hit score must reach this
MIN_GAP_S = 0.25  # hits are never closer than ~0.28 s
# A rally carries on while the next hit comes within this long. Labelled BR01-13 (3,383 gaps
# between hits): longest 2.03 s, 99% under 1.7 s. On BR09-13 the live/dead detector's dips
# split rallies (the next hit then counted as a serve); carrying on: names right 1,079 -> 1,112
# of 1,366, fake serves 115 -> 49, fake hits 136 -> 187 (mostly knocks right after a rally).
RALLY_PAUSE_S = 2.2
# A hit carried that way stays only if the live score near it (as in_live_play) reaches this.
# Most carried fakes (knocks after a rally) sit at ~0. BR09-12, right / (labelled + fake):
# 1,016 / (1,172 + 126) = 78.3% -> 1,010 / (1,172 + 92) = 79.9% (7 real hits lost, all BR11).
CARRY_MIN_LIVE = 0.02
WHO_MODEL = "hit_who.pt"
LOOK_MODEL = "look_far.pt"  # learns the match, links rallies (bench/look_model.py --far)
STRETCH_LOOK_MODEL = "look_hit_nr.pt"  # follows partners across crossings; fills in jumpers
MODEL_INFO = [
    {"name": f"Clearshot {what}", "weights": w, "license": "own"}
    for what, w in [
        *(("hit detector", w) for w in HIT_DETECTORS),
        ("which-of-2 hitter model", WHO_MODEL),
        ("look model", LOOK_MODEL),
        ("look model (hitters)", STRETCH_LOOK_MODEL),
    ]
]
CROP_H, CROP_W = 96, 48  # player pictures (bench/look_crops.py)
CROPS_PER_S = 3.0  # pictures a second per player, for learning the match
DENSE_PER_S = 12.0  # for following partners across crossings
ALONE_IOU = 0.05  # a picture is cut only when the box overlaps nobody else's
SERVE_REACH_S = 0.25  # pictures this close to a serve vote on the names
HIT_POSES = 2  # body-point frames either side of a hit to take pictures of the hitter


@dataclass
class Hit:
    frame: int
    near: bool  # hitter on the near side of the net
    rally: int  # index into the rallies
    player: int | None = None  # name 1-4, None if no player could be picked
    number: int | None = None  # the follower's number of the picked player
    foot_m: list[float] | None = None  # the picked player's feet (court m) at the hit
    box: tuple[int, list] | None = None  # the picked player's (body-point frame, box) at the hit


@dataclass
class Rally:
    serve_frame: int
    end_frame: int
    serve_near: bool | None
    hits: list[Hit] = field(default_factory=list)


# ---- 1. hits -------------------------------------------------------------------------------


def panel_hits(doc: dict, device: str) -> list[tuple[int, bool]]:
    """(frame, hitter on the near side) of every hit the panel finds, live or dead."""
    from clearshot.hit_detect.model import HitNet

    x, steps = features(doc)
    outs = [HitNet.load(weights_dir() / w, device).predict(x, device) for w in HIT_DETECTORS]
    p_hit, p_near = (np.mean([o[k] for o in outs], 0) for k in range(2))
    hits = []
    for f in peaks(p_hit, steps, HIT_CUTOFF, max(1, round(MIN_GAP_S * STEP_HZ))):
        k = int(np.argmin(np.abs(steps - f)))
        hits.append((f, bool(p_near[k] >= 0.5)))
    return hits


def in_live_play(
    doc: dict, live: np.ndarray | None, hits: list[tuple[int, bool]], cutoff: float = LIVE_CUTOFF
) -> list[tuple[int, bool]]:
    """The hits where the live score reaches `cutoff` (all of them without the detector)."""
    if live is None:
        return hits
    fps = doc["video"]["fps"]
    frames = np.asarray(doc["shuttle"]["frame"])
    a, b = round(LIVE_BEFORE_S * fps), round(LIVE_AFTER_S * fps)
    keep = []
    for f, near in hits:
        m = (frames >= f - a) & (frames <= f + b)
        if live[m].max(initial=0.0) >= cutoff:
            keep.append((f, near))
    return keep


# ---- 2. rallies ----------------------------------------------------------------------------


def live_stretches(doc: dict, live: np.ndarray) -> list[tuple[int, int]]:
    """(first frame, last frame) of each run of frames the live/dead detector calls live."""
    frames = np.asarray(doc["shuttle"]["frame"])
    on = (live >= LIVE_CUTOFF).astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
    return [
        (int(frames[s]), int(frames[e - 1])) for s, e in zip(edges[::2], edges[1::2], strict=True)
    ]


def find_hits(doc: dict, live: np.ndarray | None, device: str) -> list[tuple[int, bool]]:
    """(frame, hitter on the near side) of every hit the panel finds in live play."""
    return in_live_play(doc, live, panel_hits(doc, device))


def carry_on(rallies: list[Rally], hits: list[tuple[int, bool]], fps: float) -> list[Rally]:
    """Rallies carried on through every hit in `hits` (the panel's, live or dead) that comes
    within RALLY_PAUSE_S of the hit before, from each rally's first hit on. Rallies that end up
    joined by such hits become one; its serve stays the first rally's. A longer pause inside a
    rally splits it there. Hits before a rally's first hit are not added (a serve the detector
    missed stays missed)."""
    ends = {h.frame: r.end_frame for r in rallies for h in r.hits}
    gap = RALLY_PAUSE_S * fps
    runs: list[list[tuple[int, bool]]] = []
    side = dict(hits) | {h.frame: h.near for r in rallies for h in r.hits}  # one entry a frame
    for f, near in sorted(side.items()):
        if runs and f - runs[-1][-1][0] <= gap:
            runs[-1].append((f, near))
        elif f in ends:
            runs.append([(f, near)])
        # else: dead time, no rally to carry on
    out: list[Rally] = []
    for run in runs:
        end = max([run[-1][0]] + [ends[f] for f, _ in run if f in ends])
        r = Rally(run[0][0], end, run[0][1])
        r.hits = [Hit(f, near, len(out)) for f, near in run]
        out.append(r)
    return out


def keep_heard(rallies: list[Rally], heard: set[int]) -> list[Rally]:
    """Each rally without the hits whose frame is not in `heard` (the hits where the live score
    reaches CARRY_MIN_LIVE). A rally's first hit always stays; its end frame doesn't change."""
    for r in rallies:
        r.hits = [h for k, h in enumerate(r.hits) if k == 0 or h.frame in heard]
    return rallies


def rallies_from_live(doc: dict, live: np.ndarray, hits: list[tuple[int, bool]]) -> list[Rally]:
    """Each live stretch with at least one hit is a rally. A hit belongs to the stretch that
    holds it, else to the one starting soonest after it (within LIVE_AFTER_S: a serve just
    before the detector turns live), else the one ending last before it (within LIVE_BEFORE_S).
    The first hit is the serve; the rally ends where the stretch ends (or at its last hit)."""
    fps = doc["video"]["fps"]
    st = live_stretches(doc, live)
    by: dict[int, list[tuple[int, bool]]] = {}
    for f, near in hits:
        k = next((k for k, (a, b) in enumerate(st) if a <= f <= b), None)
        if k is None:
            after = [k for k, (a, _) in enumerate(st) if 0 < a - f <= LIVE_AFTER_S * fps]
            before = [k for k, (_, b) in enumerate(st) if 0 < f - b <= LIVE_BEFORE_S * fps]
            k = after[0] if after else (before[-1] if before else None)
        if k is not None:
            by.setdefault(k, []).append((f, near))
    out = []
    for k in sorted(by):
        hs = sorted(by[k])
        out.append(Rally(hs[0][0], max(st[k][1], hs[-1][0]), hs[0][1]))
        out[-1].hits = [Hit(f, near, len(out) - 1) for f, near in hs]
    return out


# ---- 3. players ----------------------------------------------------------------------------


def cut_pictures(
    video: Path, doc: dict, tracks, rallies: list[tuple[int, int]], per_s: list[float]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per rate in per_s: (pictures, meta rows: rally, player number, frame) of each followed
    player inside each rally, about that many a second, only when their box overlaps nobody
    else's (as bench/look_crops.py). One pass through the video for all rates."""
    poses, fps = doc["poses"], doc["video"]["fps"]
    want: list[dict[int, list]] = []
    for rate in per_s:
        step = max(1, round(fps / doc["pose_stride"] / rate))
        w: dict[int, list] = {}
        for r_i, (a, b) in enumerate(rallies):
            for i in [i for i, p in enumerate(poses) if a <= p["frame"] <= b][::step]:
                people = poses[i]["people"]
                boxes = np.array([q["box"] for q in people], float).reshape(-1, 4)
                overlap = iou_matrix(boxes, boxes) - np.eye(len(boxes))
                for j, k in tracks[i].items():
                    if overlap[j].max(initial=0.0) < ALONE_IOU:
                        w.setdefault(poses[i]["frame"], []).append((j, r_i, k))
        want.append(w)
    by_frame = {p["frame"]: p for p in poses}
    out: list[tuple[list, list]] = [([], []) for _ in per_s]
    cap = cv2.VideoCapture(str(video))
    f, last = 0, max((max(w, default=-1) for w in want), default=-1)
    while f <= last:
        if any(f in w for w in want):
            ok, img = cap.read()
            if not ok:
                break
            H, W = img.shape[:2]
            for w, (crops, meta) in zip(want, out, strict=True):
                for j, r_i, k in w.get(f, []):
                    pic = _crop(img, by_frame[f]["people"][j]["box"], H, W)
                    if pic is not None:
                        crops.append(pic)
                        meta.append((r_i, k, f))
        elif not cap.grab():
            break
        f += 1
    cap.release()
    return [
        (
            np.array(c, np.uint8).reshape(-1, CROP_H, CROP_W, 3),
            np.array(m, int).reshape(-1, 3),
        )
        for c, m in out
    ]


def _crop(img: np.ndarray, box, H: int, W: int) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    x1, y1 = max(int(x1), 0), max(int(y1), 0)
    x2, y2 = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    return cv2.resize(img[y1:y2, x1:x2], (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)


class Look:
    """look(frame, box) -> fingerprint (length 1) of that box in the video (for fill_by_look)."""

    def __init__(self, video: Path, net, device: str) -> None:
        self.cap = cv2.VideoCapture(str(video))
        self.net, self.device = net, device
        self.frames: dict[int, np.ndarray] = {}
        self.memo: dict[tuple, np.ndarray] = {}

    def image(self, frame: int) -> np.ndarray:
        if frame not in self.frames:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            self.frames[frame] = self.cap.read()[1]
        return self.frames[frame]

    def __call__(self, frame: int, box) -> np.ndarray:
        key = (frame, *np.round(box).astype(int))
        if key not in self.memo:
            img = self.image(frame)
            H, W = img.shape[:2]
            x1, y1, x2, y2 = box
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
            pic = cv2.resize(img[y1 : max(y2, y1 + 1), x1 : max(x2, x1 + 1)], (CROP_W, CROP_H))
            v = self.net.fingerprints(pic[None], self.device)[0]
            self.memo[key] = v / max(float(np.linalg.norm(v)), 1e-9)
        return self.memo[key]


def hitter_foot(poses, tracks, pf, number: int, f: int) -> list[float] | None:
    """Where the picked hitter stands (court m, x and y) on the body-point frame nearest f, or
    just around it; None if they aren't on any of those frames."""
    i0 = int(np.argmin(np.abs(pf - f)))
    for d in sorted(range(-3, 4), key=abs):
        i = i0 + d
        if 0 <= i < len(poses):
            j = next((j for j, k in tracks[i].items() if k == number), None)
            if j is not None and poses[i]["people"][j].get("foot_m"):
                return [float(v) for v in poses[i]["people"][j]["foot_m"][:2]]
    return None


def hitter_boxes(poses, tracks, pf, number: int, f: int) -> list[tuple[int, list]]:
    """(frame, box) of the picked hitter around frame f: their box on the body-point frame
    nearest f (or just around it), then the boxes overlapping it most on the frames either
    side (by box, not by number, which can swap mid-rally). As bench/hit_who.py."""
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


# ---- all together --------------------------------------------------------------------------


def hit_names(
    doc: dict,
    video: Path,
    uneven: bool = False,
    rallies: list[tuple[int, int]] | None = None,
    rule_serve_near: list[bool] | None = None,
    device: str | None = None,
) -> list[Rally]:
    """Rallies with their hits and who hit each (names 1-4).

    uneven: the video starts mid-game with one team on an odd score and the other on an even
      one (the app asks for the starting score; default as 0-0).
    rallies / rule_serve_near: (serve frame, end frame) per rally and the serving side the
      serve rules use, to use instead of finding them (the bench compares with its labels).
      With rallies given, hits outside them (from 0.5 s before the serve) are dropped, and the
      serving side the stretches use is the side of the hit found at the serve, as on the bench."""
    import torch

    from clearshot.hit_detect.who import (
        WhoNet,
        candidates,
        fill_at_hit,
        fill_by_look,
        pair_inputs,
    )
    from clearshot.look_model import LookNet, cosine, learn_match, rally_fingerprints

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True  # same names every run (as bench/hit_who.py)
    torch.backends.cudnn.benchmark = False
    poses, fps = doc["poses"], doc["video"]["fps"]
    pf = np.array([p["frame"] for p in poses])

    # 1-2. hits and rallies
    live = live_per_frame(doc)
    every = panel_hits(doc, device)
    hits = in_live_play(doc, live, every)
    if rallies is None:
        if live is None:
            raise SystemExit("rallies need the live/dead detector (weights/live_dead.pt)")
        out = carry_on(rallies_from_live(doc, live, hits), every, fps)
        out = keep_heard(out, {f for f, _ in in_live_play(doc, live, every, CARRY_MIN_LIVE)})
    else:
        lead = round(0.5 * fps)
        ends = np.array([e for _, e in rallies])
        out = [Rally(s, e, None) for s, e in rallies]
        for f, near in hits:
            r = min(int(np.searchsorted(ends, f)), len(ends) - 1)
            if rallies[r][0] - lead <= f <= rallies[r][1]:
                out[r].hits.append(Hit(f, near, r))
        for r_ in out:
            at = [h for h in r_.hits if abs(h.frame - r_.serve_frame) <= 0.14 * fps]
            r_.serve_near = at[0].near if at else None
    spans = [(r.serve_frame, r.end_frame) for r in out]
    if not out:
        return out

    # 3. players
    tracks = follow(poses, fps)
    sides = rally_sides(poses, tracks, spans)
    (crops, meta), (dense, dmeta) = cut_pictures(
        video, doc, tracks, spans, [CROPS_PER_S, DENSE_PER_S]
    )
    learned, linked = learn_match(
        LookNet.load(weights_dir() / LOOK_MODEL, device), crops, meta, len(out), device, sides
    )
    fp = learned.fingerprints(crops, device)
    looks = rally_fingerprints(fp, meta, len(out))
    detected_near = [r.serve_near for r in out]
    rule_near = rule_serve_near or [bool(n) for n in detected_near]
    fronts = serve_fronts(poses, tracks, [s for s, _ in spans], fps)
    team_of = {k: int(v) for k, v in sides[0].items()}
    named = apply_rules(linked, fronts, rule_near, team_of, looks, cosine, uneven=uneven)
    stretch_net = LookNet.load(weights_dir() / STRETCH_LOOK_MODEL, device)
    sts = stretches.cut(poses, tracks, spans, sides)
    cam, _ = calibrate_court(
        CourtPlane.from_dict(doc["court"]), doc["video"]["width"], doc["video"]["height"]
    )
    clues = Clues(poses, tracks, sts, video, cam)
    person, first_name = persons(sts, clues, named)
    stretches.name_persons(
        sts, person, first_name, poses, stretch_net.fingerprints(dense, device), dmeta, named,
        [s for s, _ in spans], SERVE_REACH_S * fps, detected_near,
    )  # fmt: skip
    keep_refs(sts, clues)
    by_name: dict[int, list] = {}
    for c_, (r, k, _) in enumerate(meta):
        g = named[r].get(int(k))
        if g is not None:
            by_name.setdefault(g, []).append(fp[c_])
    name_looks = {g: np.mean(v, axis=0) for g, v in by_name.items()}

    # 4. who hit
    who = WhoNet.load(weights_dir() / WHO_MODEL, device).eval()
    look = Look(video, stretch_net, device)
    for r_ in out:
        for h in r_.hits:
            t = fill_at_hit(poses, tracks, h.frame, h.near, fps)
            t = fill_by_look(poses, t, h.frame, h.near, fps, look)
            cands = candidates(poses, t, h.frame, h.near, None)
            if not cands:
                continue
            pair = pair_inputs(doc, t, cands, h.frame, pf)
            with torch.no_grad():
                k = int(who(torch.from_numpy(pair[None]).to(device))[0].argmax())
            h.number = cands[k]
            h.foot_m = hitter_foot(poses, t, pf, h.number, h.frame)
            h.box = (hitter_boxes(poses, t, pf, h.number, h.frame) or [None])[0]
            h.player = stretches.name_at(sts, poses, h.rally, h.number, h.frame)
            if h.player is None:  # no stretch holds them: their team's name closer by clues
                g = named[h.rally].get(h.number)
                team = next((t for t in first_name if g in t), set())
                h.player = name_by_clues(clues, team, h.number, h.frame, fps)
            if h.player is None:  # no clean frames: the closer of their team's names by look
                team = {named[h.rally].get(int(c)) for c in cands} - {None}
                options = (
                    [g for g in team if g in name_looks] if len(team) == 2 else list(name_looks)
                )
                pics = []
                for f, b in hitter_boxes(poses, t, pf, h.number, h.frame):
                    img = look.image(f)
                    pic = _crop(img, b, *img.shape[:2])
                    if pic is not None:
                        pics.append(pic)
                if pics and options:
                    v = learned.fingerprints(np.array(pics), device).mean(0)
                    h.player = min(options, key=lambda g: cosine(v, name_looks[g]))
    return out
