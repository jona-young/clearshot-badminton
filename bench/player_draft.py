"""Turn phase0's broken-up player tracks into one draft track per player, with id and team set.

phase0's tracker (greedy IoU) starts a new id whenever it loses someone, so a 1-minute doubles
clip has 30-50 fragments. Here each fragment is put on a side of the net (team A = near side at
the start, from the court-frame foot position) and then, within a side, given to one of the
1 (singles) or 2 (doubles) players on that side by clothing colour plus where the slot's player
was last seen. Fragments that overlap in time must be different people, which seeds the two
colour models. Anything ambiguous is reported as a frame to check, not guessed silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MIN_SAMPLES = 3  # shorter fragments are usually noise (a passer-by, a half-detected player)
UNSURE_MARGIN = 0.08  # cost gap below which a p1/p2 choice is reported as unsure
MAX_SPEED_MS = 5.0  # players rarely cover more than this, for the position-continuity term
COURT_HALF_W, COURT_HALF_L = 6.1 / 2, 13.4 / 2  # metres, doubles lines (pipeline court.py)


@dataclass
class Fragment:
    tid: int
    frames: list[int] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    feet: list[list[float]] = field(default_factory=list)
    hist: np.ndarray | None = None

    @property
    def span(self) -> tuple[int, int]:
        return self.frames[0], self.frames[-1]


@dataclass
class Slot:
    pid: str
    team: str
    frags: list[Fragment] = field(default_factory=list)
    hist: np.ndarray | None = None
    weight: int = 0

    def boxes(self) -> dict[int, list[float]]:
        return {f: b for fr in self.frags for f, b in zip(fr.frames, fr.boxes, strict=True)}

    def add(self, fr: Fragment) -> None:
        n = len(fr.frames)
        self.hist = (
            fr.hist
            if self.hist is None
            else (self.hist * self.weight + fr.hist * n) / (self.weight + n)
        )
        self.weight += n
        self.frags.append(fr)

    def nearest_foot(self, frame: int) -> tuple[int, list[float]] | None:
        best = None
        for fr in self.frags:
            for f, p in zip(fr.frames, fr.feet, strict=True):
                if best is None or abs(f - frame) < abs(best[0] - frame):
                    best = (f, p)
        return best


def clothes_hist(img: np.ndarray, box: list[float]) -> np.ndarray | None:
    """HSV colour histogram of the torso and shorts (middle of the box), normalised."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    xa, xb = int(x1 + 0.25 * w), int(x2 - 0.25 * w)
    ya, yb = int(y1 + 0.15 * h), int(y1 + 0.75 * h)
    xa, ya = max(xa, 0), max(ya, 0)
    crop = img[ya:yb, xa:xb]
    if crop.size < 30:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
    return (hist / max(hist.sum(), 1)).astype(np.float32)


def is_player(fr: Fragment) -> bool:
    """Players stand inside the court lines and move; line judges and umpires sit beside the
    court and stay still (phase0's on_court test allows 1.5 m outside the lines)."""
    feet = np.array(fr.feet)
    mx, my = np.median(feet, axis=0)
    if abs(mx) > COURT_HALF_W + 0.6 or abs(my) > COURT_HALF_L + 1.2:
        return False
    still = float(np.linalg.norm(feet.std(axis=0))) < 0.15
    return not (still and len(fr.frames) >= 40)


def load_fragments(doc: dict, video: Path) -> list[Fragment]:
    frags: dict[int, Fragment] = {}
    by_frame: dict[int, list[tuple[Fragment, int]]] = {}
    for sample in doc["poses"]:
        f = sample["frame"]
        for p in sample["people"]:
            if not p.get("on_court") or p.get("id") is None or "foot_m" not in p:
                continue
            fr = frags.setdefault(p["id"], Fragment(p["id"]))
            fr.frames.append(f)
            fr.boxes.append(p["box"])
            fr.feet.append(p["foot_m"])
            by_frame.setdefault(f, []).append((fr, len(fr.frames) - 1))
    keep = {fr.tid for fr in frags.values() if len(fr.frames) >= MIN_SAMPLES and is_player(fr)}

    # One pass over the video for clothing colour on the sampled frames.
    hists: dict[int, list[np.ndarray]] = {t: [] for t in keep}
    cap = cv2.VideoCapture(str(video))
    want = sorted(f for f, lst in by_frame.items() if any(fr.tid in keep for fr, _ in lst))
    i = 0
    for f in want:
        while i < f:
            cap.grab()
            i += 1
        ok, img = cap.read()
        i += 1
        if not ok:
            break
        for fr, k in by_frame[f]:
            if fr.tid in keep and (h := clothes_hist(img, fr.boxes[k])) is not None:
                hists[fr.tid].append(h)
    cap.release()

    out = []
    for t in keep:
        fr = frags[t]
        if hists[t]:
            fr.hist = np.mean(hists[t], axis=0).astype(np.float32)
            out.append(fr)
    return out


def colour_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def place_cost(slot: Slot, fr: Fragment, fps: float) -> float:
    cost = colour_dist(slot.hist, fr.hist)
    for f, p in ((fr.frames[0], fr.feet[0]), (fr.frames[-1], fr.feet[-1])):
        near = slot.nearest_foot(f)
        if near is None:
            continue
        dt = abs(near[0] - f) / fps
        d = float(np.hypot(p[0] - near[1][0], p[1] - near[1][1]))
        cost += 0.15 * min(d / (MAX_SPEED_MS * dt + 0.5), 3.0)
    return cost


def overlap(slot: Slot, fr: Fragment) -> tuple[list[int], str]:
    """Frames where the fragment and the slot both have a box, and what that means: "none",
    "same" (the tracker gave one person two ids, boxes on top of each other) or "different"."""
    boxes = slot.boxes()
    clash = [f for f in fr.frames if f in boxes]
    if not clash:
        return clash, "none"
    if len(clash) == 1:
        return clash, "same"
    mine = dict(zip(fr.frames, fr.boxes, strict=True))
    same = np.mean([iou(boxes[f], mine[f]) for f in clash]) > 0.4
    return clash, "same" if same else "different"


def assign_side(frags: list[Fragment], slots: list[Slot], fps: float, checks: list) -> None:
    frags = sorted(frags, key=lambda fr: -len(fr.frames))
    if not frags:
        return
    slots[0].add(frags[0])
    rest = frags[1:]
    if len(slots) == 2:
        # The longest fragment overlapping the first one in time is certainly the partner.
        partner = next((fr for fr in rest if overlap(slots[0], fr)[1] == "different"), None)
        if partner is not None:
            slots[1].add(partner)
            rest = [fr for fr in rest if fr is not partner]
    for fr in rest:
        free = []
        for s in slots:
            clash, kind = overlap(s, fr)
            # A brief overlap with someone else (a passer-by, a tracker glitch) only trims frames.
            brief = len(clash) <= min(20, max(3, 0.15 * len(fr.frames)))
            if kind != "different" or brief:
                free.append((s, clash))
        if not free:
            a, b = fr.span
            checks.append((a, f"extra person on court, frames {a}-{b}, left out"))
            continue
        empty = [s for s, _ in free if s.hist is None]
        if empty:
            s, clash = empty[0], []
        elif len(free) == 1:
            s, clash = free[0]
        else:
            costs = sorted((place_cost(s, fr, fps), i) for i, (s, _) in enumerate(free))
            s, clash = free[costs[0][1]]
            if costs[1][0] - costs[0][0] < UNSURE_MARGIN:
                checks.append((fr.frames[0], "unsure which partner this is"))
        if clash:  # same person under two tracker ids for a while: keep the slot's boxes
            keep = [k for k, f in enumerate(fr.frames) if f not in set(clash)]
            fr.frames = [fr.frames[k] for k in keep]
            fr.boxes = [fr.boxes[k] for k in keep]
            fr.feet = [fr.feet[k] for k in keep]
            if not fr.frames:
                continue
        s.add(fr)


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def draft_players(doc: dict, video: Path) -> tuple[list[dict], list[tuple[int, str]], str]:
    """Return (tracks, checks, format). Each track: {id, team, samples: [(frame, box), ...]}."""
    fps = doc["video"]["fps"]
    frags = load_fragments(doc, video)
    on_court = [sum(1 for p in s["people"] if p.get("on_court")) for s in doc["poses"]]
    doubles = float(np.median(on_court)) > 2.5 if on_court else True
    fmt = "doubles" if doubles else "singles"

    near = [fr for fr in frags if np.median([p[1] for p in fr.feet]) < 0]
    far = [fr for fr in frags if np.median([p[1] for p in fr.feet]) >= 0]
    if doubles:
        sides = [
            (near, [Slot("p1", "A"), Slot("p2", "A")]),
            (far, [Slot("p3", "B"), Slot("p4", "B")]),
        ]
    else:
        sides = [(near, [Slot("p1", "A")]), (far, [Slot("p2", "B")])]

    checks: list[tuple[int, str]] = []
    tracks = []
    for side_frags, slots in sides:
        assign_side(side_frags, slots, fps, checks)
        for s in slots:
            samples = sorted(
                (f, b) for fr in s.frags for f, b in zip(fr.frames, fr.boxes, strict=True)
            )
            tracks.append({"id": s.pid, "team": s.team, "samples": samples})
        if len(slots) == 2:  # partners overlapping on screen: the likeliest place for a swap
            a = dict(tracks[-2]["samples"])
            b = dict(tracks[-1]["samples"])
            for f in sorted(a.keys() & b.keys()):
                if iou(a[f], b[f]) > 0.05:
                    checks.append(
                        (f, f"{slots[0].pid} and {slots[1].pid} overlap: check for a swap")
                    )

    checks.sort()
    merged: list[tuple[int, str]] = []
    last_seen: dict[str, int] = {}
    for f, why in checks:  # one entry per incident, not per sampled frame
        if f - last_seen.get(why, -999) > 30:
            merged.append((f, why))
        last_seen[why] = f
    return tracks, merged, fmt
