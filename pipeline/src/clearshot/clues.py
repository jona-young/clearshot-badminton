"""Tell a team's two partners apart by their look, all of a match's stretches at once.

The follower (clearshot.follow) can give two partners each other's number when they cross.
clearshot.stretches cuts each rally into stretches where the partners stay apart, so inside a
stretch each number is one person. This module says which person, from four clues (SORT):
  shirt colour   median colour of the shirt (Lab colour: lightness and two colour axes)
  shorts colour  median colour of the shorts
  legs groups    share of the lower legs' pixels (socks, calf sleeves) in each of 16 colour
                 groups (clearshot.looks)
  head groups    the same for the head (hair, headband, skin)
Each clue is divided by how much it wobbles inside one stretch, so the clues weigh alike.
Chosen on the bench clips and BR09-13 (2026-11-29): height alone told partners apart less often,
and shoe colour, shirt and leg patterns, racket hand added nothing.

For each team and side of the net, all stretches are sorted into two piles at once (person 0,
person 1): the split where each stretch's two players are closest to their pile's average.
The near-side piles are joined to the far-side piles by height and shorts lightness (JOIN),
which change least with distance; height doesn't sort. Stretches without enough clues copy
the order of the nearest stretch already ordered in the same rally and side (the follower's
numbers carry over). The serves then name the persons (stretches.name_persons).

Where no stretch holds a hitter, name_by_clues compares the hitter's clues within 1 s of the
hit (frames where their box touches nobody's) with each of their team's names' average clues.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from clearshot.looks import _bins
from clearshot.phase0.pose import iou_matrix

CONF = 0.3  # body points at least this sure are used
# clues that sort the stretches: "<part> colour" (average Lab colour), "<part> groups" (share of
# pixels in each of 16 colour groups, clearshot.looks), "<part> pattern" (spread of lightness:
# plain or printed), parts shirt / shorts / legs / head; and "height"
SORT = ("shirt colour", "shorts colour", "legs groups", "head groups")
JOIN = ("shorts colour", "height")  # shorts lightness and height join near piles to far piles
EVERY = 2  # body-point frames: every 2nd frame of a stretch is read
MIN_VALUES = 3  # values of each clue a player needs in a stretch
MIN_WOBBLE = 6  # values a stretch needs to measure the wobble
FALLBACK_S = 1.0  # name_by_clues reads this far either side of the hit
CLEAN_IOU = 0.05  # a picture is clean when the box overlaps nobody's less than this


def patches(img: np.ndarray, kpts, box) -> dict[str, np.ndarray]:
    """Pixels (BGR rows) of the shirt, shorts, lower legs and head, cut by body points; missing
    parts left out."""
    kp = np.asarray(kpts, float)
    ok = kp[:, 2] >= CONF
    x1, _, x2, _ = box
    H, W = img.shape[:2]

    def mid(ids):
        ids = [i for i in ids if ok[i]]
        return kp[ids, :2].mean(0) if ids else None

    def rect(a, b, c, d):
        a, c = sorted((int(a), int(c)))
        b, d = sorted((int(b), int(d)))
        return img[max(b, 0) : min(d, H), max(a, 0) : min(c, W)].reshape(-1, 3)

    sh, hp, kn = mid((5, 6)), mid((11, 12)), mid((13, 14))
    face = mid((0, 1, 2, 3, 4))
    w = max(abs(kp[5, 0] - kp[6, 0]) if ok[[5, 6]].all() else (x2 - x1) * 0.3, 4.0)
    out = {}
    if sh is not None and hp is not None:
        d = hp[1] - sh[1]
        cx = (sh[0] + hp[0]) / 2
        out["shirt"] = rect(cx - 0.35 * w, sh[1] + 0.15 * d, cx + 0.35 * w, hp[1] - 0.1 * d)
    if hp is not None and kn is not None:
        d = kn[1] - hp[1]
        out["shorts"] = rect(hp[0] - 0.4 * w, hp[1], hp[0] + 0.4 * w, hp[1] + 0.5 * d)
    legs = [
        rect(min(kp[k, 0], kp[a, 0]) - 0.12 * w, kp[k, 1],
             max(kp[k, 0], kp[a, 0]) + 0.12 * w, kp[a, 1])
        for k, a in ((13, 15), (14, 16)) if ok[k] and ok[a]
    ]  # fmt: skip
    if legs:
        out["legs"] = np.concatenate(legs)
    if face is not None:
        out["head"] = rect(
            face[0] - 0.35 * w, face[1] - 0.6 * w, face[0] + 0.35 * w, face[1] + 0.25 * w
        )
    return {k: v for k, v in out.items() if len(v) >= 20}


def lab(px: np.ndarray) -> np.ndarray:
    """BGR pixel rows -> Lab colour rows."""
    img = px.reshape(-1, 1, 3).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)


def nose_height(cam, foot_m, nose_px) -> float:
    """Metres above the court of the nose, standing on the court at foot_m."""
    a, b = cam.project(np.array([[*foot_m, 0.0], [*foot_m, 2.0]]))
    d = b - a
    return float(2.0 * np.dot(np.asarray(nose_px) - a, d) / np.dot(d, d))


def _needed() -> tuple[str, ...]:
    return tuple(dict.fromkeys(SORT + JOIN))


def _add(d: dict, img, q, cam) -> None:
    """One person q's clue values in one frame, added to d {clue: [values]}."""
    kp = np.asarray(q["kpts"])
    if "height" in d and kp[0, 2] >= CONF and kp[[15, 16], 2].min() >= CONF:
        d["height"].append(np.array([nose_height(cam, q["foot_m"], kp[0, :2])]))
    for part, px in patches(img, q["kpts"], q["box"]).items():
        if f"{part} colour" in d or f"{part} pattern" in d:
            L = lab(px)
            if f"{part} colour" in d:
                d[f"{part} colour"].append(L.mean(0))
            if f"{part} pattern" in d:
                d[f"{part} pattern"].append(np.array([L[:, 0].std()]))
        if f"{part} groups" in d:
            g = _bins(px)
            if g is not None:
                d[f"{part} groups"].append(g)


class Clues:
    """Each (stretch, number)'s clues, read from the video once."""

    def __init__(self, poses, tracks, stretches, video: Path, cam) -> None:
        self.poses, self.tracks, self.video, self.cam = poses, tracks, video, cam
        self.pf = np.array([int(p["frame"]) for p in poses])
        want: dict[int, list] = {}  # frame -> (stretch, number, pose index, person index)
        for n, st in enumerate(stretches):
            for i in range(st.a, st.b + 1, EVERY):
                for j, k in tracks[i].items():
                    if k in st.numbers:
                        want.setdefault(int(self.pf[i]), []).append((n, k, i, j))
        vals: dict[tuple[int, int], dict] = {}
        cap = cv2.VideoCapture(str(video))
        f, last = 0, max(want, default=-1)
        while f <= last:
            if f in want:
                ok, img = cap.read()
                if not ok:
                    break
                for n, k, i, j in want[f]:
                    q = poses[i]["people"][j]
                    if q.get("kpts") is None or q.get("foot_m") is None:
                        continue
                    _add(vals.setdefault((n, k), {c: [] for c in _needed()}), img, q, cam)
            elif not cap.grab():
                break
            f += 1
        cap.release()
        self.wobble = {
            c: float(np.median([
                np.median(np.linalg.norm(np.array(v[c]) - np.mean(v[c], 0), axis=1))
                for v in vals.values() if len(v[c]) >= MIN_WOBBLE
            ]))
            for c in _needed()
        }  # fmt: skip
        med = {
            key: {c: np.median(v[c], 0) / self.wobble[c] for c in v if len(v[c]) >= MIN_VALUES}
            for key, v in vals.items()
        }
        self.vec = {  # (stretch, number) -> the SORT clues side by side
            key: np.concatenate([m[c] for c in SORT])
            for key, m in med.items() if all(c in m for c in SORT)
        }  # fmt: skip
        self.join = {  # (stretch, number) -> shorts lightness, height
            key: np.array([m["shorts colour"][0], m["height"][0]])
            for key, m in med.items() if all(c in m for c in JOIN)
        }  # fmt: skip
        self.refs: dict[tuple[int, bool], np.ndarray] = {}

    def at_hit(self, number: int, f: int, fps: float) -> tuple[dict | None, bool | None]:
        """Player `number`'s clues ({clue: value}, each divided by its wobble) over clean
        frames within FALLBACK_S of frame f, and whether they stand on the near side."""
        pf, tracks = self.pf, self.tracks
        idx = [i for i in np.flatnonzero(np.abs(pf - f) <= FALLBACK_S * fps)
               if number in tracks[i].values()]  # fmt: skip
        if not idx:
            return None, None
        d = {c: [] for c in SORT}
        ys = []
        want = {int(pf[i]): i for i in idx}
        cap = cv2.VideoCapture(str(self.video))
        fr = int(pf[idx[0]])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        while fr <= int(pf[idx[-1]]):
            ok, img = cap.read()
            if not ok:
                break
            if fr in want:
                i = want[fr]
                people = self.poses[i]["people"]
                j = next(j for j, k in tracks[i].items() if k == number)
                q = people[j]
                others = [o["box"] for jj, o in enumerate(people) if jj != j]
                clean = (
                    not others
                    or iou_matrix(np.array([q["box"]]), np.array(others)).max() < CLEAN_IOU
                )
                if clean and q.get("kpts") is not None and q.get("foot_m") is not None:
                    ys.append(q["foot_m"][1])
                    _add(d, img, q, self.cam)
            fr += 1
        cap.release()
        if not ys:
            return None, None
        return {c: np.median(v, 0) / self.wobble[c] for c, v in d.items() if v}, bool(
            np.median(ys) < 0
        )


def two_piles(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X: stretches x 2 numbers x clues. Which stretches to swap (True) so that each pile's
    players are closest to the pile's average, and the two piles' averages; every stretch
    is tried as the start."""
    best = None
    for s in range(len(X)):
        way = np.zeros(len(X), bool)
        c1, c2 = X[s, 0], X[s, 1]
        for it in range(50):
            keep = np.linalg.norm(X[:, 0] - c1, axis=1) + np.linalg.norm(X[:, 1] - c2, axis=1)
            swap = np.linalg.norm(X[:, 0] - c2, axis=1) + np.linalg.norm(X[:, 1] - c1, axis=1)
            new = swap < keep
            c1 = np.where(new[:, None], X[:, 1], X[:, 0]).mean(0)
            c2 = np.where(new[:, None], X[:, 0], X[:, 1]).mean(0)
            if it and (new == way).all():
                break
            way = new
        cost = np.minimum(keep, swap).sum()
        if best is None or cost < best[0]:
            best = (cost, way, c1, c2)
    return best[1], best[2], best[3]


def _gap(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.linalg.norm(x - y))


def _join_means(stretches, ns, person, clues: Clues):
    """Average shorts lightness and height of each pile's players (person 0, person 1)."""
    by = {0: [], 1: []}
    for n in ns:
        for k in stretches[n].numbers:
            if (n, k) in clues.join:
                by[person[n][k]].append(clues.join[n, k])
    if not by[0] or not by[1]:
        return None, None
    return np.mean(by[0], 0), np.mean(by[1], 0)


def persons(stretches, clues: Clues, pairings):
    """Each stretch's {number: person 0 or 1} for its team, and each team's first name (the
    one person 0 is before the serves vote). Teams come from the saved names (pairings)."""
    team_of: dict[int, frozenset] = {}
    first_name: dict[frozenset, int] = {}
    for n, st in enumerate(stretches):
        ga, gb = (pairings[st.rally].get(k) for k in st.numbers)
        if ga is None or gb is None:
            continue
        team = frozenset((ga, gb))
        team_of[n] = team
        first_name.setdefault(team, min(ga, gb))
    vec = clues.vec
    person: dict[int, dict[int, int]] = {}
    piles = {}
    for team in set(team_of.values()):
        for near in (True, False):
            ns = [n for n, t in team_of.items() if t == team and stretches[n].near == near
                  and all((n, k) in vec for k in stretches[n].numbers)]  # fmt: skip
            if len(ns) < 2:
                continue
            X = np.array([[vec[n, k] for k in stretches[n].numbers] for n in ns])
            way, c1, c2 = two_piles(X)
            for n, w in zip(ns, way, strict=True):
                a, b = stretches[n].numbers
                person[n] = {a: int(w), b: int(not w)}
            piles[team, near] = ns
    for team in set(team_of.values()):  # join near piles to far piles
        if (team, True) in piles and (team, False) in piles:
            (n1, n2), (f1, f2) = (
                _join_means(stretches, piles[team, s], person, clues) for s in (True, False)
            )
            fns = piles[team, False]
            if n1 is None or f1 is None:
                continue
            if _gap(n1, f2) + _gap(n2, f1) < _gap(n1, f1) + _gap(n2, f2):
                for n in fns:
                    person[n] = {k: 1 - p for k, p in person[n].items()}
    for n, st in enumerate(stretches):  # no clues: copy the nearest stretch already ordered
        if n in person or n not in team_of:
            continue
        sib = [m for m in person if stretches[m].rally == st.rally and stretches[m].near == st.near
               and stretches[m].numbers == st.numbers]  # fmt: skip
        if sib:
            person[n] = dict(person[min(sib, key=lambda m: abs(stretches[m].a - st.a))])
        else:
            first = first_name[team_of[n]]
            person[n] = {k: int(pairings[st.rally].get(k) != first) for k in st.numbers}
    return person, first_name


def keep_refs(stretches, clues: Clues) -> None:
    """After the stretches are named: each name's average clues per side of the net (from
    two stretches or more), for name_by_clues."""
    refs: dict[tuple[int, bool], list] = {}
    for (n, k), v in clues.vec.items():
        g = stretches[n].names.get(k)
        if g is not None:
            refs.setdefault((g, stretches[n].near), []).append(v)
    clues.refs = {key: np.mean(v, 0) for key, v in refs.items() if len(v) >= 2}


def name_by_clues(clues: Clues, team: set, number: int, f: int, fps: float) -> int | None:
    """The one of the team's two names whose clues on that side are closest to player
    `number`'s around frame f; None without clean frames or without both names' clues."""
    if len(team) != 2:
        return None
    v, near = clues.at_hit(number, f, fps)
    if v is None:
        return None
    dims, at = {}, 0
    for c in SORT:  # where each clue sits in a SORT vector
        size = 16 if c.endswith("groups") else 3 if c.endswith("colour") else 1
        dims[c], at = slice(at, at + size), at + size
    cost = {}
    for g in team:
        ref = clues.refs.get((g, near))
        if ref is not None:
            cost[g] = sum(float(np.linalg.norm(v[c] - ref[dims[c]])) for c in v)
    return min(cost, key=cost.get) if len(cost) == 2 else None
