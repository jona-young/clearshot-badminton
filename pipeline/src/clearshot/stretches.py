"""Name the players stretch by stretch, by look, instead of trusting the follower's numbers.

The follower (clearshot.follow) keeps each player's number by where they stand. When two
partners cross or overlap, it can give each the other's number, and from then on one player
is filed under the other's name. At the serve the names are right (the score rules and where
each player stands say who is who).

Here each rally is cut, per side of the net, into stretches: runs of body-point frames where
the two partners stay apart (see cut). A swap can only happen between stretches. Then each
match is walked rally by rally (chain_names), following each team's two partners as nameless
persons: at each stretch, each person's latest pictures are compared one by one with each
number's pictures there (clearshot.look_model fingerprints), and the persons go to the numbers
whose pictures are most alike. Only at the end do the persons get names: the ones most serves
give them.

The pipeline (clearshot.hit_names) sorts the stretches by clothes and height instead
(clearshot.clues.persons) and keeps only the naming by serves (name_persons); chain_names'
walk by look stays for the bench's comparisons (bench/hit_who.py).
"""

from __future__ import annotations

import numpy as np

from clearshot.phase0.pose import iou_matrix

BREAK_IOU = 0.05  # partners' boxes overlapping this much end a stretch
CLOSE_M = 1.5  # partners' feet this close end a stretch
BANK = 8  # pictures of each player compared at a break


class Stretch:
    """Both partners of one side, followed and apart, from pose index a to b (inclusive)."""

    def __init__(self, rally: int, near: bool, numbers: tuple[int, int], a: int, b: int):
        self.rally, self.near, self.numbers = rally, near, numbers
        self.a, self.b = a, b
        self.names: dict[int, int] = {}  # number -> name, filled by name_stretches


def cut(poses, tracks, rallies, sides) -> list[Stretch]:
    """Stretches of every rally (serve frame, end frame); sides from follow.rally_sides.

    A stretch ends where the two partners come close enough to be swapped: their boxes overlap
    (BREAK_IOU) or their feet are within CLOSE_M. A partner missing for a moment ends it only
    if they were last seen that close to the other."""
    pf = np.array([p["frame"] for p in poses])
    out = []
    for r, (s, e) in enumerate(rallies):
        idx = np.flatnonzero((pf >= s) & (pf <= e))
        for near in (True, False):
            nums = tuple(sorted(k for k, v in sides[r].items() if v == near))
            if len(nums) != 2:
                continue
            run = None
            last: dict[int, tuple] = {}  # number -> (feet, box) when last followed
            for i in idx:
                people = poses[i]["people"]
                for j, k in tracks[i].items():
                    if k in nums:
                        q = people[j]
                        last[k] = (np.asarray(q["foot_m"], float), np.array([q["box"]], float))
                if len(last) < 2:
                    continue
                (fa, ba), (fb, bb) = last[nums[0]], last[nums[1]]
                close = np.linalg.norm(fa - fb) < CLOSE_M or iou_matrix(ba, bb)[0, 0] >= BREAK_IOU
                if not close:
                    run = (run[0], i) if run else (i, i)
                elif run:
                    out.append(Stretch(r, near, nums, *run))
                    run = None
            if run:
                out.append(Stretch(r, near, nums, *run))
    return out


def pictures(stretches: list[Stretch], poses, meta: np.ndarray) -> dict[tuple[int, int], list]:
    """{(stretch index, number): indices of the saved pictures of that player in that stretch}.
    meta rows: rally, number, frame (bench/look_crops.py)."""
    pf = np.array([p["frame"] for p in poses])
    by_rally: dict[int, list[int]] = {}
    for n, st in enumerate(stretches):
        by_rally.setdefault(st.rally, []).append(n)
    out: dict[tuple[int, int], list[int]] = {}
    for q, (r, k, f) in enumerate(meta):
        for n in by_rally.get(int(r), []):
            st = stretches[n]
            if k in st.numbers and pf[st.a] <= f <= pf[st.b]:
                out.setdefault((n, int(k)), []).append(q)
    return out


def _alike(xs: np.ndarray, ys: np.ndarray) -> float:
    """How alike two sets of fingerprints are: for each of xs, its most alike in ys, averaged."""
    xs = xs / np.linalg.norm(xs, axis=1, keepdims=True).clip(1e-9)
    ys = ys / np.linalg.norm(ys, axis=1, keepdims=True).clip(1e-9)
    return float((xs @ ys.T).max(1).mean())


def chain_names(
    stretches: list[Stretch], poses, fp: np.ndarray, meta: np.ndarray, pairings,
    serves=None, reach: float = 0, serve_near=None,
) -> None:
    """Fill each stretch's names (number -> name). fp, meta: fingerprints of the saved pictures
    and their (rally, number, frame); pairings: per rally {number: name} (the saved names, right
    at the serve, but the follower can swap partners as soon as they cross).

    1. Follow people, not names: each team's two partners are "person 0" and "person 1". Rallies
       in time order, per side stretches in time order; each person keeps their last BANK
       pictures across the match. In every stretch the two numbers get the two persons in the
       order whose pictures there (the first BANK of each) are more alike to the persons' kept
       pictures (start: the order the saved names give).
    2. Name the persons last. With serves (serve frame per rally) the votes come from the
       serve itself, before anyone crosses: each player of the serving pair (serve_near: per
       rally, whether the serve is hit from the near side) with pictures within `reach` frames
       of the serve, or later while the pair is still in the stretch that starts at the serve
       (they haven't come close yet, so the follower can't have swapped them), votes their
       saved name for whichever person those pictures look like most (pictures are only saved
       when nobody's box touches the player). Only the serving pair:
       the score says who serves, so their saved names are right at the serve; the receiving
       pair's often aren't. Without serves, each
       number's saved name at a rally's first stretch votes for the person that number has.
       Each team's persons get the names most votes give them."""
    pics = pictures(stretches, poses, meta)
    order: dict[tuple[int, bool], list[int]] = {}
    for n, st in enumerate(stretches):
        order.setdefault((st.rally, st.near), []).append(n)
    bank: dict[tuple, np.ndarray] = {}  # (team, person) -> fingerprints of their last pictures
    first_name: dict[frozenset, int] = {}  # team -> the name person 0 starts as
    person: dict[int, dict[int, int]] = {}  # stretch -> {number: person}
    votes: dict[frozenset, np.ndarray] = {}  # team -> [person 0 is the first name, is the other]
    for (r, _), ns in sorted(order.items(), key=lambda kv: stretches[min(kv[1])].a):
        ns.sort(key=lambda n: stretches[n].a)
        cur = None
        for pos, n in enumerate(ns):
            st = stretches[n]
            a, b = st.numbers
            ga, gb = pairings[r].get(a), pairings[r].get(b)
            if ga is None or gb is None:
                break
            team = frozenset((ga, gb))
            first_name.setdefault(team, min(ga, gb))
            if cur is None:
                cur = {a: int(ga != first_name[team]), b: int(gb != first_name[team])}
            keep = swap = 0.0
            for k in (a, b):
                ix = pics.get((n, k), [])[:BANK]
                p_keep, p_swap = (team, cur[k]), (team, 1 - cur[k])
                if ix and p_keep in bank and p_swap in bank:
                    keep += _alike(fp[ix], bank[p_keep])
                    swap += _alike(fp[ix], bank[p_swap])
            if swap > keep:
                cur = {a: cur[b], b: cur[a]}
            person[n] = dict(cur)
            if pos == 0:
                v = votes.setdefault(team, np.zeros(2))
                for k, g in ((a, ga), (b, gb)):
                    v[int((cur[k] == 0) != (g == first_name[team]))] += 1
            for k in (a, b):
                ix = pics.get((n, k), [])
                if ix:
                    key = (team, cur[k])
                    bank[key] = np.concatenate([bank.get(key, fp[:0]), fp[ix]])[-BANK:]
    name_persons(
        stretches, person, first_name, poses, fp, meta, pairings, serves, reach, serve_near, votes
    )


def name_persons(
    stretches: list[Stretch], person: dict[int, dict[int, int]], first_name: dict[frozenset, int],
    poses, fp: np.ndarray, meta: np.ndarray, pairings, serves=None, reach: float = 0,
    serve_near=None, votes: dict[frozenset, np.ndarray] | None = None,
) -> None:  # fmt: skip
    """Step 2 of chain_names: give each team's persons (person: stretch -> {number: 0 or 1};
    first_name: team -> the name person 0 starts as) the names the serves vote for, and fill
    each stretch's names. Without serves, `votes` (team -> [person 0 is the first name, is the
    other]) decide. Stretches not in `person` keep the saved names."""
    pics = pictures(stretches, poses, meta)
    if votes is None:
        votes = {t: np.zeros(2) for t in first_name}
    if serves is not None:
        gallery: dict[tuple, list] = {}  # (team, person) -> all their pictures in stretches
        for n, ps in person.items():
            st = stretches[n]
            team = frozenset(pairings[st.rally].get(k) for k in st.numbers)
            for k, p_ in ps.items():
                gallery.setdefault((team, p_), []).extend(pics.get((n, k), []))
        votes = {t: np.zeros(2) for t in votes}
        pf = np.array([p["frame"] for p in poses])
        until: dict[tuple[int, int], float] = {}  # (rally, number) -> last frame that may vote
        for st in stretches:
            if pf[st.a] - serves[st.rally] <= reach:
                for k in st.numbers:
                    until[(st.rally, k)] = max(serves[st.rally] + reach, pf[st.b])
        at_serve: dict[tuple[int, int], list[int]] = {}
        for q, (r, k, f) in enumerate(meta):
            end = until.get((int(r), int(k)), serves[r] + reach)
            if serves[r] - reach <= f <= end:
                at_serve.setdefault((int(r), int(k)), []).append(q)
        serving = {
            (st.rally, k) for st in stretches for k in st.numbers
            if serve_near is None or st.near == serve_near[st.rally]
        }  # fmt: skip
        for (r, k), ix in at_serve.items():
            if (r, k) not in serving:
                continue
            g = pairings[r].get(k)
            team = next((t for t in votes if g in t), None)
            if team is None or (team, 0) not in gallery or (team, 1) not in gallery:
                continue
            like0 = _alike(fp[ix], fp[gallery[(team, 0)]])
            like1 = _alike(fp[ix], fp[gallery[(team, 1)]])
            p_ = 0 if like0 >= like1 else 1
            votes[team][int((p_ == 0) != (g == first_name[team]))] += 1
    for n, st in enumerate(stretches):
        if n not in person:
            st.names = {k: pairings[st.rally].get(k) for k in st.numbers}
            continue
        team = frozenset(pairings[st.rally].get(k) for k in st.numbers)
        g0 = first_name[team]
        g1 = next(iter(team - {g0}))
        flip = votes[team][1] > votes[team][0]
        st.names = {k: (g0 if (p == 0) != flip else g1) for k, p in person[n].items()}


def name_at(stretches: list[Stretch], poses, rally: int, number: int, f: int) -> int | None:
    """The name of player `number` at frame f: from the stretch of that rally holding them
    closest in time (the one they are in, else the nearest before or after)."""
    pf = np.array([p["frame"] for p in poses])
    best, gap = None, np.inf
    for st in stretches:
        if st.rally != rally or number not in st.numbers:
            continue
        d = 0 if pf[st.a] <= f <= pf[st.b] else min(abs(pf[st.a] - f), abs(pf[st.b] - f))
        if d < gap:
            best, gap = st, d
    return best.names.get(number) if best else None
