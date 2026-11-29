"""Follow the players through a match by where they stand, so each keeps one number.

phase0's tracker matches boxes frame to frame by overlap, and starts a new number whenever
the overlap is lost (a player overlapped by a partner, missed by the detector for a few
frames, or moving fast). In one 20 s rally the 4 players got over 30 numbers.

Here there are exactly N_PLAYERS player tracks. Each pose frame, the people standing in the
play area are matched to them by distance on the court floor from where each track is expected
to be (its last place plus its recent movement). Overlap with the track's last box in the picture
also counts, which keeps partners apart when their feet come close. A track nobody matches
waits where it was
and accepts someone further away the longer it waits. People left over are not players
(spectators, people on the next court).
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

from clearshot.court import COURT_LENGTH_M, COURT_WIDTH_M
from clearshot.looks import look_distance
from clearshot.phase0.pose import iou_matrix

N_PLAYERS = 4
SIDE_MARGIN_M = 0.5  # players lunge past the side lines
END_MARGIN_M = 1.5  # and step behind the back lines
GATE_M = 1.0  # a match may be this far from the expected place ...
GATE_SPEED_MS = 5.0  # ... plus this much per second since the track was last matched
GATE_MAX_M = 8.0
VEL_SMOOTH = 0.3  # share of the newest movement in a track's movement estimate
COAST_S = 0.5  # a waiting track's expected place moves on for at most this long
LOOK_COST_M = 20.0  # colours 0.1 apart (about partners in different clothes) cost 2 m
LOOK_LEARN = 0.05  # share of each new look in a track's picture of its player
ALONE_IOU = 0.05  # a person's look is learned only when their box barely touches others
BOX_COST_M = 2.0  # a box not overlapping the track's last box at all costs this many metres


def in_play_area(foot_m) -> bool:
    x, y = foot_m
    return (
        abs(x) <= COURT_WIDTH_M / 2 + SIDE_MARGIN_M and abs(y) <= COURT_LENGTH_M / 2 + END_MARGIN_M
    )


STILL_GRID_PX = 10  # boxes this close in every corner count as the same place
STILL_SHARE = 0.10  # a box in one place in this share of a video's pose frames is not a player


def still_people(poses: list[dict]) -> set[tuple[int, int]]:
    """(pose index, person index) of boxes in the play area that stay in the same pixels for a
    big share of the video (STILL_SHARE): things on the floor the body-point detector takes for
    a person, as the object by the near sideline in BR11 (43% of pose frames). A real player
    never stands in one spot that long: elsewhere on BR01-13 and the bench clips the most any
    box in the play area repeats is 4% (BR07 has a second object behind a back line, 12%)."""
    keys: dict[tuple[int, int], tuple[int, ...]] = {}
    count: dict[tuple[int, ...], int] = {}
    for i, p in enumerate(poses):
        here = set()
        for j, q in enumerate(p["people"]):
            if q.get("foot_m") is None or not in_play_area(q["foot_m"]):
                continue
            k = tuple(int(v) for v in np.round(np.asarray(q["box"], float) / STILL_GRID_PX))
            keys[i, j] = k
            here.add(k)
        for k in here:
            count[k] = count.get(k, 0) + 1
    need = STILL_SHARE * len(poses)
    core = {k for k, v in count.items() if v >= need}  # one place, alone, that often
    near = list(itertools.product((-1, 0, 1), repeat=4))
    still = {tuple(a + d for a, d in zip(k, ds)) for k in core for ds in near}  # + next places
    return {ij for ij, k in keys.items() if k in still}


def follow(
    poses: list[dict], fps: float, looks: dict | None = None, n: int = N_PLAYERS
) -> list[dict[int, int]]:
    """Per pose frame: {index into that frame's people: player track 1..n}.

    Tracks start on the first pose frame with exactly n people in the play area, numbered
    near side first, then left to right. looks ({(pose index, person index): look}, from
    clearshot.looks) adds how alike the colours are: each track learns its player's colours
    while the player stands clear of others, and a person whose colours differ costs more.
    Boxes that stay in one place much of the video (still_people) are never players."""
    looks = looks or {}
    still = still_people(poses)
    model = None
    out: list[dict[int, int]] = [{} for _ in poses]
    pos = vel = None
    seen = np.zeros(n)  # time each track was last matched (s)
    for i, p in enumerate(poses):
        t = p["frame"] / fps
        cand = [
            (j, np.asarray(q["foot_m"], float))
            for j, q in enumerate(p["people"])
            if q.get("foot_m") is not None and in_play_area(q["foot_m"]) and (i, j) not in still
        ]
        if pos is None:
            if len(cand) != n:
                continue
            order = sorted(cand, key=lambda c: (c[1][1] >= 0, c[1][0]))
            pos = np.array([c[1] for c in order])
            box = np.array([p["people"][j]["box"] for j, _ in order], float)
            vel = np.zeros_like(pos)
            model = [looks.get((i, j)) for j, _ in order]
            seen[:] = t
            out[i] = {j: k + 1 for k, (j, _) in enumerate(order)}
            continue
        if not cand:
            continue
        wait = t - seen
        expect = pos + vel * np.minimum(wait, COAST_S)[:, None]
        cost = np.linalg.norm(expect[:, None, :] - np.array([c[1] for c in cand])[None], axis=2)
        gate = np.minimum(GATE_M + GATE_SPEED_MS * wait, GATE_MAX_M)
        boxes = np.array([p["people"][j]["box"] for j, _ in cand], float)
        cost = cost + BOX_COST_M * (1 - iou_matrix(box, boxes))
        big = 1e6
        cost = np.where(cost <= gate[:, None], cost, big)
        for c, (j, _) in enumerate(cand):
            lk = looks.get((i, j))
            for k in range(n):
                if lk is not None and model[k] is not None and cost[k, c] < big:
                    cost[k, c] += LOOK_COST_M * np.nan_to_num(look_distance(model[k], lk))
        overlap = iou_matrix(boxes, boxes) - np.eye(len(boxes))
        rows, cols = linear_sum_assignment(cost)
        for k, c in zip(rows, cols, strict=True):
            if cost[k, c] >= big:
                continue
            j, f = cand[c]
            dt = max(t - seen[k], 1e-6)
            vel[k] = (1 - VEL_SMOOTH) * vel[k] + VEL_SMOOTH * (f - pos[k]) / dt
            pos[k] = f
            box[k] = boxes[c]
            seen[k] = t
            out[i][j] = k + 1
            lk = looks.get((i, j))
            if lk is not None and overlap[c].max(initial=0.0) < ALONE_IOU:
                if model[k] is None:
                    model[k] = lk.copy()
                else:
                    fresh = np.isnan(model[k])
                    model[k] = np.where(fresh, lk, (1 - LOOK_LEARN) * model[k] + LOOK_LEARN * lk)
        for k in range(n):
            if seen[k] < t:
                vel[k] *= 0.8  # a waiting track slows down
    return out


def rally_sides(poses: list[dict], tracks: list[dict[int, int]], rallies) -> list[dict[int, bool]]:
    """Per rally (serve frame, end frame): for each player number seen, whether it stands on
    the near side of the net (most of the rally)."""
    frames = np.array([p["frame"] for p in poses])
    out = []
    for a, b in rallies:
        ys: dict[int, list[float]] = {}
        for i in np.flatnonzero((frames >= a) & (frames <= b)):
            for j, k in tracks[i].items():
                ys.setdefault(k, []).append(poses[i]["people"][j]["foot_m"][1])
        out.append({k: float(np.median(v)) < 0 for k, v in ys.items()})
    return out


def _best_pairing(looks, sides, names, team, distance) -> dict[int, int]:
    """The pairing of this rally's numbers with names that costs least (sum of distances;
    a missing look costs 1). With sides, numbers on one side of the net must get names of one
    team, and the two sides different teams (partners stay partners all match)."""
    nums = sorted(looks)
    ids = sorted(names)
    cost = np.ones((len(nums), len(ids)))
    for a, k in enumerate(nums):
        for b, g in enumerate(ids):
            if looks[k] is not None and names[g] is not None:
                d = distance(looks[k], names[g])
                cost[a, b] = 1.0 if np.isnan(d) else d
    best, best_cost = None, np.inf
    for perm in itertools.permutations(range(len(ids)), len(nums)):
        if sides is not None and team:
            side_team: dict[bool, int] = {}
            ok = True
            for a, b in enumerate(perm):
                s = sides.get(nums[a])
                t = team.get(ids[b])
                if s is None or t is None:
                    continue
                if side_team.setdefault(s, t) != t:
                    ok = False
                    break
            if ok and len(side_team) == 2 and side_team[True] == side_team[False]:
                ok = False
            if not ok:
                continue
        c = sum(cost[a, b] for a, b in enumerate(perm))
        if c < best_cost:
            best, best_cost = perm, c
    if best is None:  # no pairing fits the sides (a side is mixed up): ignore them
        return _best_pairing(looks, None, names, team, distance)
    return {nums[a]: ids[b] for a, b in enumerate(best)}


def _name_looks(per_rally, pairings) -> dict[int, np.ndarray | None]:
    acc: dict[int, list] = {}
    for looks, pair in zip(per_rally, pairings, strict=True):
        for k, v in looks.items():
            acc.setdefault(pair[k], [])
            if v is not None:
                acc[pair[k]].append(v)
    return {g: np.nanmean(np.stack(v), axis=0) if v else None for g, v in acc.items()}


def link_rallies(
    per_rally: list[dict[int, np.ndarray | None]],
    distance,
    sides: list[dict[int, bool]] | None = None,
    passes: int = 5,
) -> list[dict[int, int]]:
    """Give each rally's player numbers the match-wide names.

    Inside a rally, following by position keeps the numbers; between rallies players walk
    around and the numbers get mixed up. per_rally holds, for each rally in order, each
    number's look (e.g. its average fingerprint). The first rally's numbers become the names
    (and, with sides, its two sides of the net become the two teams). First pass: each rally in
    turn is paired with the names whose looks (averaged over the rallies paired so far) are
    closest. Then, `passes` times, every rally is paired again with the names' looks averaged
    over the whole match, so an early mistake doesn't spread. Returns per rally {number: name}."""
    if not per_rally:
        return []
    first = per_rally[0]
    team = {}
    if sides:
        team = {k: int(sides[0][k]) for k in first if k in sides[0]}
    pairings = [{k: k for k in first}]
    for r in range(1, len(per_rally)):
        names = _name_looks(per_rally[:r], pairings)
        pairings.append(
            _best_pairing(per_rally[r], sides[r] if sides else None, names, team, distance)
        )
    for _ in range(passes):
        names = _name_looks(per_rally, pairings)
        new = [pairings[0]] + [
            _best_pairing(per_rally[r], sides[r] if sides else None, names, team, distance)
            for r in range(1, len(per_rally))
        ]
        if new == pairings:
            break
        pairings = new
    return pairings


SERVE_LOOK_S = 0.5  # how far from the serve to look for a frame showing both players of a side
# a lone player this close to the net is taken as the server (or receiver), per side. Measured
# at the clicked serves: near server 1.1-2.2 m, partner 3.3-4.2 m; far feet are tiny in the
# picture and come out ~2 m further: far server 3.4-4.8 m, partner 5.0-6.4 m.
FRONT_MAX_M = {True: 3.0, False: 4.9}


def serve_fronts(
    poses: list[dict], tracks: list[dict[int, int]], serve_frames, fps: float
) -> list[dict[bool, list[int | None]]]:
    """Per serve, for each side of the net (near = True): [front player, back player] as player
    numbers: the server (or receiver) stands near the front service line, their partner behind.

    Each side uses the body-point frame nearest the serve (within SERVE_LOOK_S) that shows both
    of its players. If no frame does, the one player seen is the front one when they stand
    within FRONT_MAX_M (for their side) of the net, else the back one; the other place is None."""
    pf = np.array([p["frame"] for p in poses])
    reach = SERVE_LOOK_S * fps
    out = []
    for f in serve_frames:
        near_idx = np.flatnonzero(np.abs(pf - f) <= reach)
        near_idx = near_idx[np.argsort(np.abs(pf[near_idx] - f))]
        if not len(near_idx):
            near_idx = np.array([int(np.argmin(np.abs(pf - f)))])
        sides: dict[bool, list[int | None]] = {}
        for side in (True, False):
            lone = None
            for i in near_idx:
                people = poses[i]["people"]
                here = sorted(
                    (abs(people[j]["foot_m"][1]), k)
                    for j, k in tracks[i].items()
                    if (people[j]["foot_m"][1] < 0) == side
                )
                if len(here) >= 2:
                    sides[side] = [here[0][1], here[1][1]]
                    break
                if len(here) == 1 and lone is None:
                    lone = here[0]
            else:
                if lone is not None:
                    d, k = lone
                    sides[side] = [k, None] if d <= FRONT_MAX_M[side] else [None, k]
                else:
                    sides[side] = []
        out.append(sides)
    return out
