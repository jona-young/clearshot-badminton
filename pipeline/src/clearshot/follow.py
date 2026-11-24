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


def follow(
    poses: list[dict], fps: float, looks: dict | None = None, n: int = N_PLAYERS
) -> list[dict[int, int]]:
    """Per pose frame: {index into that frame's people: player track 1..n}.

    Tracks start on the first pose frame with exactly n people in the play area, numbered
    near side first, then left to right. looks ({(pose index, person index): look}, from
    clearshot.looks) adds how alike the colours are: each track learns its player's colours
    while the player stands clear of others, and a person whose colours differ costs more."""
    looks = looks or {}
    model = None
    out: list[dict[int, int]] = [{} for _ in poses]
    pos = vel = None
    seen = np.zeros(n)  # time each track was last matched (s)
    for i, p in enumerate(poses):
        t = p["frame"] / fps
        cand = [
            (j, np.asarray(q["foot_m"], float))
            for j, q in enumerate(p["people"])
            if q.get("foot_m") is not None and in_play_area(q["foot_m"])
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


def link_rallies(per_rally: list[dict[int, np.ndarray | None]], distance) -> list[dict[int, int]]:
    """Give each rally's player numbers the match-wide names 1..N_PLAYERS.

    Inside a rally, following by position keeps the numbers; between rallies players walk
    around and the numbers get mixed up. per_rally holds, for each rally in order, each
    number's look (e.g. its average fingerprint). The first rally's numbers become the names.
    Each later rally's numbers are paired with the names whose looks are closest (each name
    used once), and each name's look becomes the average over the rallies paired with it.
    Returns per rally {number: name}."""
    names: dict[int, np.ndarray | None] = {}
    seen: dict[int, int] = {}
    out = []
    for looks in per_rally:
        nums = sorted(looks)
        if not names:
            names = {k: looks[k] for k in nums}
            seen = {k: 1 for k in nums}
            out.append({k: k for k in nums})
            continue
        ids = sorted(names)
        cost = np.ones((len(nums), len(ids)))
        for a, k in enumerate(nums):
            for b, g in enumerate(ids):
                if looks[k] is not None and names[g] is not None:
                    d = distance(looks[k], names[g])
                    cost[a, b] = 1.0 if np.isnan(d) else d
        rows, cols = linear_sum_assignment(cost)
        pairing = {nums[a]: ids[b] for a, b in zip(rows, cols, strict=True)}
        for k, g in pairing.items():
            if looks[k] is None:
                continue
            if names[g] is None:
                names[g], seen[g] = looks[k], 1
            else:
                names[g] = np.where(
                    np.isnan(names[g]), looks[k],
                    (names[g] * seen[g] + np.nan_to_num(looks[k])) / (seen[g] + 1),
                )  # fmt: skip
                seen[g] += 1
        out.append(pairing)
    return out
