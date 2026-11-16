"""Find hits: frames where a racket changed the shuttle's direction.

Crude first version (docs/PLAN.md step 9c), using only the cleaned 2D shuttle track and the
player boxes. A frame is a hit when:

  1. sharp turn   the direction over the next ~80 ms differs from the direction over the
                  last ~80 ms by at least MIN_TURN_DEG
  2. real motion  the shuttle moved at least MIN_MOVE of the image width on both sides
                  (a player holding the shuttle before a serve wobbles but doesn't move)
  3. smooth track no jump on either side: a jump onto another shuttle also looks like a turn
  4. near player  the shuttle is inside a player's box, widened to the sides and upward to
                  cover racket reach; this rules out the slow turn at the top of a high clear

Close candidates (within NMS_S) are merged, keeping the sharpest turn.

Measured on bench clips 001 and 004 (rough settings only, to avoid tuning to the test set):
about 70% of reported hits are real and about 55% of real hits are found. The misses are
mostly hits where the racket or player hides the shuttle for a frame or two, which breaks
rule 3. The 3D fit can later find those: a "shot" that won't fit as one flight is two shots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from clearshot.phase0.shuttle import ShuttleTrack

WINDOW_S = 0.083  # look this far before and after (5 frames at 60 fps)
MIN_TURN_DEG = 50.0
MIN_MOVE = 0.005  # of image width, on each side of the turn
REACH = 0.6  # box widened by this fraction of its width (sides) and height (upward)
NMS_S = 0.2


@dataclass
class Hit:
    frame: int
    person_id: int | None  # phase0 tracker id of the nearest player
    turn_deg: float


def _boxes_by_frame(poses: list[dict], stride: int):
    by = {p["frame"]: [q for q in p["people"] if q.get("on_court")] for p in poses}
    return lambda f: by.get(int(round(f / stride)) * stride, [])


def _near_player(x: float, y: float, people: list[dict]) -> dict | None:
    """The player whose widened box contains the point (closest box centre wins)."""
    best, best_d = None, math.inf
    for q in people:
        x1, y1, x2, y2 = q["box"]
        w, h = x2 - x1, y2 - y1
        if x1 - REACH * w <= x <= x2 + REACH * w and y1 - REACH * h <= y <= y2:
            d = math.hypot(x - (x1 + x2) / 2, y - (y1 + y2) / 2)
            if d < best_d:
                best, best_d = q, d
    return best


def detect_hits(
    track: ShuttleTrack, poses: list[dict], pose_stride: int, fps: float, width: int
) -> list[Hit]:
    x, y, vis = track.x, track.y, track.source > 0
    k = max(1, round(WINDOW_S * fps))
    min_move = max(2.0, MIN_MOVE * width)
    people_at = _boxes_by_frame(poses, pose_stride)

    candidates: list[Hit] = []
    for i in range(k, len(x) - k):
        if not (vis[i - k] and vis[i] and vis[i + k]):
            continue
        a = np.array([x[i] - x[i - k], y[i] - y[i - k]])  # direction coming in
        b = np.array([x[i + k] - x[i], y[i + k] - y[i]])  # direction going out
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < min_move or nb < min_move:  # rule 2
            continue
        turn = math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1.0, 1.0))))
        if turn < MIN_TURN_DEG:  # rule 1
            continue
        steps = [
            math.hypot(x[j + 1] - x[j], y[j + 1] - y[j])
            for j in range(i - k, i + k)
            if vis[j] and vis[j + 1]
        ]
        if len(steps) < 2 * k - 1 or max(steps) > 3 * np.median(steps) + 0.01 * width:  # rule 3
            continue
        player = _near_player(float(x[i]), float(y[i]), people_at(i))  # rule 4
        if player is not None:
            candidates.append(Hit(frame=i, person_id=player.get("id"), turn_deg=round(turn, 1)))

    hits: list[Hit] = []
    gap = round(NMS_S * fps)
    for h in sorted(candidates, key=lambda h: -h.turn_deg):  # sharpest turns first
        if all(abs(h.frame - kept.frame) > gap for kept in hits):
            hits.append(h)
    return sorted(hits, key=lambda h: h.frame)
