"""Which side of the net hit each labelled hit, from the hit labels.

The labels name the hitter (p1-p4), so they give the team. They don't say which side each
team was on: teams change ends between games. Inside one rally a team stays on one side, so
each rally gets one vote per hit: at the labelled hit, the person whose wrist is nearest the
dot (in body heights) is on the hitter's side. The side most hits vote for wins. Teams only change ends
between games, so the rallies are then split into as few same-side stretches as the votes
allow: changing ends costs SWITCH_COST votes.
"""

from __future__ import annotations

import bisect

import numpy as np
from clearshot.live_dead.features import _in_play_area

_WRISTS = (9, 10)
_MIN_CONF = 0.3
SWITCH_COST = 6  # votes; a change of ends must win by more than this
TEAM = {"p1": "A", "p2": "A", "p3": "B", "p4": "B"}


def _dot_near(sh: dict, start: int, f: int, reach: int = 3):
    for d in sorted(range(-reach, reach + 1), key=abs):
        i = f + d - start
        if (
            0 <= i < len(sh["frame"])
            and sh["source"][i] != "none"
            and sh["x_px"][i] is not None
        ):
            return np.array([sh["x_px"][i], sh["y_px"][i]])
    return None


def nearest_side(doc: dict, pose_frames: list[int], f: int) -> bool | None:
    """True if the person with a wrist nearest the dot at frame f stands on the near side."""
    dot = _dot_near(doc["shuttle"], doc["video"]["start_frame"], f)
    if dot is None:
        return None
    i = min(max(bisect.bisect_left(pose_frames, f), 0), len(pose_frames) - 1)
    if i and abs(pose_frames[i - 1] - f) < abs(pose_frames[i] - f):
        i -= 1
    best, side = np.inf, None
    for q in doc["poses"][i]["people"]:
        if q.get("foot_m") is None or not _in_play_area(q["foot_m"]):
            continue
        h = max(q["box"][3] - q["box"][1], 1.0)
        for w in _WRISTS:
            x, y, c = q["kpts"][w]
            if c >= _MIN_CONF:
                d = np.hypot(x - dot[0], y - dot[1]) / h
                if d < best:
                    best, side = d, q["foot_m"][1] < 0
    return side


def rally_sides(doc: dict, labels) -> list[dict]:
    """Per rally: whether team A is on the near side, and the votes for and against."""
    pf = [p["frame"] for p in doc["poses"]]
    out = []
    for r in labels.rallies:
        yes = no = 0
        for h in r.hits:
            near = nearest_side(doc, pf, h.frame)
            if near is None:
                continue
            a_near = near if TEAM[h.player_id] == "A" else not near
            yes += a_near
            no += not a_near
        out.append({"yes": yes, "no": no})
    # fewest wrong votes plus SWITCH_COST per change of ends (two states: A near / A far)
    cost = np.zeros(2)  # [A far, A near]
    back = []
    for v in out:
        stay, swap = cost, cost[::-1] + SWITCH_COST
        back.append(swap < stay)
        cost = np.minimum(stay, swap) + (v["yes"], v["no"])
    state = int(np.argmin(cost))
    for i in range(len(out) - 1, -1, -1):
        out[i]["a_near"] = bool(state)
        if back[i][state]:
            state = 1 - state
    return out


def hit_sides(doc: dict, labels) -> list[tuple[int, bool | None]]:
    """(frame, hitter on the near side) for every labelled hit."""
    out = []
    for r, s in zip(labels.rallies, rally_sides(doc, labels), strict=True):
        for h in r.hits:
            a = s["a_near"]
            out.append(
                (h.frame, None if a is None else a == (TEAM[h.player_id] == "A"))
            )
    return out
