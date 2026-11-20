"""phase0 frames.json -> one row of numbers per time step, for the live/dead detector.

Every video is read at the same rate (STEP_HZ steps per second), so a 30 fps and a 60 fps
match look alike to the model. Positions are made camera-independent where possible:
players by their feet on the court floor (metres), the dot by where it sits in the picture
relative to the court's outline.

Columns (see NAMES):
  dot     seen (0/1); x, y relative to the court outline in the picture (0..1 inside it,
          y = 0 at the far back line, 1 at the near one); how far it moved since the last step
  players up to 2 on each side of the net, ordered by x. Only people whose feet are inside the
          court lines (plus SIDE_MARGIN_M at the sides, END_MARGIN_M behind the back lines) count:
          spectators often stand right next to a court. Per slot:
          present (0/1), feet x and y on the court (metres, scaled), feet speed over the last
          0.5 s (m/s, scaled; followed by tracker id), and how high the higher wrist is above
          its shoulder (in body heights; > 0 = an arm is raised)
  totals  on-court people / 4; median feet speed of the on-court people
Missing values are 0, with the matching "present" / "seen" column saying so.
"""

from __future__ import annotations

import numpy as np

from clearshot.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtPlane

STEP_HZ = 30.0
SPEED_LOOKBACK_S = 0.5
MAX_SPEED_MS = 6.0
SIDE_MARGIN_M = 0.3  # spectators sit or stand along the side lines
END_MARGIN_M = 1.0  # players step behind the back line for deep shots


def _in_play_area(foot_m: list[float]) -> bool:
    x, y = foot_m
    return (
        abs(x) <= COURT_WIDTH_M / 2 + SIDE_MARGIN_M and abs(y) <= COURT_LENGTH_M / 2 + END_MARGIN_M
    )


# COCO-17 keypoint indices (RTMPose body7 output)
_SHOULDERS = (5, 6)
_WRISTS = (9, 10)
_MIN_KPT_CONF = 0.3

_SLOT_COLS = ["present", "foot_x", "foot_y", "foot_speed", "arm_up"]
SLOTS = ["near0", "near1", "far0", "far1"]
NAMES = (
    ["dot_seen", "dot_u", "dot_v", "dot_move"]
    + [f"{s}_{c}" for s in SLOTS for c in _SLOT_COLS]
    + ["people_on_court", "median_foot_speed"]
)


def step_frames(frame_count: int, fps: float) -> np.ndarray:
    """The video frame each step reads: step k is at time k / STEP_HZ."""
    n = int(np.floor((frame_count - 1) / fps * STEP_HZ)) + 1
    return np.minimum(np.round(np.arange(n) * fps / STEP_HZ).astype(int), frame_count - 1)


def _court_box(court: CourtPlane) -> tuple[float, float, float, float]:
    """Left, top, width, height of the court's outer corners in the picture."""
    c = court.corners_px
    x0, y0 = c.min(axis=0)
    x1, y1 = c.max(axis=0)
    return x0, y0, max(x1 - x0, 1.0), max(y1 - y0, 1.0)


def _dot_columns(doc: dict, frames: np.ndarray, box) -> np.ndarray:
    sh = doc["shuttle"]
    start = doc["video"]["start_frame"]
    n_src = len(sh["frame"])
    x0, y0, w, h = box
    out = np.zeros((len(frames), 4), np.float32)
    prev = None
    for k, f in enumerate(frames):
        i = f - start
        if 0 <= i < n_src and sh["source"][i] != "none" and sh["x_px"][i] is not None:
            u = (sh["x_px"][i] - x0) / w
            v = (sh["y_px"][i] - y0) / h
            out[k, :3] = (1.0, u, v)
            if prev is not None:
                out[k, 3] = min(np.hypot(u - prev[0], v - prev[1]), 1.0)
            prev = (u, v)
        else:
            prev = None
    return out


def _arm_up(person: dict) -> float:
    kp = person["kpts"]
    x1, y1, x2, y2 = person["box"]
    height = max(y2 - y1, 1.0)
    best = 0.0
    for s, w in zip(_SHOULDERS, _WRISTS, strict=True):
        if kp[s][2] >= _MIN_KPT_CONF and kp[w][2] >= _MIN_KPT_CONF:
            best = max(best, (kp[s][1] - kp[w][1]) / height)  # image y grows downwards
    return float(np.clip(best, -1.0, 1.0))


def _pose_slots(doc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per pose frame: its frame number, and [4 slots x (present, x, y, arm_up, speed)].
    Speed follows the person's tracker id back SPEED_LOOKBACK_S (0 if not seen then), so two
    players swapping slots doesn't look like a jump."""
    poses = doc["poses"]
    fps = doc["video"]["fps"]
    pf = np.array([p["frame"] for p in poses], int)
    slots = np.zeros((len(poses), 4, 5), np.float32)
    back_frames = SPEED_LOOKBACK_S * fps
    for i, p in enumerate(poses):
        people = [
            q for q in p["people"] if q.get("foot_m") is not None and _in_play_area(q["foot_m"])
        ]
        j0 = int(np.argmin(np.abs(pf - (p["frame"] - back_frames))))
        dt = (p["frame"] - pf[j0]) / fps
        then = {
            q["id"]: q["foot_m"]
            for q in poses[j0]["people"]
            if q.get("id") is not None and q.get("foot_m") is not None
        }
        for first, sign in [(0, -1), (2, 1)]:  # near side (y < 0), then far side
            side = [q for q in people if (q["foot_m"][1] < 0) == (sign < 0)]
            # more than 2 on one side: keep the 2 closest to the middle of that half
            mid = (0.0, sign * COURT_LENGTH_M / 4)
            side = sorted(side, key=lambda q: np.hypot(*np.subtract(q["foot_m"], mid)))
            for j, q in enumerate(sorted(side[:2], key=lambda q: q["foot_m"][0])):
                speed = 0.0
                if dt > 0 and q.get("id") in then:
                    speed = min(
                        np.hypot(*np.subtract(q["foot_m"], then[q["id"]])) / dt, MAX_SPEED_MS
                    )
                slots[i, first + j] = (1.0, q["foot_m"][0], q["foot_m"][1], _arm_up(q), speed)
    return pf, slots


def features(doc: dict) -> tuple[np.ndarray, np.ndarray]:
    """(steps x len(NAMES)) float32 array, and the video frame each step reads."""
    v = doc["video"]
    fps = v["fps"]
    frames = step_frames(v["end_frame"], fps)
    frames = frames[frames >= v["start_frame"]]
    court = CourtPlane.from_dict(doc["court"])
    dot = _dot_columns(doc, frames, _court_box(court))

    pf, slots = _pose_slots(doc)
    # each step uses the latest pose frame at or before it
    idx = np.clip(np.searchsorted(pf, frames, side="right") - 1, 0, len(pf) - 1)
    cur = slots[idx]  # steps x 4 slots x (present, x, y, arm_up, speed)
    speed = cur[:, :, 4]

    per_slot = np.stack(
        [
            cur[:, :, 0],
            cur[:, :, 1] / (COURT_WIDTH_M / 2),
            cur[:, :, 2] / (COURT_LENGTH_M / 2),
            speed / MAX_SPEED_MS,
            cur[:, :, 3],
        ],
        axis=2,
    ).reshape(len(frames), -1)

    present = cur[:, :, 0] > 0
    count = present.sum(axis=1)
    med = np.array(
        [np.median(s[p]) if p.any() else 0.0 for s, p in zip(speed, present, strict=True)]
    )
    totals = np.stack([count / 4.0, med / MAX_SPEED_MS], axis=1)

    out = np.concatenate([dot, per_slot, totals], axis=1).astype(np.float32)
    assert out.shape[1] == len(NAMES)
    return out, frames


def live_steps(frames: np.ndarray, rallies: list[tuple[int, int]]) -> np.ndarray:
    """1 for steps inside a rally (serve frame to end frame), else 0."""
    y = np.zeros(len(frames), np.float32)
    for a, b in rallies:
        y[(frames >= a) & (frames <= b)] = 1.0
    return y
