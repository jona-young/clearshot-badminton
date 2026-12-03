"""phase0 frames.json -> one row of numbers per time step, for the hit detector.

Every video is read at STEP_HZ steps per second (30 and 60 fps videos look alike).

Columns (see NAMES):
  dot     seen (0/1), found by the tracker (1) or made up by InpaintNet or the cleaning
          step (0); x, y relative to the court outline in the picture (0..1 inside it); how
          far it moved since the last step (x, y, same units)
  players up to 2 on each side of the net (the same choice as the live/dead detector: feet
          inside the court lines plus a margin, the 2 nearest the middle of each half, ordered
          by x). Per slot: present (0/1); feet x, y on the court (metres, scaled); body height
          in the picture (share of the picture's height); and for each wrist (left, right):
          where it is from the middle of the shoulders, where it is from the dot (0 if no dot),
          and how far it moved since the last step. Wrist numbers are in body heights.
Body points come every pose_stride frames; between two of them, a person seen in both is
moved in a straight line from one to the other.
"""

from __future__ import annotations

import numpy as np

from clearshot.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtPlane
from clearshot.live_dead.features import _court_box, _in_play_area

STEP_HZ = 30.0
_SHOULDERS = (5, 6)
_WRISTS = (9, 10)
_MIN_KPT_CONF = 0.3
_MAX_DOT_DIST = 3.0  # body heights; further than this is "far", clipped

SLOTS = ["near0", "near1", "far0", "far1"]
_SLOT_COLS = ["present", "foot_x", "foot_y", "height"] + [
    f"{w}_{c}" for w in ("lw", "rw") for c in ("sh_x", "sh_y", "dot_x", "dot_y", "vx", "vy")
]
NAMES = ["dot_seen", "dot_found", "dot_u", "dot_v", "dot_du", "dot_dv"] + [
    f"{s}_{c}" for s in SLOTS for c in _SLOT_COLS
]

# raw per-slot numbers kept per pose frame, before they are made relative to the dot
# present, foot x, foot y, body height px, shoulder mid x, y,
# left wrist x, y, seen, right wrist x, y, seen
_RAW = 12


def step_frames(start: int, end: int, fps: float) -> np.ndarray:
    """The video frame each step reads: step k is at time k / STEP_HZ from frame 0."""
    n = int(np.floor((end - 1) / fps * STEP_HZ)) + 1
    f = np.minimum(np.round(np.arange(n) * fps / STEP_HZ).astype(int), end - 1)
    return f[f >= start]


def _slot_people(people: list[dict]) -> list[dict | None]:
    on = [q for q in people if q.get("foot_m") is not None and _in_play_area(q["foot_m"])]
    out: list[dict | None] = [None] * 4
    for first, sign in [(0, -1), (2, 1)]:  # near side (y < 0), then far side
        side = [q for q in on if (q["foot_m"][1] < 0) == (sign < 0)]
        mid = (0.0, sign * COURT_LENGTH_M / 4)
        side = sorted(side, key=lambda q: np.hypot(*np.subtract(q["foot_m"], mid)))
        for j, q in enumerate(sorted(side[:2], key=lambda q: q["foot_m"][0])):
            out[first + j] = q
    return out


def _raw(q: dict) -> np.ndarray:
    kp = np.asarray(q["kpts"], np.float32)
    x1, y1, x2, y2 = q["box"]
    r = np.zeros(_RAW, np.float32)
    r[0] = 1.0
    r[1:3] = q["foot_m"]
    r[3] = max(y2 - y1, 1.0)
    sh = kp[list(_SHOULDERS)]
    ok = sh[:, 2] >= _MIN_KPT_CONF
    r[4:6] = sh[ok, :2].mean(0) if ok.any() else ((x1 + x2) / 2, y1 + 0.2 * (y2 - y1))
    for k, w in enumerate(_WRISTS):
        if kp[w, 2] >= _MIN_KPT_CONF:
            r[6 + 3 * k : 9 + 3 * k] = (kp[w, 0], kp[w, 1], 1.0)
    return r


def _pose_raw(doc: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pose frame numbers, per pose frame x slot the raw numbers, and the tracker ids."""
    poses = doc["poses"]
    pf = np.array([p["frame"] for p in poses], int)
    raw = np.zeros((len(poses), 4, _RAW), np.float32)
    ids = np.full((len(poses), 4), -1, int)
    for i, p in enumerate(poses):
        for s, q in enumerate(_slot_people(p["people"])):
            if q is not None:
                raw[i, s] = _raw(q)
                ids[i, s] = q.get("id") if q.get("id") is not None else -2 - s
    return pf, raw, ids


def _at_steps(pf, raw, ids, frames) -> np.ndarray:
    """Raw slot numbers at each step frame: in a straight line between the pose frames around
    it when the same person is in the slot in both (and wrists seen in both), else the nearest."""
    i1 = np.clip(np.searchsorted(pf, frames, side="left"), 0, len(pf) - 1)
    i0 = np.clip(i1 - 1, 0, len(pf) - 1)
    i0 = np.where(pf[i1] == frames, i1, i0)
    span = np.maximum(pf[i1] - pf[i0], 1)
    w = np.clip((frames - pf[i0]) / span, 0, 1)[:, None, None]
    a, b = raw[i0], raw[i1]
    out = np.where(w < 0.5, a, b).copy()
    same = (ids[i0] == ids[i1]) & (ids[i0] != -1)
    mix = a * (1 - w) + b * w
    out[same] = mix[same]
    for k in range(2):  # a wrist seen on one side only: keep the nearest value
        okc = 8 + 3 * k
        both = same & (a[..., okc] > 0) & (b[..., okc] > 0)
        cols = slice(6 + 3 * k, 9 + 3 * k)
        near = np.where(w < 0.5, a, b)[..., cols]
        out[..., cols] = np.where(both[..., None], mix[..., cols], near)
    return out


def _dots(doc: dict, frames: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """Dot columns per step, and the dot in pixels (nan if none)."""
    sh = doc["shuttle"]
    start = doc["video"]["start_frame"]
    x0, y0, w, h = box
    cols = np.zeros((len(frames), 6), np.float32)
    px = np.full((len(frames), 2), np.nan, np.float32)
    for k, f in enumerate(frames):
        i = f - start
        if 0 <= i < len(sh["frame"]) and sh["source"][i] != "none" and sh["x_px"][i] is not None:
            px[k] = (sh["x_px"][i], sh["y_px"][i])
            cols[k, 0] = 1.0
            cols[k, 1] = float(sh["source"][i] == "tracknet")  # seen by the tracker, not made up
            cols[k, 2:4] = ((px[k, 0] - x0) / w, (px[k, 1] - y0) / h)
            if k and cols[k - 1, 0]:
                cols[k, 4:6] = np.clip(cols[k, 2:4] - cols[k - 1, 2:4], -0.5, 0.5)
    return cols, px


def features(doc: dict) -> tuple[np.ndarray, np.ndarray]:
    """(steps x len(NAMES)) float32 array, and the video frame each step reads."""
    v = doc["video"]
    frames = step_frames(v["start_frame"], v["end_frame"], v["fps"])
    court = CourtPlane.from_dict(doc["court"])
    dot, dot_px = _dots(doc, frames, _court_box(court))
    r = _at_steps(*_pose_raw(doc), frames)  # steps x 4 x _RAW

    present = r[..., 0]
    h = np.maximum(r[..., 3], 1.0)
    per = [
        present,
        r[..., 1] / (COURT_WIDTH_M / 2),
        r[..., 2] / (COURT_LENGTH_M / 2),
        present * r[..., 3] / v["height"],
    ]
    for k in range(2):
        wx, wy, ok = r[..., 6 + 3 * k], r[..., 7 + 3 * k], r[..., 8 + 3 * k] * present
        per += [ok * (wx - r[..., 4]) / h, ok * (wy - r[..., 5]) / h]
        has_dot = ok * dot[:, :1]
        dx = np.nan_to_num((wx - dot_px[:, :1]) / h)
        dy = np.nan_to_num((wy - dot_px[:, 1:]) / h)
        per += [
            has_dot * np.clip(dx, -_MAX_DOT_DIST, _MAX_DOT_DIST),
            has_dot * np.clip(dy, -_MAX_DOT_DIST, _MAX_DOT_DIST),
        ]
        okp = np.vstack([ok[:1] * 0, ok[1:] * ok[:-1]])
        vx = np.vstack([wx[:1] * 0, np.diff(wx, axis=0)]) / h
        vy = np.vstack([wy[:1] * 0, np.diff(wy, axis=0)]) / h
        per += [okp * np.clip(vx, -1, 1), okp * np.clip(vy, -1, 1)]
    slots = np.stack(per, axis=2).reshape(len(frames), -1)
    out = np.concatenate([dot, slots], axis=1).astype(np.float32)
    assert out.shape[1] == len(NAMES)
    return out, frames


def hit_targets(frames: np.ndarray, fps: float, rallies, sigma_steps: float = 1.0):
    """Per step: a bump (1 at the step nearest a labelled hit, falling off over sigma_steps),
    and a mask of the steps that are labelled (serve - 1 s to rally end + 1 s; outside rallies
    nobody labelled hits, and people pass the shuttle back with their rackets)."""
    t = frames / fps
    y = np.zeros(len(frames), np.float32)
    mask = np.zeros(len(frames), np.float32)
    step_s = 1.0 / STEP_HZ
    for hits, end in rallies:
        mask[(t >= hits[0] / fps - 1.0) & (t <= end / fps + 1.0)] = 1.0
        for f in hits:
            d = (t - f / fps) / step_s
            y = np.maximum(y, np.exp(-0.5 * (d / sigma_steps) ** 2))
    return y, mask


def peaks(p: np.ndarray, frames: np.ndarray, cutoff: float, min_gap_steps: int) -> list[int]:
    """Frames of the local highs of p above cutoff, highest first, no two closer than
    min_gap_steps. The frame is placed between steps by a parabola through the high and its
    two neighbours."""
    cand = [
        k for k in range(len(p))
        if p[k] >= cutoff and (k == 0 or p[k] >= p[k - 1]) and (k == len(p) - 1 or p[k] > p[k + 1])
    ]  # fmt: skip
    kept: list[int] = []
    for k in sorted(cand, key=lambda k: -p[k]):
        if all(abs(k - j) >= min_gap_steps for j in kept):
            kept.append(k)
    out = []
    for k in sorted(kept):
        f = float(frames[k])
        if 0 < k < len(p) - 1:
            a, b, c = p[k - 1], p[k], p[k + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den < 0 else 0.0
            f += float(np.clip(off, -0.5, 0.5)) * (frames[k + 1] - frames[k - 1]) / 2
        out.append(int(round(f)))
    return out


def slot_people(doc: dict, frames: np.ndarray) -> list[list[tuple[int, int] | None]]:
    """Per step: for each of the 4 player places (SLOTS), (pose index, person index) of the
    person in it on the body-point frame nearest the step, or None. Lets a place the detector
    scores be traced back to a person (and so to a followed player)."""
    poses = doc["poses"]
    pf = np.array([p["frame"] for p in poses], int)
    per_pose = []
    for p in poses:
        chosen = _slot_people(p["people"])
        ids = {id(q): j for j, q in enumerate(p["people"])}
        per_pose.append([None if q is None else ids[id(q)] for q in chosen])
    idx = np.clip(np.searchsorted(pf, frames), 0, len(pf) - 1)
    prev = np.clip(idx - 1, 0, len(pf) - 1)
    idx = np.where(np.abs(pf[prev] - frames) < np.abs(pf[idx] - frames), prev, idx)
    return [[None if j is None else (int(i), j) for j in per_pose[i]] for i in idx]
