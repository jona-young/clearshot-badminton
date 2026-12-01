"""Which of the two players on the hitting side made a hit.

Given a hit (its frame and side of the net), the two followed players on that side are the
candidates. For each one the model sees CLUES at K moments from WINDOW_S before the hit to
WINDOW_S after it, plus whether they have the wrist nearest the shuttle at the hit. The same
small network scores each candidate; the higher score is the hitter. Scoring each player on
their own (rather than "left vs right") means the model can't learn which side of the court
usually hits.

Clues per moment (body sizes in the picture differ, so distances are in body heights):
  seen            the player is followed at that moment (0/1)
  wrist_dot       distance from the wrist nearest the shuttle to the shuttle (capped)
  wrist_speed     how fast that wrist moves (body heights per second, capped)
  wrist_up        how high the higher wrist is above the shoulders
  dot_dx, dot_dy  where the shuttle is from the middle of the player's box (capped)
  dot_seen        the shuttle is seen at that moment (0/1)

A player not followed at a moment is taken from the nearest body-point frame (either side,
within GAP_FILL_S) where they are followed: their box and wrists from there, against the
shuttle at that moment. Without this every clue stayed 0, and wrist_dot 0 reads as "wrist on
the shuttle", so a player with no box was often picked. Full run, BR09-12 (corner
filming): 1,013 -> 1,016 hits with the right name (5 fixed, 2 broken).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

WINDOW_S = 0.3
K = 7
CLUES = ["seen", "wrist_dot", "wrist_speed", "wrist_up", "dot_dx", "dot_dy", "dot_seen"]
N_IN = K * len(CLUES) + 1  # + nearest wrist at the hit
_WRISTS, _SHOULDERS = (9, 10), (5, 6)
_MIN_CONF = 0.3
_CAP = 3.0
GAP_FILL_S = 0.75  # how far in time to look for a missing player (flat from 0.3 s)


def _dot(doc: dict, f: int):
    sh = doc["shuttle"]
    i = f - doc["video"]["start_frame"]
    if 0 <= i < len(sh["frame"]) and sh["source"][i] != "none" and sh["x_px"][i] is not None:
        return np.array([sh["x_px"][i], sh["y_px"][i]])
    return None


def _wrists(q: dict) -> list[np.ndarray]:
    kp = q.get("kpts")
    if kp is None:
        return []
    return [np.array(kp[w][:2]) for w in _WRISTS if kp[w][2] >= _MIN_CONF]


NEARBY_POSES = 3  # body-point frames either side to look for a player not followed at the hit


def candidates(
    poses: list[dict], tracks: list[dict], f: int, near: bool, limit: int | None = 2
) -> list[int]:
    """The followed player numbers on that side of the net around frame f: those on the
    body-point frame nearest f, then (when a player isn't followed right then: lunging,
    jumping) those on the frames just around it, until there are two. At most `limit` (None:
    all found; the which-of-2 model scores each on their own, so 1 or 3 work too)."""
    pf = np.array([p["frame"] for p in poses])
    i0 = int(np.argmin(np.abs(pf - f)))
    out: list[int] = []
    for d in sorted(range(-NEARBY_POSES, NEARBY_POSES + 1), key=abs):
        i = i0 + d
        if not 0 <= i < len(poses):
            continue
        people = poses[i]["people"]
        for j, k in tracks[i].items():
            if (people[j]["foot_m"][1] < 0) == near and k not in out:
                out.append(k)
        if len(out) >= 2:
            break
    return out[:limit] if limit else out


SIDE_S = 2.0  # a side's two numbers: the two followed most on it within this many seconds
FILL_GATE_M = 1.0  # a missing player may be this far from where they were last followed ...
FILL_SPEED_MS = 5.0  # ... plus this much per second since then
FILL_MAX_M = 4.0


def _side_numbers(poses, tracks, f, near, fps):
    """The hitting side's two numbers (followed most on it within SIDE_S of f), and the
    body-point frames (indices) where each is followed within that time."""
    pf = np.array([p["frame"] for p in poses])
    span = np.flatnonzero(np.abs(pf - f) <= SIDE_S * fps)
    count: dict[int, int] = {}
    for i in span:
        for j, k in tracks[i].items():
            if (poses[i]["people"][j]["foot_m"][1] < 0) == near:
                count[k] = count.get(k, 0) + 1
    side = sorted(count, key=count.get, reverse=True)[:2]
    seen = {k: np.array([i for i in span if k in tracks[i].values()]) for k in side}
    return side, seen


def fill_at_hit(
    poses: list[dict], tracks: list[dict], f: int, near: bool, fps: float
) -> list[dict]:
    """The tracks with the hitting side's missing players filled in around a hit at frame f.

    The follower sometimes leaves a player's number unused for a moment around a hit (a lunge
    or jump moved them too far, too fast). Here, on each body-point frame within WINDOW_S
    (plus NEARBY_POSES frames) of the hit, a number of that side that nobody has is given to
    the person not followed on that frame, on that side of the net, standing nearest to where
    that number was followed closest in time (within FILL_GATE_M + FILL_SPEED_MS per second).
    Only those frames change, in a copy; the follower's own numbers are never changed."""
    pf = np.array([p["frame"] for p in poses])
    side, seen = _side_numbers(poses, tracks, f, near, fps)
    i0 = int(np.argmin(np.abs(pf - f)))
    reach = round(WINDOW_S * fps / max(np.median(np.diff(pf)), 1)) + NEARBY_POSES
    out = list(tracks)
    for i in range(max(i0 - reach, 0), min(i0 + reach + 1, len(poses))):
        missing = [k for k in side if k not in tracks[i].values() and len(seen[k])]
        if not missing:
            continue
        people = poses[i]["people"]
        free = [
            j for j, q in enumerate(people)
            if j not in tracks[i] and q.get("foot_m") is not None
            and (q["foot_m"][1] < 0) == near
        ]  # fmt: skip
        pairs = []
        for k in missing:
            last = seen[k][np.argmin(np.abs(seen[k] - i))]
            j_last = next(j for j, kk in tracks[last].items() if kk == k)
            at = np.asarray(poses[last]["people"][j_last]["foot_m"], float)
            gate = min(FILL_GATE_M + FILL_SPEED_MS * abs(pf[i] - pf[last]) / fps, FILL_MAX_M)
            for j in free:
                d = float(np.linalg.norm(np.asarray(people[j]["foot_m"], float) - at))
                if d <= gate:
                    pairs.append((d, k, j))
        new = dict(tracks[i])
        for _, k, j in sorted(pairs):
            if k not in new.values() and j not in new:
                new[j] = k
        out[i] = new
    return out


LOOK_REACH = 1.5  # a missing player is looked for this many of their body heights away
LOOK_MIN = 0.7  # and must look this alike (fingerprint cosine) to who they were


def fill_by_look(
    poses: list[dict], tracks: list[dict], f: int, near: bool, fps: float, look
) -> list[dict]:
    """Like fill_at_hit, for players whose feet seem far from where they were (mid-jump the
    feet are in the air, so they seem metres away, often sideways or across the net): on each
    body-point frame around the hit, a number of the hitting side that nobody has goes to the
    person not followed on that frame, within LOOK_REACH body heights in the picture of where
    that number was followed closest in time, who looks most like them (look(frame, box) ->
    fingerprint of length 1, e.g. the look model; at least LOOK_MIN alike)."""
    pf = np.array([p["frame"] for p in poses])
    side, seen = _side_numbers(poses, tracks, f, near, fps)
    i0 = int(np.argmin(np.abs(pf - f)))
    reach = round(WINDOW_S * fps / max(np.median(np.diff(pf)), 1)) + NEARBY_POSES
    out = list(tracks)
    ref: dict[int, tuple] = {}
    for i in range(max(i0 - reach, 0), min(i0 + reach + 1, len(poses))):
        missing = [k for k in side if k not in tracks[i].values() and len(seen[k])]
        free = [j for j in range(len(poses[i]["people"])) if j not in tracks[i]]
        if not missing or not free:
            continue
        new = dict(tracks[i])
        for k in missing:
            last = seen[k][np.argmin(np.abs(seen[k] - i))]
            j_last = next(j for j, kk in tracks[last].items() if kk == k)
            box = np.asarray(poses[last]["people"][j_last]["box"], float)
            if k not in ref or ref[k][0] != last:
                ref[k] = (last, look(int(pf[last]), box))
            h = box[3] - box[1]
            mid = (box[:2] + box[2:]) / 2
            best, best_j = LOOK_MIN, None
            for j in free:
                if j in new:
                    continue
                b = np.asarray(poses[i]["people"][j]["box"], float)
                if np.linalg.norm((b[:2] + b[2:]) / 2 - mid) > LOOK_REACH * h:
                    continue
                sim = float(np.dot(look(int(pf[i]), b), ref[k][1]))
                if sim > best:
                    best, best_j = sim, j
            if best_j is not None:
                new[best_j] = k
        out[i] = new
    return out


def _nearest_followed(pf, tracks, number, g, i, max_frames):
    """(index, person) of the body-point frame nearest frame g, either side and within
    max_frames, where `number` is followed; (i, None) if none."""
    n = int(max_frames) + 2
    for ii in sorted(range(max(0, i - n), min(len(pf), i + n + 1)), key=lambda ii: (abs(pf[ii] - g), ii)):
        if abs(pf[ii] - g) > max_frames:
            break
        jj = next((jj for jj, k in tracks[ii].items() if k == number), None)
        if jj is not None:
            return ii, jj
    return i, None


def clues(doc: dict, tracks: list[dict], number: int, f: int, pose_frames=None) -> np.ndarray:
    """K x len(CLUES) for one followed player around a hit at frame f."""
    poses = doc["poses"]
    fps = doc["video"]["fps"]
    pf = pose_frames if pose_frames is not None else np.array([p["frame"] for p in poses])
    out = np.zeros((K, len(CLUES)), np.float32)
    prev = None  # (time, wrist position, body height) at the previous moment
    for t, off in enumerate(np.linspace(-WINDOW_S, WINDOW_S, K)):
        g = int(round(f + off * fps))
        i = int(np.argmin(np.abs(pf - g)))
        j = next((j for j, k in tracks[i].items() if k == number), None)
        dot = _dot(doc, g)
        out[t, 6] = float(dot is not None)
        if j is None:
            i, j = _nearest_followed(pf, tracks, number, g, i, GAP_FILL_S * fps)
        if j is None:
            prev = None
            continue
        q = poses[i]["people"][j]
        x1, y1, x2, y2 = q["box"]
        h = max(y2 - y1, 1.0)
        out[t, 0] = 1.0
        wr = _wrists(q)
        kp = q.get("kpts")
        sh = [kp[s][1] for s in _SHOULDERS if kp[s][2] >= _MIN_CONF] if kp else []
        if wr and sh:
            out[t, 3] = np.clip((np.mean(sh) - min(w[1] for w in wr)) / h, -1, 1)
        if dot is not None:
            out[t, 4] = np.clip((dot[0] - (x1 + x2) / 2) / h, -_CAP, _CAP)
            out[t, 5] = np.clip((dot[1] - (y1 + y2) / 2) / h, -_CAP, _CAP)
        if wr:
            w = min(wr, key=lambda w: np.inf if dot is None else np.hypot(*(w - dot)))
            if dot is not None:
                out[t, 1] = min(np.hypot(*(w - dot)) / h, _CAP)
            else:
                out[t, 1] = _CAP
            if prev is not None and pf[i] != prev[0]:  # a filled moment may reuse the last frame
                dt = max(abs(pf[i] - prev[0]) / fps, 1e-3)
                out[t, 2] = min(np.hypot(*(w - prev[1])) / h / dt, 20.0) / 20.0
            prev = (pf[i], w, h)
        else:
            out[t, 1] = _CAP
            prev = None
    return out


def pair_inputs(doc: dict, tracks: list[dict], numbers: list[int], f: int, pose_frames=None):
    """N_IN numbers per candidate: their clues, flattened, and whether they have the wrist
    nearest the shuttle at the hit (the middle moment)."""
    cl = [clues(doc, tracks, k, f, pose_frames) for k in numbers]
    mid = K // 2
    d = [c[mid, 1] if c[mid, 0] else np.inf for c in cl]
    best = int(np.argmin(d)) if np.isfinite(min(d)) else -1
    return np.stack(
        [np.concatenate([c.ravel(), [float(n == best)]]) for n, c in enumerate(cl)]
    ).astype(np.float32)


class WhoNet(nn.Module):
    """Scores one candidate from their N_IN numbers; the same network scores both."""

    def __init__(self, width: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(N_IN, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, 1),
        )  # fmt: skip
        self.register_buffer("mean", torch.zeros(N_IN))
        self.register_buffer("std", torch.ones(N_IN))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: batch x 2 x N_IN -> batch x 2 scores."""
        return self.net((x - self.mean) / self.std).squeeze(-1)

    @torch.no_grad()
    def pick(self, pair: np.ndarray, device: str = "cpu") -> int:
        """Index (0 or 1) of the candidate more likely to have hit."""
        self.eval()
        s = self(torch.from_numpy(pair[None]).to(device))[0]
        return int(s.argmax())

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"width": self.width, "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> WhoNet:
        ck = torch.load(path, map_location=device, weights_only=True)
        net = cls(ck["width"])
        net.load_state_dict(ck["state"])
        return net.to(device)
