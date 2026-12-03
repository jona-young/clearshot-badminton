"""Shot type per hit (clear, lift, drop, block, net shot, smash, net kill, drive, push).

A small network reads 50 numbers per hit, all from what the pipeline already has:
  time     2   seconds to the next hit (or the rally end), and whether it is the rally's last hit
  flight  16   the hit's fitted 3D flight (match_build._fit_after, pulled toward the who-hit pick's
               feet), turned so the hitter is on the near side: start, speed, angle, peak, net
               height, end, how far it is from the dots
  swing   10   the hitter's racket arm at the hit (body points): wrist above shoulder / nose,
               reach, wrist speed, backswing
  places   4   how far the hitter and the next hitter stand from the net (m)
  toes    18   front and back toe distance from the net (26-point body tracker, Halpe26) of the
               who-hit pick and of the next hit's pick, at the hit, 0.25 s and 0.5 s after
Trained on the hand-labelled shot types of the training matches (bench/shot_table.py builds the
same numbers for the labelled hits; bench/shot_train.py trains and saves weights/shot_type.pt).
Serves are not typed here (match_build fills them in); unsure labels are left out of training.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TYPES = ["clear", "lift", "drop", "block", "net_shot", "smash", "net_kill", "drive", "push"]
MODEL = "shot_type.pt"
MODEL_INFO = [
    {"name": "Clearshot shot type model", "weights": MODEL, "license": "own"},
    {"name": "RTMPose-m Halpe26", "weights": "rtmpose-m halpe26 256x192", "license": "Apache-2.0"},
]
SEEDS = 5

# ---- flight -----------------------------------------------------------------------------------
FLIGHT = [
    "ok", "start_x", "start_y", "start_z", "speed", "vx", "vy", "vz", "angle",
    "peak", "climb", "net", "end_y", "end_z", "end_fall", "rmse",
]  # fmt: skip


def flight_numbers(fit, t_last: float, feet_y: float | None) -> list[float]:
    """The FLIGHT numbers of a fitted flight (zeros without one). t_last: seconds from the hit to
    the last dot the fit used; feet_y: the hitter's feet (court y), to tell the hitter's side."""
    from clearshot.physics.fit import fly

    if fit is None or t_last <= 0:
        return [0.0] * len(FLIGHT)
    ts = np.linspace(0, t_last, max(2, int(t_last * 120) + 1))
    pos = fly(fit.p0, fit.v0, fit.k, ts)
    s = -1.0 if (feet_y if feet_y is not None else fit.p0[1]) > 0 else 1.0
    pos = pos * np.array([s, s, 1.0])
    v0 = fit.v0 * np.array([s, s, 1.0])
    speed = float(np.linalg.norm(v0))
    angle = float(np.degrees(np.arctan2(v0[2], np.hypot(v0[0], v0[1]))))
    cross = np.flatnonzero((pos[:-1, 1] < 0) & (pos[1:, 1] >= 0))
    net = float(pos[cross[0], 2]) if len(cross) else 0.0
    v_end = (pos[-1] - pos[-2]) / (ts[-1] - ts[-2])
    return [
        1.0, *pos[0].tolist(), speed, *v0.tolist(), angle,
        float(pos[:, 2].max()), float(pos[:, 2].max() - pos[0, 2]), net,
        float(pos[-1, 1]), float(pos[-1, 2]), float(v_end[2]), float(fit.rmse_px),
    ]  # fmt: skip


# ---- swing ------------------------------------------------------------------------------------
SWING = [
    "found", "wrist_shldr", "wrist_nose", "elbow_shldr", "wrist_side", "reach",
    "up_speed", "speed", "back_up", "backswing",
]  # fmt: skip
NOSE, SHOULDER, ELBOW, WRIST, HIP = 0, (5, 6), (7, 8), (9, 10), (11, 12)
BEFORE_S, AFTER_S, BACK_S = 0.15, 0.1, 0.3
LOOK_S = 0.1  # the dot nearest the hit is looked for this long either side


class Swing:
    """The hitter's racket arm at a hit: the person on the hitter's side of the net whose wrist
    is nearest the dot (in their own box heights)."""

    def __init__(self, poses: list[dict], x, y, vis, fps: float) -> None:
        self.poses = {p["frame"]: p["people"] for p in poses}
        self.keys = np.array(sorted(self.poses))
        self.x, self.y, self.vis, self.fps = x, y, vis, fps

    def _people(self, frame: float) -> list[dict]:
        return self.poses[int(self.keys[np.argmin(np.abs(self.keys - frame))])]

    def _same(self, frame: float, pid: int) -> np.ndarray | None:
        for q in self._people(frame):
            if q["id"] == pid:
                return np.array(q["kpts"], float)
        return None

    def _dot(self, f: int) -> np.ndarray | None:
        span = round(LOOK_S * self.fps)
        for d in sorted(range(-span, span + 1), key=abs):
            g = f + d
            if 0 <= g < len(self.vis) and self.vis[g]:
                return np.array([self.x[g], self.y[g]])
        return None

    def __call__(self, f: int, near: bool) -> list[float]:
        zero = [0.0] * len(SWING)
        if not len(self.keys):
            return zero
        dot = self._dot(f)
        if dot is None:
            return zero
        best, best_d = None, np.inf
        for q in self._people(f):
            if not q.get("on_court") or (q["foot_m"][1] > 0) == near:
                continue
            k = np.array(q["kpts"], float)
            hgt = max(q["box"][3] - q["box"][1], 1.0)
            d = min(np.linalg.norm(k[w, :2] - dot) for w in WRIST) / hgt
            if d < best_d:
                best, best_d = q, d
        if best is None:
            return zero
        k = np.array(best["kpts"], float)
        hgt = best["box"][3] - best["box"][1]
        if hgt <= 0:
            return zero
        arm = int(np.argmin([np.linalg.norm(k[w, :2] - dot) for w in WRIST]))
        s, e, w = SHOULDER[arm], ELBOW[arm], WRIST[arm]
        hips_x = (k[HIP[0], 0] + k[HIP[1], 0]) / 2

        def up(a, b) -> float:  # a above b, in box heights
            return float((b[1] - a[1]) / hgt)

        def wrist_at(t: float) -> np.ndarray | None:
            kk = self._same(f + t * self.fps, best["id"])
            return None if kk is None else kk[w, :2]

        before, after, back = wrist_at(-BEFORE_S), wrist_at(AFTER_S), wrist_at(-BACK_S)
        up_speed = speed = back_up = backswing = 0.0
        if before is not None and after is not None:
            d = (after - before) / hgt / (BEFORE_S + AFTER_S)
            up_speed, speed = float(-d[1]), float(np.linalg.norm(d))
        if back is not None:
            back_up = float((k[s, 1] - back[1]) / hgt)
            backswing = float(np.linalg.norm(k[w, :2] - back) / hgt)
        return [
            1.0, up(k[w], k[s]), up(k[w], k[NOSE]), up(k[e], k[s]),
            float(abs(k[w, 0] - hips_x) / hgt), float(np.linalg.norm(k[w, :2] - k[s, :2]) / hgt),
            up_speed, speed, back_up, backswing,
        ]  # fmt: skip


# ---- places -----------------------------------------------------------------------------------
HALF_M = 6.7  # the hit detector stores feet as a share of half the court's length


class Places:
    """How far the hitter and the next hitter stand from the net, from the hit detector's
    per-step numbers: on the given side, the place whose wrist is nearest the dot."""

    def __init__(self, doc: dict) -> None:
        from clearshot.hit_detect.features import NAMES, features

        self.x, self.frames = features(doc)
        self.n_dot = 6
        self.w = (len(NAMES) - self.n_dot) // 4

    def _cols(self, slot: int) -> slice:
        return slice(self.n_dot + slot * self.w, self.n_dot + (slot + 1) * self.w)

    def _nearest(self, row: np.ndarray, side: int) -> int | None:
        if row[0] == 0:
            return None
        best, best_d = None, np.inf
        for s in (2 * side, 2 * side + 1):
            c = row[self._cols(s)]
            if c[0] == 0:
                continue
            for w in (4, 10):  # per wrist: ..., dot_x, dot_y at w+2, w+3; height at 3
                dx, dy = c[w + 2], c[w + 3]
                d = np.hypot(dx, dy) * c[3]
                if (dx or dy) and d < best_d:
                    best, best_d = s, d
        return best

    def _step(self, f: int) -> int:
        return int(np.clip(np.searchsorted(self.frames, f), 0, len(self.frames) - 1))

    def _at(self, f: int, side: int) -> list[float]:
        k = self._step(f)
        for dk in (0, -1, 1, -2, 2):
            kk = min(max(k + dk, 0), len(self.x) - 1)
            s = self._nearest(self.x[kk], side)
            if s is not None:
                return [1.0, abs(float(self.x[k, self._cols(s)][2])) * HALF_M]
        return [0.0, 0.0]

    def __call__(self, f: int, near: bool, nxt: int | None) -> list[float]:
        side = 0 if near else 1
        there = [0.0, 0.0] if nxt is None else self._at(nxt, 1 - side)
        return self._at(f, side) + there


# ---- toes -------------------------------------------------------------------------------------
MOMENTS = (0.0, 0.25, 0.5)
TOES = (20, 22), (21, 23)  # Halpe26: left big + small toe, right big + small toe
TOE_SCORE = 0.3
FOLLOW_IOU = 0.3

Pick = tuple[int, list[float]]  # (body-point frame, box) of the who-hit pick at a hit


def _follow(poses, pf, start: Pick, target: float) -> Pick:
    """The picked box followed forward through the body-point frames by box overlap, up to
    `target` (as hit_names.hitter_boxes)."""
    from clearshot.phase0.pose import iou_matrix

    i = int(np.argmin(np.abs(pf - start[0])))
    box = start[1]
    while i + 1 < len(poses) and pf[i + 1] <= target and poses[i + 1]["people"]:
        bs = np.array([q["box"] for q in poses[i + 1]["people"]], float)
        ov = iou_matrix(np.array([box], float), bs)[0]
        if ov.max() < FOLLOW_IOU:
            break
        i += 1
        box = poses[i]["people"][int(ov.argmax())]["box"]
    return int(pf[i]), box


def toe_numbers(
    video: Path, poses: list[dict], court, fps: float, picks: list[tuple[Pick | None, Pick | None]],
    device: str = "cuda",
) -> list[list[float]]:  # fmt: skip
    """Per hit, 18 numbers: for each moment (MOMENTS), [found, front, back] of the hitter's toes
    then of the next hitter's: distance from the net in m. picks: per hit, (hitter's pick, next
    hit's pick)."""
    import cv2

    from clearshot.phase0.pose import PoseEstimator, _session
    from clearshot.weights import weight_path

    class Halpe(PoseEstimator):
        def __init__(self) -> None:
            self.session = _session(weight_path("rtmpose_m_halpe26", "model.onnx"), device)
            self.input_name = self.session.get_inputs()[0].name

    pf = np.array([p["frame"] for p in poses])
    out = [[0.0] * 18 for _ in picks]
    jobs: dict[int, list[tuple[int, int, list[float]]]] = {}
    for n, pair in enumerate(picks):
        for which, pk in enumerate(pair):
            if pk is None:
                continue
            for mi, dt in enumerate(MOMENTS):
                fr, b = _follow(poses, pf, pk, pk[0] + dt * fps) if dt else pk
                jobs.setdefault(fr, []).append((n, 6 * mi + 3 * which, b))
    if not jobs:
        return out
    halpe = Halpe()
    cap = cv2.VideoCapture(str(video))
    pos = -(10**9)
    for g in sorted(jobs):
        if 0 < g - pos <= 120:
            while pos < g - 1:
                cap.grab()
                pos += 1
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, g)
        ok, img = cap.read()
        pos = g
        if not ok:
            continue
        kps, scs = halpe(img, np.array([b for _, _, b in jobs[g]], np.float32))
        for (n, at, _), kp, sc in zip(jobs[g], kps, scs, strict=True):
            feet = []
            for ids in TOES:
                tt = [kp[i] for i in ids if sc[i] >= TOE_SCORE]
                if tt:
                    feet.append(min(abs(court.to_court(np.array(tt, float))[:, 1])))
            if feet:
                out[n][at : at + 3] = [1.0, min(feet), max(feet)]
    cap.release()
    return out


# ---- all together -----------------------------------------------------------------------------
N_NUMBERS = 2 + len(FLIGHT) + len(SWING) + 4 + 18


@dataclass
class HitIn:
    """One hit, with what the numbers need."""

    frame: int
    near: bool  # hitter on the near side of the net
    until: int  # the next hit's frame, or the rally end
    last: bool  # the rally's last hit
    fit: object | None  # the flight fitted after the hit (physics.fit.FitResult)
    t_last: float  # seconds from the hit to the last dot that fit used
    feet_y: float | None  # the hitter's feet, court y
    pick: Pick | None  # the who-hit pick at this hit
    next_pick: Pick | None  # and at the next hit


def numbers(
    doc: dict, video: Path, court, hits: list[HitIn], x, y, vis, device: str = "cuda",
    progress: Callable[[str], None] | None = None,
) -> np.ndarray:  # fmt: skip
    """(hits x N_NUMBERS) float32, the model's inputs."""
    fps = doc["video"]["fps"]
    swing = Swing(doc["poses"], x, y, vis, fps)
    places = Places(doc)
    toes = toe_numbers(
        video, doc["poses"], court, fps, [(h.pick, None if h.last else h.next_pick) for h in hits],
        device,
    )  # fmt: skip
    rows = []
    for h, tz in zip(hits, toes, strict=True):
        rows.append(
            [(h.until - h.frame) / fps, float(h.last)]
            + flight_numbers(h.fit, h.t_last, h.feet_y)
            + swing(h.frame, h.near)
            + places(h.frame, h.near, None if h.last else h.until)
            + tz
        )
    if progress:
        progress(f"shot type numbers for {len(rows)} hits")
    return np.array(rows, np.float32).reshape(-1, N_NUMBERS)


class ShotTypeModel:
    """SEEDS small networks (2 hidden layers) on standardised numbers; their chances averaged."""

    def __init__(self, mu: np.ndarray, sd: np.ndarray, states: list[dict]) -> None:
        self.mu, self.sd, self.states = mu, sd, states

    @staticmethod
    def net(n_in: int):
        from torch import nn

        return nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, len(TYPES)),
        )  # fmt: skip

    @classmethod
    def train(cls, xa: np.ndarray, ya: np.ndarray, device: str = "cuda") -> ShotTypeModel:
        import torch
        from torch import nn

        mu, sd = xa.mean(0), xa.std(0) + 1e-6
        ta = torch.tensor((xa - mu) / sd, device=device)
        tya = torch.tensor(ya, device=device)
        counts = np.bincount(ya, minlength=len(TYPES)).astype(np.float32)
        w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(TYPES), 0)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device).clamp(max=10))
        states = []
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            net = cls.net(xa.shape[1]).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
            for _ in range(300):
                net.train()
                perm = torch.randperm(len(ta), device=device)
                for i in range(0, len(ta), 64):
                    b = perm[i : i + 64]
                    opt.zero_grad()
                    loss_fn(net(ta[b]), tya[b]).backward()
                    opt.step()
            states.append({k: v.cpu() for k, v in net.state_dict().items()})
        return cls(mu, sd, states)

    def chances(self, xb: np.ndarray, device: str = "cuda") -> np.ndarray:
        import torch

        tb = torch.tensor((xb - self.mu) / self.sd, device=device, dtype=torch.float32)
        out = []
        for st in self.states:
            net = self.net(xb.shape[1]).to(device)
            net.load_state_dict(st)
            net.eval()
            with torch.no_grad():
                out.append(torch.softmax(net(tb), 1).cpu().numpy())
        return np.mean(out, 0)

    def predict(self, xb: np.ndarray, device: str = "cuda") -> list[str]:
        if not len(xb):
            return []
        return [TYPES[i] for i in self.chances(xb, device).argmax(1)]

    def save(self, path: Path) -> None:
        import torch

        torch.save({"mu": self.mu, "sd": self.sd, "states": self.states, "types": TYPES}, path)

    @classmethod
    def load(cls, path: Path) -> ShotTypeModel:
        import torch

        d = torch.load(path, map_location="cpu", weights_only=False)
        assert d["types"] == TYPES, "shot type model trained on other types"
        return cls(d["mu"], d["sd"], d["states"])
