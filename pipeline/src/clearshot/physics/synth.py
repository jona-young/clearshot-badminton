"""Synthetic matches: plausible rallies of simulated shots, written as match JSON.

Uses:
  - test data for the web viewer before the real pipeline exists
  - ground truth for the 3D trajectory fit (stage 7): each shot's true p0/v0/k is in the JSON,
    and `shuttle_track` holds the same flights projected through the fake camera.

Shot styles below only generate realistic variety; they are not a shot classifier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

import clearshot
from clearshot.physics.camera import Camera
from clearshot.physics.flight import NET_HEIGHT_CENTRE_M, Flight, simulate

HALF_LEN = 6.7
HALF_W = {"singles": 2.59, "doubles": 3.05}
SHORT_SERVICE_M = 1.98
NET_CLEARANCE_M = 0.03
CEILING_M = 8.0  # many club gyms are lower than the 12 m BWF recommends


@dataclass(frozen=True)
class Style:
    speed: tuple[float, float]  # m/s
    elev_deg: tuple[float, float]
    hit_z: tuple[float, float]  # hit heights this style is played from
    depth: tuple[float, float]  # aimed landing distance from the net, m
    near_net_only: bool = False


STYLES: dict[str, Style] = {
    "clear": Style((24, 42), (30, 55), (1.8, 3.2), (4.5, 6.6)),
    "drop": Style((7, 14), (-15, 15), (1.8, 3.2), (0.6, 3.0)),
    "smash": Style((25, 55), (-25, -6), (2.2, 3.2), (1.5, 6.0)),
    "drive": Style((14, 28), (-3, 10), (0.9, 2.2), (2.5, 6.5)),
    "lift": Style((16, 32), (40, 70), (0.1, 1.3), (4.5, 6.6)),
    "net": Style((3, 7), (15, 60), (0.1, 1.4), (0.3, 2.2), near_net_only=True),
}
SERVES: dict[str, Style] = {
    "serve_low": Style((6, 10), (5, 25), (1.0, 1.1), (2.0, 2.8)),
    "serve_high": Style((24, 36), (40, 60), (1.0, 1.1), (5.5, 6.6)),
}


@dataclass
class SimShot:
    hitter_side: int  # -1 near, +1 far
    style: str
    flight: Flight
    t_end: float  # interception (next hit) or landing time, s from the hit
    final: bool


def _launch(rng, p0: np.ndarray, style: Style, half_w: float) -> np.ndarray:
    side = np.sign(p0[1]) or -1.0
    target = np.array([rng.uniform(-half_w, half_w), -side * rng.uniform(*style.depth)])
    d = target - p0[:2]
    az = math.atan2(d[1], d[0])
    el = math.radians(rng.uniform(*style.elev_deg))
    s = rng.uniform(*style.speed)
    return s * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def _crosses_net_cleanly(f: Flight, side: float) -> bool:
    c = f.net_crossing()
    if c is None or c[1] < NET_HEIGHT_CENTRE_M + NET_CLEARANCE_M:
        return False
    return np.sign(f.position(f.t_end)[1]) == -side


def _interception(rng, f: Flight, side: float) -> float | None:
    """When the receiver hits it: descending through a random height on their side."""
    h = rng.uniform(0.3, 2.9)
    t, p = f.sample(1 / 240)
    v = np.gradient(p[:, 2], t)
    ok = (np.sign(p[:, 1]) == -side) & (p[:, 2] <= h) & (v < 0) & (t >= 0.25)
    ok &= (np.abs(p[:, 0]) <= HALF_W["doubles"] + 0.5) & (np.abs(p[:, 1]) <= HALF_LEN + 0.8)
    idx = np.nonzero(ok)[0]
    return float(t[idx[0]]) if len(idx) else None


def _pick_style(rng, p0: np.ndarray) -> str:
    z, near_net = p0[2], abs(p0[1]) < 2.5
    names = [
        n
        for n, s in STYLES.items()
        if s.hit_z[0] <= z <= s.hit_z[1] and (near_net or not s.near_net_only)
    ]
    return str(rng.choice(names or ["lift"]))


def simulate_rally(rng, fmt: str, server_side: int, k: float, max_tries: int = 400):
    half_w = HALF_W[fmt]
    n_shots = int(rng.integers(1, 15))
    p0 = np.array(
        [
            rng.uniform(0.2, 1.5) * rng.choice([-1, 1]),
            server_side * rng.uniform(SHORT_SERVICE_M + 0.3, 3.5),
            rng.uniform(*SERVES["serve_low"].hit_z),
        ]
    )
    shots: list[SimShot] = []
    for i in range(n_shots):
        side = float(np.sign(p0[1]))
        final = i == n_shots - 1
        for _ in range(max_tries):
            name = str(rng.choice(list(SERVES))) if i == 0 else _pick_style(rng, p0)
            style = SERVES[name] if i == 0 else STYLES[name]
            f = simulate(p0, _launch(rng, p0, style, half_w), k=k)
            if not f.landed or not _crosses_net_cleanly(f, side) or f.peak_height() > CEILING_M:
                continue
            t_end = f.t_end if final else _interception(rng, f, side)
            if t_end is None:
                continue
            break
        else:
            break  # couldn't find a playable shot from here: end the rally early
        shots.append(SimShot(int(side), name, f, t_end, final))
        p0 = f.position(t_end)
    if shots and not shots[-1].final:  # ended early: let the last shot land
        last = shots[-1]
        last.t_end, last.final = last.flight.t_end, True
    return shots


def _r(a, nd: int) -> list[float]:
    return [round(float(v), nd) for v in a]


def synth_match(
    seed: int = 0,
    n_rallies: int = 10,
    fmt: str = "singles",
    fps: float = 60.0,
    camera: Camera | None = None,
    pixel_noise: float = 0.0,
    created_at: str | None = None,
) -> dict:
    """A schema-valid match dict. Deterministic for a given seed (except created_at)."""
    rng = np.random.default_rng(seed)
    cam = camera or Camera.look_at()
    if fmt == "singles":
        players = [
            {"id": "p1", "side": "near", "team": "A"},
            {"id": "p2", "side": "far", "team": "B"},
        ]
    else:
        players = [
            {"id": "p1", "side": "near", "team": "A"},
            {"id": "p2", "side": "near", "team": "A"},
            {"id": "p3", "side": "far", "team": "B"},
            {"id": "p4", "side": "far", "team": "B"},
        ]

    def hitter(side: int, x: float) -> str:
        if fmt == "singles":
            return "p1" if side < 0 else "p2"
        return ("p1" if x < 0 else "p2") if side < 0 else ("p3" if x > 0 else "p4")

    def team(pid: str) -> str:
        return next(p["team"] for p in players if p["id"] == pid)

    rallies, track = [], []
    t = rng.uniform(2.0, 5.0)
    server = -1
    for r in range(n_rallies):
        k = rng.uniform(0.20, 0.23)  # per shuttle
        sim = simulate_rally(rng, fmt, server, k)
        if not sim:  # no playable serve found (very unlikely): skip this rally
            continue
        shots = []
        for j, s in enumerate(sim):
            t = round(t, 4)  # the stored hit_s; 2D track and timeline use exactly this
            ts, pos = s.flight.sample(1 / fps)
            keep = ts <= s.t_end + 1e-9
            ts, pos = ts[keep], pos[keep]
            if ts[-1] < s.t_end - 1e-9:
                ts = np.append(ts, s.t_end)
                pos = np.vstack([pos, s.flight.position(s.t_end)])
            hid = hitter(s.hitter_side, float(s.flight.p0[0]))
            shot = {
                "id": f"r{r + 1}s{j + 1}",
                "hitter_id": hid,
                "hit_frame": round(t * fps),
                "hit_s": round(t, 4),
                "end_frame": round((t + s.t_end) * fps),
                "end_s": round(t + s.t_end, 4),
                "trajectory": {
                    "model": "gravity_quadratic_drag",
                    "p0_m": _r(s.flight.p0, 4),
                    "v0_mps": _r(s.flight.v0, 4),
                    "drag_coeff": round(float(s.flight.k), 5),
                    "samples": [
                        {"t": round(float(a), 4), "p": _r(b, 3)}
                        for a, b in zip(ts, pos, strict=True)
                    ],
                },
                "peak_height_m": round(float(pos[:, 2].max()), 3),
                "initial_speed_kmh": round(float(np.linalg.norm(s.flight.v0)) * 3.6, 1),
                "confidence": 1.0,
            }
            if s.final:
                land = pos[-1, :2]
                inb = abs(land[0]) <= HALF_W[fmt] and abs(land[1]) <= HALF_LEN
                shot["landing"] = {"p_m": _r(land, 3), "in_bounds": bool(inb)}
            shots.append(shot)

            # 2D track: one detection per video frame during the flight
            f0, f1 = shot["hit_frame"], shot["end_frame"]
            frames = np.arange(f0, f1)
            px = cam.project(s.flight.position(np.clip(frames / fps - t, 0, s.t_end)))
            if pixel_noise > 0:
                px = px + rng.normal(0, pixel_noise, px.shape)
            for fr, (u, v) in zip(frames, px, strict=True):
                if 0 <= u < cam.width and 0 <= v < cam.height:
                    track.append(
                        {"frame": int(fr), "p_px": [round(u, 2), round(v, 2)], "confidence": 1.0}
                    )
            t += s.t_end

        last = shots[-1]
        win = team(last["hitter_id"])
        if not last["landing"]["in_bounds"]:
            win = "B" if win == "A" else "A"
        rallies.append(
            {
                "id": f"r{r + 1}",
                "start_frame": shots[0]["hit_frame"],
                "end_frame": last["end_frame"],
                "start_s": shots[0]["hit_s"],
                "end_s": last["end_s"],
                "winner_team": win,
                "shots": shots,
            }
        )
        server = -1 if win == "A" else 1  # winner serves next
        t += rng.uniform(8.0, 20.0)

    duration = t + 2.0
    return {
        "schema_version": "0.1.0",
        "match_id": f"sim-{fmt}-{seed}",
        "created_at": created_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format": fmt,
        "video": {
            "fps": fps,
            "width": cam.width,
            "height": cam.height,
            "frame_count": round(duration * fps),
            "duration_s": round(duration, 3),
        },
        "court": {
            "length_m": 13.4,
            "width_m": 6.1,
            "net_height_m": 1.55,
            "calibration": cam.calibration(),
        },
        "players": players,
        "rallies": rallies,
        "shuttle_track": track,
        "pipeline": {"version": clearshot.__version__},
    }
