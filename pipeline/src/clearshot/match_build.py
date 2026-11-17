"""Turn phase0's output (frames.json) plus the 4 court corners into a match JSON.

Crude first version (docs/PLAN.md step 9d). In order:
  1. camera      calibrate from the 4 corners                    (physics/calibrate.py)
  2. hits        sharp shuttle turns next to a player            (hits.py)
  3. rallies     hits less than MAX_SHOT_S apart are one rally; a rally needs 2+ hits
  4. shots       the dots between one hit and the next are one shot, fitted in 3D
                 (physics/fit.py); dots far off the fitted flight are dropped and the shot
                 refitted, and a shot whose dots don't make one flight is left out; the last
                 shot of a rally runs until the dots stop
  5. results     speed, peak height and, for the last shot, the landing, read off the fit
  6. players     who hit: the side of the net and left/right of the shot's start point
  7. output      a dict that validates against the shared match schema

Known gaps, on purpose for a first version: no player tracks or heatmaps yet, players are
named by position (left/right on each side) rather than followed through the match, a rally
with a single hit (a serve fault) is dropped, and nobody is named the rally winner.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

import clearshot
from clearshot.court import COURT_LENGTH_M, COURT_WIDTH_M
from clearshot.hits import Hit, detect_hits
from clearshot.phase0.shuttle_clean import from_block
from clearshot.physics.calibrate import calibrate
from clearshot.physics.fit import fit_shot_robust, fly
from clearshot.physics.flight import NET_HEIGHT_POSTS_M
from clearshot.schema import Match

MAX_SHOT_S = 2.5  # longest a shuttle stays in the air between two hits (a high clear is ~2 s)
MIN_DOTS = 8  # fewer dots than this can't pin down a 3D flight
END_GAP_S = 0.2  # the last shot ends when the dots stop for this long
HALF_LEN = COURT_LENGTH_M / 2
HALF_W = {"singles": 2.59, "doubles": COURT_WIDTH_M / 2}
MODELS = [
    {"name": "TrackNetV3 + InpaintNet", "weights": "TrackNet_best.pt", "license": "MIT"},
    {"name": "YOLOX-m HumanArt", "weights": "yolox_m_8xb8-300e_humanart", "license": "Apache-2.0"},
    {"name": "RTMPose-m body7", "weights": "rtmpose-m body7 256x192", "license": "Apache-2.0"},
]


@dataclass
class ShotDots:
    hit: Hit
    frames: np.ndarray
    px: np.ndarray  # (n, 2)
    end_frame: int  # next hit, or the last dot for the final shot of a rally


def r(values, nd: int) -> list[float]:
    return [round(float(v), nd) for v in values]


# ---- 3. rallies ------------------------------------------------------------------------


def group_rallies(hits: list[Hit], fps: float) -> list[list[Hit]]:
    rallies: list[list[Hit]] = []
    for h in hits:
        if rallies and h.frame - rallies[-1][-1].frame <= MAX_SHOT_S * fps:
            rallies[-1].append(h)
        else:
            rallies.append([h])
    return [rally for rally in rallies if len(rally) >= 2]


# ---- 4. shots ----------------------------------------------------------------------------


def shot_dots(
    rally: list[Hit], x: np.ndarray, y: np.ndarray, vis: np.ndarray, fps: float, width: int
):
    """The dots of each shot: after its hit, before the next one."""
    max_step = 0.05 * width * 60 / fps  # a bigger step between frames is a jump, not flight
    out = []
    for i, h in enumerate(rally):
        if i + 1 < len(rally):
            end = rally[i + 1].frame
            frames = [f for f in range(h.frame + 1, end) if vis[f]]
        else:  # last shot: follow the dots until they stop or jump (onto something else)
            frames, gap = [], 0
            for f in range(h.frame + 1, min(len(x), h.frame + int(MAX_SHOT_S * fps))):
                if vis[f]:
                    if frames:
                        prev = frames[-1]
                        step = np.hypot(x[f] - x[prev], y[f] - y[prev]) / (f - prev)
                        if step > max_step:
                            break
                    frames.append(f)
                    gap = 0
                elif frames:
                    gap += 1
                    if gap > END_GAP_S * fps:
                        break
            end = frames[-1] if frames else h.frame + 1
        f = np.array(frames, dtype=int)
        out.append(ShotDots(h, f, np.c_[x[f], y[f]] if len(f) else np.empty((0, 2)), end))
    return out


# ---- 6. players --------------------------------------------------------------------------


def players_for(fmt: str) -> list[dict]:
    if fmt == "singles":
        return [{"id": "p1", "side": "near", "team": "A"}, {"id": "p2", "side": "far", "team": "B"}]
    return [
        {"id": "p1", "side": "near", "team": "A"},
        {"id": "p2", "side": "near", "team": "A"},
        {"id": "p3", "side": "far", "team": "B"},
        {"id": "p4", "side": "far", "team": "B"},
    ]


def hitter_id(fmt: str, start_m: np.ndarray) -> str:
    """Name the hitter by where the shot started: near/far side, then left/right (doubles).
    Crude: partners who swap sides get swapped names."""
    near = start_m[1] < 0
    if fmt == "singles":
        return "p1" if near else "p2"
    left = start_m[0] < 0
    return ("p1" if left else "p2") if near else ("p4" if left else "p3")


def match_format(poses: list[dict]) -> str:
    on = [sum(1 for q in p["people"] if q.get("on_court")) for p in poses]
    return "doubles" if on and float(np.median(on)) > 2.5 else "singles"


# ---- all together ------------------------------------------------------------------------


def build_match(doc: dict, corners_px, match_id: str, git_commit: str | None = None) -> dict:
    """doc: phase0 frames.json; corners_px: the 4 clicked corners. Returns a match dict."""
    v = doc["video"]
    fps, width, height, n = v["fps"], v["width"], v["height"], v["frame_count"]
    track = from_block(doc["shuttle"])
    x, y, vis = track.x, track.y, track.source > 0
    fmt = match_format(doc["poses"])

    # 1. camera
    cam, reproj = calibrate(corners_px, width, height)

    # 2-3. hits and rallies
    hits = detect_hits(track, doc["poses"], doc["pose_stride"], fps, width)
    rallies_out = []
    for rally in group_rallies(hits, fps):
        shots_out = []
        dots = shot_dots(rally, x, y, vis, fps, width)
        for j, sd in enumerate(dots):
            if len(sd.frames) < MIN_DOTS:
                continue  # can't fit this shot in 3D; it is left out
            # 4. fit the shot in 3D, dropping dots that don't belong to one flight
            fit, _ = fit_shot_robust(cam, (sd.frames - sd.hit.frame) / fps, sd.px)
            if fit is None:
                continue  # the dots don't make one believable flight; left out
            last = j == len(dots) - 1
            landing = None
            end_frame = sd.end_frame
            if last:  # 5. the last shot runs on to the floor
                flight = fit.flight()
                if flight.landed:
                    land = flight.position(flight.t_end)[:2]
                    end_frame = sd.hit.frame + round(flight.t_end * fps)
                    inb = abs(land[0]) <= HALF_W[fmt] and abs(land[1]) <= HALF_LEN
                    landing = {"p_m": r(land, 3), "in_bounds": bool(inb)}
            end_frame = int(min(max(end_frame, sd.hit.frame + 1), n - 1))
            ts = np.arange(0, end_frame - sd.hit.frame + 1) / fps
            path = fly(fit.p0, fit.v0, fit.k, ts)
            shots_out.append(
                {
                    "id": f"r{len(rallies_out) + 1}s{len(shots_out) + 1}",
                    "hitter_id": hitter_id(fmt, fit.p0),
                    "hit_frame": int(sd.hit.frame),
                    "hit_s": round(sd.hit.frame / fps, 4),
                    "end_frame": end_frame,
                    "end_s": round(end_frame / fps, 4),
                    "trajectory": {
                        "model": "gravity_quadratic_drag",
                        "p0_m": r(fit.p0, 4),
                        "v0_mps": r(fit.v0, 4),
                        "drag_coeff": round(fit.k, 5),
                        "samples": [
                            {"t": round(float(t), 4), "p": r(p, 3)}
                            for t, p in zip(ts, path, strict=True)
                        ],
                        "fit_rmse_px": round(fit.rmse_px, 2),
                    },
                    "peak_height_m": round(float(path[:, 2].max()), 3),
                    "initial_speed_kmh": round(float(np.linalg.norm(fit.v0)) * 3.6, 1),
                    "landing": landing,
                    "confidence": round(float(np.clip(1 - fit.rmse_px / 20, 0, 1)), 3),
                }
            )
        if len(shots_out) >= 1:
            first, last_shot = shots_out[0], shots_out[-1]
            rallies_out.append(
                {
                    "id": f"r{len(rallies_out) + 1}",
                    "start_frame": first["hit_frame"],
                    "end_frame": last_shot["end_frame"],
                    "start_s": first["hit_s"],
                    "end_s": last_shot["end_s"],
                    "shots": shots_out,
                }
            )

    # 7. output
    conf = np.nan_to_num(track.conf, nan=0.3)
    match = {
        "schema_version": "0.1.0",
        "match_id": match_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "format": fmt,
        "video": {
            "fps": fps,
            "width": width,
            "height": height,
            "frame_count": n,
            "duration_s": round(n / fps, 3),
        },
        "court": {
            "length_m": COURT_LENGTH_M,
            "width_m": COURT_WIDTH_M,
            "net_height_m": NET_HEIGHT_POSTS_M,
            "calibration": {
                "image_corners_px": [r(p, 2) for p in np.asarray(corners_px, float)],
                "camera_matrix": cam.K.tolist(),
                "dist_coeffs": [0.0] * 5,
                "rvec": r(cam.rvec, 6),
                "tvec": r(cam.t, 6),
                "camera_position_m": r(cam.position, 4),
                "reprojection_error_px": round(reproj, 3),
            },
        },
        "players": players_for(fmt),
        "rallies": rallies_out,
        "shuttle_track": [
            {
                "frame": int(f),
                "p_px": [round(float(x[f]), 1), round(float(y[f]), 1)],
                "confidence": round(float(np.clip(conf[f], 0, 1)), 3),
            }
            for f in np.flatnonzero(vis)
        ],  # fmt: skip
        "pipeline": {"version": clearshot.__version__, "git_commit": git_commit, "models": MODELS},
    }
    Match.model_validate(match)  # fail here, not in the viewer
    return match
