"""Turn phase0's output (frames.json) plus the 4 court corners into a match JSON.

Crude first version (docs/PLAN.md step 9d). In order:
  1. camera      calibrate from the 4 corners                    (physics/calibrate.py)
  2. hits        grow 3D flights along the shuttle track; where one stops fitting, there
                 was a hit; each flight's start is pulled toward the detected player
                 whose box (widened for reach) holds the shuttle, or, right after a rally
                 shot, the closest player on the other side      (shot_finder.py)
  3. shots       flights that cross the net are rally shots, each with its 3D fit
  4. rallies     rally shots close in time are one rally; the flight right after its last
                 rally shot is its final shot (into the net or onto the floor); shots the
                 live/dead detector puts in dead time are dropped    (live_dead/)
  5. results     speed, peak height and, for the last shot, the landing, read off the fit;
                 the rally winner from that landing, or else from who serves next
  6. players     who hit: the side of the net and left/right of the shot's start point
  7. output      a dict that validates against the shared match schema

Known gaps, on purpose for a first version: no player tracks or heatmaps yet, players are
named by position (left/right on each side) rather than followed through the match, a rally
with a single hit (a serve fault) is dropped, and the winner is wrong about 1 rally in 5.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

import clearshot
from clearshot.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtPlane
from clearshot.live_dead.run import MODEL_INFO, live_per_frame
from clearshot.phase0.shuttle_clean import from_block
from clearshot.phase0.shuttle_pick import MODEL_INFO as PICKER_INFO
from clearshot.physics.calibrate import calibrate_court
from clearshot.physics.fit import fly
from clearshot.physics.flight import NET_HEIGHT_POSTS_M
from clearshot.schema import Match
from clearshot.shot_finder import (
    HitterAt,
    PlayersMoved,
    Side,
    find_rallies,
    rally_winners,
    side_of,
)

HALF_LEN = COURT_LENGTH_M / 2
HALF_W = {"singles": 2.59, "doubles": COURT_WIDTH_M / 2}
MODELS = [
    {"name": "TrackNetV3 + InpaintNet", "weights": "TrackNet_best.pt", "license": "MIT"},
    {"name": "YOLOX-m HumanArt", "weights": "yolox_m_8xb8-300e_humanart", "license": "Apache-2.0"},
    {"name": "RTMPose-m body7", "weights": "rtmpose-m body7 256x192", "license": "Apache-2.0"},
]


def r(values, nd: int) -> list[float]:
    return [round(float(v), nd) for v in values]


# ---- 2. hitter lookup ---------------------------------------------------------------------

REACH = 0.6  # a box widened by this fraction of its width (sides) and height (upward)


def hitter_lookup(poses: list[dict]) -> HitterAt:
    """Where the hitter stands (court m) at a frame: the on-court person whose box, widened
    by REACH for the arm and racket, holds the shuttle; the closest box centre if several do.
    Given a side of the net: the person on that side whose widened box is closest to the
    shuttle in the picture, even if it doesn't hold it. People are detected every few
    frames; the nearest detected frame is used."""
    people = {
        p["frame"]: [(q["box"], q["foot_m"][:2]) for q in p["people"] if q.get("on_court")]
        for p in poses
    }
    keys = np.array(sorted(people))

    def hitter_at(frame: int, px: np.ndarray, side: Side | None = None) -> np.ndarray | None:
        if not len(keys):
            return None
        k = int(keys[np.argmin(np.abs(keys - frame))])
        best = None
        for (x1, y1, x2, y2), foot in people[k]:
            w, h = x2 - x1, y2 - y1
            if side is not None:
                if side_of(foot[1]) != side:
                    continue
                dx = max(x1 - REACH * w - px[0], 0, px[0] - x2 - REACH * w)
                dy = max(y1 - REACH * h - px[1], 0, px[1] - y2)
                d = np.hypot(dx, dy)  # 0 inside the widened box
                if best is None or d < best[0]:
                    best = (d, foot)
            elif x1 - REACH * w <= px[0] <= x2 + REACH * w and y1 - REACH * h <= px[1] <= y2:
                d = np.hypot(px[0] - (x1 + x2) / 2, px[1] - (y1 + y2) / 2)
                if best is None or d < best[0]:
                    best = (d, foot)
        return None if best is None else np.asarray(best[1], float)

    return hitter_at


def players_moved_lookup(poses: list[dict], fps: float) -> PlayersMoved:
    """How far a typical player moved (m) in the 1 s before a frame: for each person on
    court then, the distance from their feet to the closest feet 1 s earlier; the middle
    value of those. None if nobody is on court at either time."""
    people = {
        p["frame"]: [np.asarray(q["foot_m"][:2], float) for q in p["people"] if q.get("on_court")]
        for p in poses
    }
    keys = np.array(sorted(people))

    def nearest(frame: float) -> list[np.ndarray]:
        return people[int(keys[np.argmin(np.abs(keys - frame))])]

    def players_moved(frame: int) -> float | None:
        if not len(keys):
            return None
        now, before = nearest(frame), nearest(frame - fps)
        if not now or not before:
            return None
        return float(np.median([min(np.linalg.norm(p - b) for b in before) for p in now]))

    return players_moved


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


def build_match(
    doc: dict, court: CourtPlane | list, match_id: str, git_commit: str | None = None
) -> dict:
    """doc: phase0 frames.json; court: the clicked court points (a CourtPlane), or the 4
    corners as a list. Returns a match dict."""
    if not isinstance(court, CourtPlane):
        court = CourtPlane(court)
    v = doc["video"]
    fps, width, height, n = v["fps"], v["width"], v["height"], v["frame_count"]
    track = from_block(doc["shuttle"])
    x, y, vis = track.x, track.y, track.source > 0
    fmt = match_format(doc["poses"])

    # 1. camera
    cam, reproj = calibrate_court(court, width, height)

    # 2-4. shots and rallies, found by growing 3D flights
    live = live_per_frame(doc)
    rallies_out = []
    rallies = find_rallies(
        cam,
        x,
        y,
        vis,
        fps,
        hitter_at=hitter_lookup(doc["poses"]),
        players_moved=players_moved_lookup(doc["poses"], fps),
        live=live,
    )
    winners = rally_winners(rallies, fps, HALF_W[fmt])
    for rally, winner in zip(rallies, winners, strict=True):
        shots_out = []
        for j, shot in enumerate(rally.shots):
            fit = shot.fit
            last = j == len(rally.shots) - 1
            landing = None
            end_frame = shot.end if last else rally.shots[j + 1].start
            if last:  # 5. the last shot runs on to the floor
                flight = fit.flight()
                if flight.landed:
                    land = flight.position(flight.t_end)[:2]
                    end_frame = shot.start + round(flight.t_end * fps)
                    inb = abs(land[0]) <= HALF_W[fmt] and abs(land[1]) <= HALF_LEN
                    landing = {"p_m": r(land, 3), "in_bounds": bool(inb)}
            end_frame = int(min(max(end_frame, shot.start + 1), n - 1))
            ts = np.arange(0, end_frame - shot.start + 1) / fps
            path = fly(fit.p0, fit.v0, fit.k, ts)
            shots_out.append(
                {
                    "id": f"r{len(rallies_out) + 1}s{len(shots_out) + 1}",
                    "hitter_id": hitter_id(fmt, fit.p0),
                    "hit_frame": int(shot.start),
                    "hit_s": round(shot.start / fps, 4),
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
                    "winner_team": None if winner is None else ("A" if winner == "near" else "B"),
                    "shots": shots_out,
                }
            )

    # 7. output
    conf = np.nan_to_num(track.conf, nan=0.3)
    picked = "shuttle picker" in doc.get("models", {}).get("shuttle", "")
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
                "image_corners_px": [r(p, 2) for p in court.corners_px],  # may be off-image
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
        "pipeline": {
            "version": clearshot.__version__,
            "git_commit": git_commit,
            "models": MODELS
            + ([PICKER_INFO] if picked else [])
            + ([MODEL_INFO] if live is not None else []),
        },
    }
    Match.model_validate(match)  # fail here, not in the viewer
    return match
