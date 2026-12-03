"""Turn phase0's output (frames.json) plus the 4 court corners into a match JSON.

In order:
  1. camera      calibrate from the 4 corners                    (physics/calibrate.py)
  2-6. by default (finder="hits"): every hit, its rally and who hit it, from the hit
                 detector, live/dead detector and player naming (hit_names.py); then each
                 shot's flight fitted to the dots from its hit to the next, which gives its
                 speed, peak height, net height and landing (or where it would have landed).
                 A hit whose dots fit no flight is kept without one. The rally winner is the
                 team that serves next. Each flight's start and end are pulled toward the
                 who-hit pick's feet. Then every shot but the serve gets a shot type from the
                 shot type model (shot_type.py), when weights/shot_type.pt exists.
  The old way (finder="shot_finder", kept for made-up clips with no players or video):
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

Known gaps of the old way: no player tracks or heatmaps yet, players are
named by position (left/right on each side) rather than followed through the match, a rally
with a single hit (a serve fault) is dropped, and the winner is wrong about 1 rally in 5.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import clearshot
from clearshot.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtPlane
from clearshot.hit_names import MODEL_INFO as HIT_MODELS
from clearshot.live_dead.run import MODEL_INFO, live_per_frame
from clearshot.phase0.shuttle_clean import from_block
from clearshot.phase0.shuttle_pick import MODEL_INFO as PICKER_INFO
from clearshot.physics.calibrate import calibrate_court
from clearshot.physics.fit import fit_shot_robust, fly
from clearshot.physics.flight import NET_HEIGHT_POSTS_M
from clearshot.schema import Match
from clearshot.shot_finder import (
    MIN_DOTS,
    HitterAt,
    PlayersMoved,
    Side,
    find_rallies,
    other_side,
    rally_winners,
    side_of,
)
from clearshot.shot_type import MODEL as SHOT_TYPE_MODEL
from clearshot.shot_type import MODEL_INFO as SHOT_TYPE_INFO
from clearshot.shot_type import HitIn, ShotTypeModel
from clearshot.shot_type import numbers as shot_numbers

HALF_LEN = COURT_LENGTH_M / 2
# A hit's flight is kept when it is on average this close to its dots (pixels). Looser than the
# shot finder's RMSE_PX and with no limit on dropped dots: the shot type model scored 82% with
# these flights against 80% with the shot finder's rule (bench/shot_train.py, 2026-12-02).
FLIGHT_RMSE_PX = 8.0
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


def rallies_by_shot_finder(doc, cam, x, y, vis, fmt: str, live) -> list[dict]:
    """2-6 the old way: shots and rallies found by growing 3D flights (shot_finder.py), the
    hitter named by where the shot starts. Still used for made-up clips with no players."""
    v = doc["video"]
    fps, n = v["fps"], v["frame_count"]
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

    return rallies_out


def _fit_after(
    cam, x, y, vis, fps, frame: int, near: bool, until: int, last: bool, hitter_at,
    foot=None, next_foot=None,
):  # fmt: skip
    """The flight from a hit at `frame` fitted to the dots between it and the next hit
    (`until`), its start pulled toward the hitter's feet and, unless it is the rally's last
    shot, its last dot toward the next hitter's. The feet are the who-hit pick's (`foot`,
    `next_foot`, from hit_names); without a pick, the player on that side whose widened box is
    closest to the shuttle (hitter_at). -> (fit, seconds from the hit to the last dot used, the
    hitter's feet); the fit is None when the dots don't make one flight well enough."""
    idx = np.arange(frame + 1, until)  # not the hit frames: the shuttle is on the racket there
    idx = idx[vis[idx]]
    if len(idx) < MIN_DOTS:
        return None, 0.0, None if foot is None else float(foot[1])
    px = np.c_[x[idx], y[idx]]
    side: Side = "near" if near else "far"
    start_xy = np.asarray(foot, float) if foot is not None else hitter_at(frame, px[0], side)
    end_xy = None
    if not last:
        end_xy = (
            np.asarray(next_foot, float)
            if next_foot is not None
            else hitter_at(until, px[-1], other_side(side))
        )
    fit, keep = fit_shot_robust(cam, (idx - frame) / fps, px, start_xy=start_xy, end_xy=end_xy)
    t_last = float((idx[-1] - frame) / fps)
    feet_y = None if start_xy is None else float(start_xy[1])
    if fit is None or fit.rmse_px > FLIGHT_RMSE_PX:
        return None, t_last, feet_y
    return fit, t_last, feet_y


def _team(player_id: str) -> str:
    return "A" if player_id in ("p1", "p2") else "B"


def rallies_by_hits(doc, cam, x, y, vis, fmt: str, uneven: bool) -> list[dict]:
    """2-6: hits, rallies and who hit (clearshot.hit_names), then each shot's flight fitted to
    the dots from its hit to the next one. A hit whose dots don't fit a flight is kept with
    no trajectory. Names 1-4 become p1-p4: p1 and p2 are the team on the near side in the
    first rally (team A). The serve's shot type is filled in; other types need the shot type
    model. The rally winner is the team that serves next; for the last rally, from where its
    last shot lands."""
    from clearshot.hit_names import hit_names
    from clearshot.weights import REPO_ROOT, weights_dir

    if fmt != "doubles":
        raise SystemExit("the hit finder names doubles players only (use finder='shot_finder')")
    v = doc["video"]
    fps, n = v["fps"], v["frame_count"]
    video = Path(v["path"])
    video = video if video.is_absolute() else REPO_ROOT / video
    hitter_at = hitter_lookup(doc["poses"])
    rallies_out: list[dict] = []
    typed: list[tuple[dict, HitIn]] = []  # every shot but the serve, for the shot type model
    for rally in hit_names(doc, video, uneven):
        shots_out = []
        for j, h in enumerate(rally.hits):
            last = j == len(rally.hits) - 1
            until = rally.end_frame if last else rally.hits[j + 1].frame
            until = int(min(max(until, h.frame + 1), n - 1))
            nxt = None if last else rally.hits[j + 1].foot_m
            fit, t_last, feet_y = _fit_after(
                cam, x, y, vis, fps, h.frame, h.near, until, last, hitter_at, h.foot_m, nxt
            )
            if h.player is not None:
                who = f"p{h.player}"
            elif fit is not None:
                who = hitter_id(fmt, fit.p0)
            else:
                who = "p1" if h.near else "p3"
            shot = {
                "id": f"r{len(rallies_out) + 1}s{len(shots_out) + 1}",
                "hitter_id": who,
                "hit_frame": int(h.frame),
                "hit_s": round(h.frame / fps, 4),
            }
            if j == 0:
                shot["shot_type"] = "serve"
            else:
                typed.append((shot, HitIn(
                    h.frame, h.near, until, last, fit, t_last, feet_y, h.box,
                    None if last else rally.hits[j + 1].box,
                )))  # fmt: skip
            end_frame = until
            if fit is not None:
                flight = fit.flight()
                if flight.landed:
                    land = flight.position(flight.t_end)[:2]
                    if last:
                        end_frame = int(min(h.frame + round(flight.t_end * fps), n - 1))
                    inb = abs(land[0]) <= HALF_W[fmt] and abs(land[1]) <= HALF_LEN
                    shot["landing"] = {"p_m": r(land, 3), "in_bounds": bool(inb), "reached": last}
                ts = np.arange(0, max(end_frame - h.frame, 1) + 1) / fps
                path = fly(fit.p0, fit.v0, fit.k, ts)
                shot["trajectory"] = {
                    "model": "gravity_quadratic_drag",
                    "p0_m": r(fit.p0, 4),
                    "v0_mps": r(fit.v0, 4),
                    "drag_coeff": round(fit.k, 5),
                    "samples": [
                        {"t": round(float(t), 4), "p": r(p, 3)}
                        for t, p in zip(ts, path, strict=True)
                    ],
                    "fit_rmse_px": round(fit.rmse_px, 2),
                }
                shot["peak_height_m"] = round(float(path[:, 2].max()), 3)
                shot["initial_speed_kmh"] = round(float(np.linalg.norm(fit.v0)) * 3.6, 1)
                if (crossing := flight.net_crossing()) is not None:
                    shot["net_height_m"] = round(crossing[1], 3)
                shot["confidence"] = round(float(np.clip(1 - fit.rmse_px / 20, 0, 1)), 3)
            shot["end_frame"] = int(max(end_frame, h.frame + 1))
            shot["end_s"] = round(shot["end_frame"] / fps, 4)
            shots_out.append(shot)
        if shots_out:
            rallies_out.append(
                {
                    "id": f"r{len(rallies_out) + 1}",
                    "start_frame": shots_out[0]["hit_frame"],
                    "end_frame": shots_out[-1]["end_frame"],
                    "start_s": shots_out[0]["hit_s"],
                    "end_s": shots_out[-1]["end_s"],
                    "winner_team": None,
                    "shots": shots_out,
                }
            )
    model_path = weights_dir() / SHOT_TYPE_MODEL
    if typed and model_path.exists():
        court = CourtPlane.from_dict(doc["court"])
        xs = shot_numbers(doc, video, court, [hi for _, hi in typed], x, y, vis)
        for (shot, _), t in zip(typed, ShotTypeModel.load(model_path).predict(xs), strict=True):
            shot["shot_type"] = t
    for k, ro in enumerate(rallies_out):  # the team that serves next won the rally
        if k + 1 < len(rallies_out):
            ro["winner_team"] = _team(rallies_out[k + 1]["shots"][0]["hitter_id"])
        elif (land := ro["shots"][-1].get("landing")) is not None:
            hitter = _team(ro["shots"][-1]["hitter_id"])
            ro["winner_team"] = hitter if land["in_bounds"] else ("B" if hitter == "A" else "A")
    return rallies_out


def build_match(
    doc: dict,
    court: CourtPlane | list,
    match_id: str,
    git_commit: str | None = None,
    finder: str = "hits",
    uneven: bool = False,
) -> dict:
    """doc: phase0 frames.json; court: the clicked court points (a CourtPlane), or the 4
    corners as a list. finder: "hits" (the hit detector and player naming, clearshot.hit_names;
    needs the video and model files) or "shot_finder" (the old way, by growing flights).
    uneven: the video starts mid-game on an odd-even score, as 1-0 (for the serve rules).
    Returns a match dict."""
    if not isinstance(court, CourtPlane):
        court = CourtPlane(court)
    v = doc["video"]
    fps, width, height, n = v["fps"], v["width"], v["height"], v["frame_count"]
    track = from_block(doc["shuttle"])
    x, y, vis = track.x, track.y, track.source > 0
    fmt = match_format(doc["poses"])

    # 1. camera
    cam, reproj = calibrate_court(court, width, height)

    # 2-6. hits, rallies, who hit and each shot's flight
    live = live_per_frame(doc)
    if finder == "hits":
        rallies_out = rallies_by_hits(doc, cam, x, y, vis, fmt, uneven)
    else:
        rallies_out = rallies_by_shot_finder(doc, cam, x, y, vis, fmt, live)

    typed_any = any(
        sh.get("shot_type") not in (None, "serve") for ro in rallies_out for sh in ro["shots"]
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
            + ([MODEL_INFO] if live is not None else [])
            + (HIT_MODELS if finder == "hits" else [])
            + (SHOT_TYPE_INFO if typed_any else []),
        },
    }
    Match.model_validate(match)  # fail here, not in the viewer
    return match
