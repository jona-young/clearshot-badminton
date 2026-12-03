"""One 3D flight per labelled hit, for the shot type check: speed, height and angle in metres.

The pipeline's own flights (match.json) start at the hits the code found, not at the labelled
ones, and not every match has one. This fits a flight to the dots between each labelled hit
and the next one (or the rally end), the same way the pipeline does: the camera comes from the
clicked court points (court.json), the dots and players' feet from phase0's frames.json. The
flight's start is pulled toward the hitter's feet and its last dot toward the next hitter's.

Numbers per hit (court metres, turned so the hitter is always on the near side, y < 0):
  ok            1 if a flight fits the dots (else every other number is 0)
  start x, y, z where the racket met the shuttle (z = contact height)
  speed         m/s at the start; also its sideways, forwards and upwards parts
  angle         degrees above level at the start (negative = hit downwards)
  peak          highest point of the flight, m, and how far it climbed above the contact
  net           height where it crosses the net, m (0 if it doesn't cross before the end)
  end y, z      where the shuttle is at the last dot (y > 0 = the other side)
  end fall      upwards speed at the last dot (negative = falling)
  rmse          how far the flight is from the dots, pixels
Saved in bench/outputs/shot_flights/<match>.json (not in git), keyed by hit frame.

    uv run --project pipeline python bench/shot_flights.py BR01 BR06 BR12
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from clearshot.court import CourtPlane
from clearshot.match_build import hitter_lookup
from clearshot.phase0.shuttle_clean import from_block
from clearshot.physics.calibrate import calibrate_court
from clearshot.physics.fit import fit_shot_robust, fly
from clearshot.shot_finder import other_side, side_of

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
OUTPUTS = (TRAIN / "clips").resolve().parent / "outputs"  # outputs live in the main checkout
SAVE = BENCH / "outputs" / "shot_flights"

NAMES = [
    "ok", "start_x", "start_y", "start_z", "speed", "v_side", "v_fwd", "v_up", "angle",
    "peak", "climb", "net", "end_y", "end_z", "end_fall", "rmse",
]  # fmt: skip
MIN_DOTS = 8
MAX_S = 2.5  # at most this long after the hit
OK_RMSE_PX = 8.0


def numbers(cam, t, px, start_xy, end_xy) -> list[float]:
    if len(t) < MIN_DOTS:
        return [0.0] * len(NAMES)
    fit, keep = fit_shot_robust(cam, t, px, start_xy=start_xy, end_xy=end_xy)
    if fit is None or fit.rmse_px > OK_RMSE_PX:
        return [0.0] * len(NAMES)
    ts = np.linspace(0, t[-1], max(2, int(t[-1] * 120) + 1))
    pos = fly(fit.p0, fit.v0, fit.k, ts)
    # turn so the hitter is on the near side (y < 0): flip x and y if the start is far
    s = 1.0
    feet_y = start_xy[1] if start_xy is not None else fit.p0[1]
    if feet_y > 0:
        s = -1.0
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


def run(match: str) -> str:
    t0 = time.monotonic()
    labels = json.loads((TRAIN / "labels" / f"{match}.json").read_text())
    doc = json.loads((OUTPUTS / match / "frames.json").read_text())
    court = json.loads((OUTPUTS / match / "court.json").read_text())
    v = doc["video"]
    fps = v["fps"]
    cam, _ = calibrate_court(CourtPlane(court["points_px"]), v["width"], v["height"])
    track = from_block(doc["shuttle"])
    x, y, vis = track.x, track.y, track.source > 0
    hitter_at = hitter_lookup(doc["poses"])
    out: dict[str, list[float]] = {}
    for r in labels["rallies"]:
        hf = [h["frame"] for h in r["hits"]]
        for j, f in enumerate(hf):
            last = j == len(hf) - 1
            nxt = r["end_frame"] if last else hf[j + 1]
            lo, hi = f + 1, min(nxt - 1, f + round(MAX_S * fps))
            fr = np.arange(lo, hi + 1)
            fr = fr[(fr < len(vis)) & vis[np.clip(fr, 0, len(vis) - 1)]]
            if len(fr) < MIN_DOTS:
                out[str(f)] = [0.0] * len(NAMES)
                continue
            px = np.stack([x[fr], y[fr]], 1)
            start_xy = hitter_at(f, px[0])
            end_xy = None
            if not last and start_xy is not None and hi == nxt - 1:
                end_xy = hitter_at(nxt, px[-1], other_side(side_of(start_xy[1])))
            out[str(f)] = numbers(cam, (fr - f) / fps, px, start_xy, end_xy)
    SAVE.mkdir(parents=True, exist_ok=True)
    doc_out = {"names": NAMES, "hits": out}
    (SAVE / f"{match}.json").write_text(json.dumps(doc_out, separators=(",", ":")) + "\n")
    ok = sum(v[0] for v in out.values())
    return f"{match}: {int(ok)}/{len(out)} hits got a flight ({time.monotonic() - t0:.0f} s)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matches", nargs="+")
    args = ap.parse_args()
    with ProcessPoolExecutor(len(args.matches)) as ex:
        for line in ex.map(run, args.matches):
            print(line, flush=True)


if __name__ == "__main__":
    main()
