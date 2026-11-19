"""Clean TrackNet's per-frame shuttle track before anything else uses it.

TrackNet answers one question per frame ("where is a shuttle-looking blob?") with no memory of
the flight, so its raw track has one-frame spikes, short stretches on another court's shuttle,
and small holes. A real shuttle moves continuously, which is all this module relies on.

Data structure
  The track is a struct of arrays indexed by frame (ShuttleTrack: x, y, conf, source), with
  nan / source 0 where nothing was seen. Index = frame number, so "the previous frame" is just
  i - 1 and every step below is a single pass: O(n) time and memory for n frames.

Steps, in order
  1. fix_spikes      sliding window of 3 frames: a point that leaves and comes straight back
                     is replaced by the midpoint of its neighbours            -> source CLEANED
     drop_still      points on a spot that holds a point for longer than a flying shuttle
                     could (a mark on a wall, a shuttle lying on the floor)   -> source NONE
  2. find_segments   one pass that cuts the visible points into flights wherever the next point
                     is further than the shuttle could travel                 -> list[Segment]
  3. drop_intruders  pass over the (few) segments: a short segment that sits between two
                     segments which join up without it is another object      -> source NONE
  4. fill_gaps       linear interpolation across short holes inside a flight  -> source FILLED

Thresholds scale with frame rate (a 30 fps clip moves twice as far per frame) and image width.
They were set from the hand labels in bench/labels: at 60 fps the true shuttle moves under 4%
of the image width per frame 99% of the time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clearshot.phase0.shuttle import ShuttleTrack

# source codes; 0-2 are set by phase0/shuttle.py
NONE, TRACKNET, INPAINT, CLEANED, FILLED = 0, 1, 2, 3, 4
SOURCE_NAMES = ("none", "tracknet", "inpaint", "cleaned", "filled")


@dataclass(frozen=True)
class Limits:
    """All thresholds in pixels or frames for one video."""

    max_step: float  # furthest the shuttle can move in one frame
    spike_return: float  # a spike's neighbours are at most this far apart...
    spike_motion: float  # ...and at least this far, i.e. the flight around it is moving
    still_r: float  # a "spot": points within this distance of each other...
    still_window: int  # ...counted within this many frames either side...
    still_frames: int  # ...that holds this many points is something still, not a flight
    max_gap: int  # longest hole (frames) that may be filled or bridged
    short_seg: int  # segments this short (frames) may be another object
    established: int  # ...but only judged between two segments at least this long

    @classmethod
    def for_video(cls, width: int, fps: float) -> Limits:
        per_frame = 60.0 / fps  # 1 at 60 fps, 2 at 30 fps
        short = max(2, round(0.1 * fps))  # 100 ms
        return cls(
            max_step=0.08 * width * per_frame,
            spike_return=0.04 * width * per_frame,
            spike_motion=0.004 * width * per_frame,
            still_r=0.004 * width,  # 8 px at 1920 wide
            still_window=round(1.0 * fps),
            still_frames=round(0.3 * fps),
            max_gap=max(1, round(0.05 * fps)),  # 50 ms
            short_seg=short,
            established=2 * short,
        )


@dataclass
class Segment:
    """One continuous flight: visible frames first..last (inclusive), holes allowed inside."""

    first: int
    last: int
    n_points: int


def _dist(x: np.ndarray, y: np.ndarray, i: int, j: int) -> float:
    return float(np.hypot(x[i] - x[j], y[i] - y[j]))


# ---- 1. spikes ---------------------------------------------------------------------------


def fix_spikes(x: np.ndarray, y: np.ndarray, src: np.ndarray, lim: Limits) -> int:
    """Window of 3 consecutive frames (a, b, c): if b is far from both a and c while a and c
    are close to each other, b left the flight and came back, so put b between them.
    A real fast shot keeps going (a and c far apart), so it is never touched.

    a and c must also be moving (spike_motion). If they sit on one spot, TrackNet is probably
    on a still shuttle and b may be the real one flying past: on bench clip 001, fixing those
    broke more points than it fixed. In place."""
    fixed = 0
    for b in range(1, len(x) - 1):
        a, c = b - 1, b + 1
        if not (src[a] and src[b] and src[c]):
            continue
        if (
            _dist(x, y, a, b) > lim.max_step
            and _dist(x, y, b, c) > lim.max_step
            and lim.spike_motion <= _dist(x, y, a, c) < lim.spike_return
        ):
            x[b], y[b] = (x[a] + x[c]) / 2, (y[a] + y[c]) / 2
            src[b] = CLEANED
            fixed += 1
    return fixed


def drop_still(x: np.ndarray, y: np.ndarray, src: np.ndarray, lim: Limits) -> int:
    """Clear points on a still spot: one that holds still_frames or more points within
    +-still_window frames. A flying shuttle crosses a still_r circle in a few frames, even at
    the top of a lob. TrackNet also fires on still shuttle-like things (a mark on a wall, a
    shuttle on the floor or in a hand), often hopping between a few of them every frame, so
    points anywhere in the window count, not only consecutive ones; and once a spot is found
    still, every point on it within the window goes (also the first and last visits, whose
    windows are half empty). Measured on bench clip 001: 1 dropped point inside rallies was on
    the labelled shuttle. Without this the shot finder fits such a spot as a flight straight
    away from the camera. In place."""
    n = len(x)
    vis = src > 0
    idx = np.arange(n)

    def near_any(centre: np.ndarray) -> np.ndarray:
        """Per point: how many points within the window are within still_r of it and in
        `centre`."""
        count = np.zeros(n, dtype=np.int64)
        for d in range(-lim.still_window, lim.still_window + 1):
            j = np.clip(idx + d, 0, n - 1)
            inside = (idx + d >= 0) & (idx + d < n)
            with np.errstate(invalid="ignore"):
                near = np.hypot(x - x[j], y - y[j]) <= lim.still_r
            count += inside & vis & centre[j] & near
        return count

    core = vis & (near_any(vis) >= lim.still_frames)
    still = vis & (near_any(core) > 0)
    src[still] = NONE
    x[still] = np.nan
    y[still] = np.nan
    return int(still.sum())


# ---- 2. segments -------------------------------------------------------------------------


def find_segments(x: np.ndarray, y: np.ndarray, src: np.ndarray, lim: Limits) -> list[Segment]:
    """One pass over the visible frames, starting a new segment when the next visible point is
    too far away for the frames in between (max_step per frame) or the hole is too long."""
    segs: list[Segment] = []
    prev = -1
    for i in np.flatnonzero(src):
        i = int(i)
        if prev >= 0:
            frames = i - prev
            joins = frames - 1 <= lim.max_gap and _dist(x, y, prev, i) <= lim.max_step * frames
            if joins:
                segs[-1].last = i
                segs[-1].n_points += 1
                prev = i
                continue
        segs.append(Segment(first=i, last=i, n_points=1))
        prev = i
    return segs


# ---- 3. other objects --------------------------------------------------------------------


def drop_intruders(
    x: np.ndarray, y: np.ndarray, src: np.ndarray, segs: list[Segment], lim: Limits
) -> tuple[list[Segment], int]:
    """A short segment between two established ones, where those two join up as one flight
    without it (end of the one before -> start of the one after is a reachable step), is a
    detour onto another object: clear it.

    Both neighbours must be established flights. When TrackNet hops between the real shuttle
    and a still one (on the floor, in a hand), the still one also looks "continuous", and
    judging between short fragments dropped the real shuttle (measured on bench clip 001).
    Long segments are always kept; a person decides about those."""
    keep: list[Segment] = []
    dropped = 0
    for k, s in enumerate(segs):
        if 0 < k < len(segs) - 1 and s.n_points <= lim.short_seg:
            before, after = keep[-1], segs[k + 1]  # compare with what is kept so far
            frames = after.first - before.last
            established = min(before.n_points, after.n_points) >= lim.established
            if established and _dist(x, y, before.last, after.first) <= lim.max_step * frames:
                src[s.first : s.last + 1] = NONE
                x[s.first : s.last + 1] = np.nan
                y[s.first : s.last + 1] = np.nan
                dropped += s.n_points
                continue
        keep.append(s)
    return keep, dropped


# ---- 4. holes ----------------------------------------------------------------------------


def fill_gaps(x: np.ndarray, y: np.ndarray, src: np.ndarray, lim: Limits) -> int:
    """Walk the visible frames in order; for a hole of 1..max_gap frames whose two ends are a
    reachable distance apart, fill it on the straight line between them (linear
    interpolation; at 50 ms the curve of the flight is negligible). In place."""
    filled = 0
    vis = np.flatnonzero(src)
    for a, b in zip(vis[:-1], vis[1:], strict=True):
        hole = int(b - a - 1)
        if 0 < hole <= lim.max_gap and _dist(x, y, a, b) <= lim.max_step * (hole + 1):
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                x[i] = x[a] + (x[b] - x[a]) * t
                y[i] = y[a] + (y[b] - y[a]) * t
                src[i] = FILLED
                filled += 1
    return filled


# ---- all together ------------------------------------------------------------------------


def clean(track: ShuttleTrack, width: int, fps: float) -> tuple[ShuttleTrack, dict[str, int]]:
    """Return a cleaned copy of the track plus counts of what changed."""
    lim = Limits.for_video(width, fps)
    x, y = track.x.astype(np.float64).copy(), track.y.astype(np.float64).copy()
    src, conf = track.source.astype(np.int64).copy(), track.conf.copy()

    spikes = fix_spikes(x, y, src, lim)
    still = drop_still(x, y, src, lim)
    segs = find_segments(x, y, src, lim)
    segs, dropped = drop_intruders(x, y, src, segs, lim)
    filled = fill_gaps(x, y, src, lim)

    conf[src == NONE] = np.nan
    stats = {
        "spikes": spikes,
        "still": still,
        "dropped": dropped,
        "filled": filled,
        "segments": len(segs),
    }
    return ShuttleTrack(x=x, y=y, conf=conf, source=src), stats


# ---- frames.json -------------------------------------------------------------------------


def to_block(track: ShuttleTrack, first_frame: int) -> dict:
    """The `shuttle` block of frames.json: one entry per frame, in frame order."""

    def col(a: np.ndarray, nd: int) -> list:
        return [None if np.isnan(v) else round(float(v), nd) for v in a]

    return {
        "frame": list(range(first_frame, first_frame + len(track.x))),
        "x_px": col(track.x, 1),
        "y_px": col(track.y, 1),
        "conf": col(track.conf, 3),
        "source": [SOURCE_NAMES[s] for s in track.source],
    }


def from_block(block: dict) -> ShuttleTrack:
    def arr(key: str) -> np.ndarray:
        return np.array([np.nan if v is None else v for v in block[key]], dtype=np.float64)

    src = np.array([SOURCE_NAMES.index(s) for s in block["source"]], dtype=np.int64)
    return ShuttleTrack(x=arr("x_px"), y=arr("y_px"), conf=arr("conf"), source=src)


def reclean_frames_json(path) -> dict[str, int]:
    """Clean the shuttle in an existing frames.json, without rerunning TrackNet. The uncleaned
    track is kept as `shuttle_raw` (and reused on later runs), so this can be repeated."""
    import json
    from pathlib import Path

    path = Path(path)
    doc = json.loads(path.read_text())
    raw_block = doc.get("shuttle_raw") or doc["shuttle"]
    raw = from_block(raw_block)
    if (raw.source >= CLEANED).any():
        raise ValueError(f"{path}: shuttle is already cleaned but has no shuttle_raw to start from")
    cleaned, stats = clean(raw, doc["video"]["width"], doc["video"]["fps"])
    doc["shuttle_raw"] = raw_block
    doc["shuttle"] = to_block(cleaned, raw_block["frame"][0])
    path.write_text(json.dumps(doc, separators=(",", ":")))
    return stats
