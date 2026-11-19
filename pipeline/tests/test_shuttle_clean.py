import numpy as np
import pytest

pytest.importorskip("torch")  # ShuttleTrack lives in phase0/shuttle.py, which imports torch
from clearshot.phase0.shuttle import ShuttleTrack  # noqa: E402
from clearshot.phase0.shuttle_clean import (  # noqa: E402
    CLEANED,
    FILLED,
    NONE,
    TRACKNET,
    Limits,
    clean,
)

W, FPS = 1920, 60.0  # max_step 154 px/frame, max_gap 3, short_seg 6


def track(points: dict[int, tuple[float, float]], n: int) -> ShuttleTrack:
    x, y = np.full(n, np.nan), np.full(n, np.nan)
    src = np.zeros(n, np.int64)
    for f, (px, py) in points.items():
        x[f], y[f], src[f] = px, py, TRACKNET
    return ShuttleTrack(x=x, y=y, conf=np.where(src > 0, 0.9, np.nan), source=src)


def line(f0: int, f1: int, x0: float, dx: float, y: float = 500.0) -> dict:
    """A shuttle moving dx px per frame from frame f0 to f1 (inclusive)."""
    return {f: (x0 + dx * (f - f0), y) for f in range(f0, f1 + 1)}


def test_limits_scale_with_frame_rate():
    a, b = Limits.for_video(W, 60), Limits.for_video(W, 30)
    assert b.max_step == pytest.approx(2 * a.max_step)
    assert (a.max_gap, a.short_seg) == (3, 6)


def test_one_frame_spike_is_put_back_on_the_flight():
    pts = line(0, 20, 100, 10)
    pts[10] = (1500.0, 100.0)  # TrackNet jumps to something else for one frame
    out, stats = clean(track(pts, 21), W, FPS)
    assert stats["spikes"] == 1
    assert out.source[10] == CLEANED
    assert out.x[10] == pytest.approx(200.0) and out.y[10] == pytest.approx(500.0)


def test_fast_smash_is_left_alone():
    # 120 px/frame: fast but continuous, under the 154 px/frame limit
    pts = line(0, 30, 100, 120, y=300)
    out, stats = clean(track(pts, 31), W, FPS)
    assert stats == {"spikes": 0, "still": 0, "dropped": 0, "filled": 0, "segments": 1}
    assert (out.source == TRACKNET).all()


def test_short_stretch_on_another_object_is_dropped():
    pts = line(0, 40, 100, 10)
    for f in range(18, 22):  # 4 frames on a shuttle on the next court
        pts[f] = (1700.0 + f, 150.0)
    out, stats = clean(track(pts, 41), W, FPS)
    assert stats["dropped"] == 4
    assert (out.source[18:22] != TRACKNET).all()
    assert np.isnan(out.x[18:22]).all() or (out.source[18:22] == FILLED).all()


def test_long_stretch_elsewhere_is_kept_for_a_person_to_decide():
    pts = line(0, 40, 100, 10)
    for f in range(10, 30):  # 20 frames somewhere else: too long to call an intruder
        pts[f] = (1700.0 + f, 150.0)
    _, stats = clean(track(pts, 41), W, FPS)
    assert stats["dropped"] == 0


def test_short_hole_inside_a_flight_is_filled():
    pts = {f: p for f, p in line(0, 20, 100, 10).items() if f not in (8, 9)}
    out, stats = clean(track(pts, 21), W, FPS)
    assert stats["filled"] == 2
    assert (out.source[8:10] == FILLED).all()
    assert out.x[8] == pytest.approx(180.0) and out.x[9] == pytest.approx(190.0)


def test_long_hole_is_not_filled():
    pts = {f: p for f, p in line(0, 30, 100, 10).items() if not 8 <= f <= 15}
    out, stats = clean(track(pts, 31), W, FPS)
    assert stats["filled"] == 0
    assert (out.source[8:16] == NONE).all()


def test_input_track_is_not_modified():
    pts = line(0, 20, 100, 10)
    pts[10] = (1500.0, 100.0)
    t = track(pts, 21)
    clean(t, W, FPS)
    assert t.x[10] == 1500.0 and t.source[10] == TRACKNET


def test_spike_next_to_a_still_object_is_not_moved():
    # TrackNet sits on a still shuttle; the one frame elsewhere may be the real one flying past
    pts = {f: (300.0, 500.0) for f in range(21)}
    pts[10] = (1500.0, 100.0)
    out, stats = clean(track(pts, 21), W, FPS)
    assert stats["spikes"] == 0
    assert out.x[10] == 1500.0


def test_dot_on_a_still_spot_is_dropped():
    # half a second on one spot (a mark on the wall), then a real flight
    pts = {f: (900.0, 300.0) for f in range(30)} | line(40, 70, 200.0, 20.0)
    out, stats = clean(track(pts, 80), W, FPS)
    assert stats["still"] == 30
    assert (out.source[:30] == NONE).all()
    assert (out.source[40:71] == TRACKNET).all()


def test_dot_hopping_between_still_spots_is_dropped():
    # TrackNet jumps between four marks every frame: no run is long, each spot is still
    spots = [(900.0, 300.0), (960.0, 330.0), (1000.0, 400.0), (1030.0, 270.0)]
    pts = {f: spots[f % 4] for f in range(90)}
    out, stats = clean(track(pts, 90), W, FPS)
    assert stats["still"] == 90


def test_slow_shuttle_at_the_top_of_a_lob_is_kept():
    # 3 px per frame, slower than any real flight seen from the side: still not "still"
    pts = line(0, 60, 500.0, 3.0)
    out, stats = clean(track(pts, 61), W, FPS)
    assert stats["still"] == 0
    assert (out.source == TRACKNET).all()
