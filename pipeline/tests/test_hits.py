import numpy as np
import pytest

pytest.importorskip("torch")  # ShuttleTrack lives in phase0/shuttle.py, which imports torch
from clearshot.hits import detect_hits  # noqa: E402
from clearshot.phase0.shuttle import ShuttleTrack  # noqa: E402

FPS, W = 60.0, 1920
PLAYER = {"id": 7, "on_court": True, "box": [900.0, 400.0, 1000.0, 700.0]}


def track(points: list[tuple[float, float]]) -> ShuttleTrack:
    xy = np.array(points, float)
    n = len(xy)
    return ShuttleTrack(x=xy[:, 0], y=xy[:, 1], conf=np.full(n, 0.9), source=np.ones(n, np.int64))


def poses(n: int, people: list[dict]) -> list[dict]:
    return [{"frame": f, "people": people} for f in range(0, n, 5)]


def v_shape(at: tuple[float, float], speed: float = 15.0, n: int = 40) -> list[tuple[float, float]]:
    """Shuttle comes in down-right, gets hit at frame n//2, goes back up-right."""
    cx, cy = at
    return [(cx + speed * (f - n // 2), cy - speed * abs(f - n // 2)) for f in range(n)]


def test_sharp_turn_next_to_a_player_is_a_hit():
    pts = v_shape((950.0, 450.0))
    hits = detect_hits(track(pts), poses(40, [PLAYER]), 5, FPS, W)
    assert [h.frame for h in hits] == [20]
    assert hits[0].person_id == 7


def test_same_turn_with_nobody_near_is_not_a_hit():
    pts = v_shape((300.0, 200.0))
    assert detect_hits(track(pts), poses(40, [PLAYER]), 5, FPS, W) == []


def test_shuttle_held_still_with_small_wobble_is_not_a_hit():
    rng = np.random.default_rng(0)
    pts = [(950 + rng.normal(0, 2), 450 + rng.normal(0, 2)) for _ in range(40)]
    assert detect_hits(track(pts), poses(40, [PLAYER]), 5, FPS, W) == []


def test_jump_onto_another_object_is_not_a_hit():
    pts = [(700.0 + 10 * f, 450.0) for f in range(20)]  # moving right...
    pts += [(1700.0, 100.0 + f) for f in range(20)]  # ...then the track jumps far away
    assert detect_hits(track(pts), poses(40, [PLAYER]), 5, FPS, W) == []
