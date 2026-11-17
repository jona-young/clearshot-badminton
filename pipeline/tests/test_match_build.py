import numpy as np
import pytest

pytest.importorskip("torch")  # match_build uses phase0's ShuttleTrack, which imports torch
from clearshot.court import CORNERS_M  # noqa: E402
from clearshot.hits import Hit  # noqa: E402
from clearshot.match_build import build_match, group_rallies, hitter_id, shot_dots  # noqa: E402
from clearshot.physics.camera import Camera  # noqa: E402
from clearshot.schema import Match  # noqa: E402

FPS = 60.0


def hits(*frames: int) -> list[Hit]:
    return [Hit(frame=f, person_id=None, turn_deg=90.0) for f in frames]


def test_hits_close_together_are_one_rally_and_lone_hits_are_dropped():
    # 100-220 is a rally; 600 is alone (e.g. tapping the shuttle back); 900-1000 another rally
    rallies = group_rallies(hits(100, 160, 220, 600, 900, 1000), FPS)
    assert [[h.frame for h in r] for r in rallies] == [[100, 160, 220], [900, 1000]]


def test_last_shot_stops_where_the_track_jumps_onto_something_else():
    n = 100
    x = np.array([500.0 + 5 * f for f in range(n)])
    y = np.full(n, 400.0)
    x[60:] = 1800.0  # from frame 60 the track sits on another object
    vis = np.ones(n, bool)
    last = shot_dots(hits(10, 30), x, y, vis, FPS, 1920)[-1]
    assert last.frames[0] == 31 and last.frames[-1] == 59


def test_hitter_is_named_by_side_and_left_right():
    assert hitter_id("doubles", np.array([-1.0, -4.0, 1.0])) == "p1"  # near, left
    assert hitter_id("doubles", np.array([1.0, -4.0, 1.0])) == "p2"  # near, right
    assert hitter_id("doubles", np.array([1.0, 4.0, 1.0])) == "p3"  # far
    assert hitter_id("singles", np.array([0.0, 4.0, 1.0])) == "p2"


def test_a_clip_with_no_hits_still_gives_a_valid_match():
    cam = Camera.look_at()
    corners = cam.project(np.c_[CORNERS_M, np.zeros(4)])
    n = 120
    doc = {
        "video": {"fps": FPS, "width": 1920, "height": 1080, "frame_count": n},
        "shuttle": {
            "frame": list(range(n)),
            "x_px": [None] * n,
            "y_px": [None] * n,
            "conf": [None] * n,
            "source": ["none"] * n,
        },
        "pose_stride": 5,
        "poses": [{"frame": f, "people": []} for f in range(0, n, 5)],
    }
    match = build_match(doc, corners, match_id="empty")
    Match.model_validate(match)
    assert match["rallies"] == [] and match["format"] == "singles"
    assert match["court"]["calibration"]["reprojection_error_px"] < 0.01
