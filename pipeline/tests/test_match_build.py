import numpy as np
import pytest

pytest.importorskip("torch")  # match_build uses phase0's ShuttleTrack, which imports torch
from clearshot.court import CORNERS_M  # noqa: E402
from clearshot.match_build import build_match, hitter_id  # noqa: E402
from clearshot.physics.camera import Camera  # noqa: E402
from clearshot.physics.synth import synth_match  # noqa: E402
from clearshot.schema import Match  # noqa: E402

FPS = 60.0


@pytest.fixture(autouse=True)
def no_live_dead_model(tmp_path, monkeypatch):
    """These made-up clips test the shot finder alone, whatever model files this machine has."""
    monkeypatch.setenv("CLEARSHOT_WEIGHTS_DIR", str(tmp_path))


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
    match = build_match(doc, corners, match_id="empty", finder="shot_finder")
    Match.model_validate(match)
    assert match["rallies"] == [] and match["format"] == "singles"
    assert match["court"]["calibration"]["reprojection_error_px"] < 0.01


def frames_doc(m: dict) -> dict:
    """A synthetic match's shuttle track as phase0's frames.json (no people)."""
    n = m["video"]["frame_count"]
    track = {d["frame"]: d["p_px"] for d in m["shuttle_track"]}
    return {
        "video": {k: m["video"][k] for k in ("fps", "width", "height", "frame_count")},
        "shuttle": {
            "frame": list(range(n)),
            "x_px": [track[f][0] if f in track else None for f in range(n)],
            "y_px": [track[f][1] if f in track else None for f in range(n)],
            "conf": [0.9 if f in track else None for f in range(n)],
            "source": ["tracknet" if f in track else "none" for f in range(n)],
        },
        "pose_stride": 5,
        "poses": [{"frame": f, "people": []} for f in range(0, n, 5)],
    }


def test_a_synthetic_rally_comes_out_with_its_shots_and_landing():
    cam = Camera.look_at()
    m = synth_match(seed=3, n_rallies=1, fmt="singles", pixel_noise=1.0)  # 3 shots
    corners = cam.project(np.c_[CORNERS_M, np.zeros(4)])
    match = build_match(frames_doc(m), corners, match_id="sim", finder="shot_finder")
    Match.model_validate(match)
    (rally,) = match["rallies"]
    truth = m["rallies"][0]["shots"]
    assert [s["hit_frame"] for s in rally["shots"]] == pytest.approx(
        [s["hit_frame"] for s in truth], abs=2
    )
    land = rally["shots"][-1]["landing"]["p_m"]
    assert np.hypot(*np.subtract(land, truth[-1]["landing"]["p_m"])) < 0.5
    assert all(s["landing"] is None for s in rally["shots"][:-1])
    assert rally["winner_team"] == m["rallies"][0]["winner_team"]


def test_hitter_lookup_picks_the_on_court_box_that_holds_the_shuttle():
    from clearshot.match_build import hitter_lookup

    poses = [
        {
            "frame": 10,
            "people": [
                {"box": [100, 100, 200, 300], "on_court": True, "foot_m": [1.0, -4.0]},
                {"box": [500, 100, 600, 300], "on_court": True, "foot_m": [-1.0, -3.0]},
                {"box": [120, 100, 220, 300], "on_court": False, "foot_m": [9.0, 9.0]},
            ],
        }
    ]
    at = hitter_lookup(poses)
    np.testing.assert_allclose(at(12, np.array([230.0, 60.0])), [1.0, -4.0])  # within reach
    np.testing.assert_allclose(at(12, np.array([550.0, 200.0])), [-1.0, -3.0])
    assert at(12, np.array([350.0, 200.0])) is None  # between the two: nobody


def test_hitter_lookup_on_a_given_side_takes_the_closest_player_there():
    from clearshot.match_build import hitter_lookup

    poses = [
        {
            "frame": 10,
            "people": [
                {"box": [100, 300, 300, 700], "on_court": True, "foot_m": [0.5, -3.0]},  # near
                {"box": [150, 250, 200, 350], "on_court": True, "foot_m": [0.5, 4.0]},  # far
                {"box": [700, 250, 750, 350], "on_court": True, "foot_m": [-1.0, 5.0]},  # far
            ],
        }
    ]
    at = hitter_lookup(poses)
    shuttle = np.array([180.0, 320.0])  # inside both the near box and the first far box
    np.testing.assert_allclose(at(10, shuttle, "far"), [0.5, 4.0])
    np.testing.assert_allclose(at(10, shuttle, "near"), [0.5, -3.0])
    # far side, held by nobody: still the closest far player
    np.testing.assert_allclose(at(10, np.array([600.0, 300.0]), "far"), [-1.0, 5.0])
    assert hitter_lookup([{"frame": 0, "people": []}])(0, shuttle, "far") is None


def test_players_moved_is_the_middle_distance_each_player_moved_in_1_s():
    from clearshot.match_build import players_moved_lookup

    def at(frame, feet):
        return {"frame": frame, "people": [{"on_court": True, "foot_m": f} for f in feet]}

    poses = [
        at(0, [[0.0, -3.0], [1.0, -5.0], [0.0, 4.0]]),
        at(30, [[0.0, -3.1], [1.0, -5.0], [2.0, 4.0]]),  # still, still, walked 2 m
    ]
    moved = players_moved_lookup(poses, fps=30.0)
    assert abs(moved(30) - 0.1) < 1e-9
    assert players_moved_lookup([], fps=30.0)(30) is None
