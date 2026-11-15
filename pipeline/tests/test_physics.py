import cv2
import numpy as np
import pytest

from clearshot.court import CORNERS_M
from clearshot.physics.camera import Camera
from clearshot.physics.flight import NET_HEIGHT_CENTRE_M, G, simulate, terminal_speed
from clearshot.physics.synth import CEILING_M, synth_match
from clearshot.schema import Match

# ---- flight ---------------------------------------------------------------------------


def test_no_drag_matches_parabola():
    p0, v0 = np.array([0.0, -5.0, 2.0]), np.array([1.0, 10.0, 8.0])
    f = simulate(p0, v0, k=0.0)
    t = np.linspace(0, f.t_end, 50)
    expected = p0 + v0 * t[:, None] + 0.5 * np.array([0, 0, -G]) * t[:, None] ** 2
    np.testing.assert_allclose(f.position(t), expected, atol=1e-6)
    # lands when z = 0
    t_land = (v0[2] + np.sqrt(v0[2] ** 2 + 2 * G * p0[2])) / G
    assert f.landed and f.t_end == pytest.approx(t_land, abs=1e-6)


def test_falls_at_terminal_speed():
    k = 0.215
    f = simulate([0, 0, 50.0], [0, 0, 0], k=k)
    v = f.state(f.t_end)[3:]
    assert np.linalg.norm(v) == pytest.approx(terminal_speed(k), rel=1e-4)


def test_drag_only_removes_energy():
    f = simulate([0, -6, 1], [0, 30, 20], k=0.215)
    t = np.linspace(0, f.t_end, 200)
    s = f.state(t)
    energy = 0.5 * (s[:, 3:] ** 2).sum(1) + G * s[:, 2]
    assert np.all(np.diff(energy) < 0)


def test_net_crossing():
    f = simulate([0, -2, 1.0], [0, 8, 4], k=0.0)
    t, z = f.net_crossing()
    assert t == pytest.approx(0.25) and z == pytest.approx(1 + 4 * 0.25 - 0.5 * G * 0.25**2)
    assert simulate([0, -2, 1.0], [0, -1, 4]).net_crossing() is None


# ---- camera ---------------------------------------------------------------------------


def test_camera_sees_whole_court_and_matches_opencv():
    cam = Camera.look_at()
    pts = np.c_[CORNERS_M, np.zeros(4)]
    px = cam.project(pts)
    assert np.all((px >= 0) & (px < [cam.width, cam.height]))
    cv_px, _ = cv2.projectPoints(pts, cam.rvec, cam.t, cam.K, np.zeros(5))
    np.testing.assert_allclose(px, cv_px.reshape(-1, 2), atol=1e-6)
    np.testing.assert_allclose(cam.project([[0, 0, 0]]), [[960, 540]], atol=1e-6)  # looks at net


# ---- synthetic match ------------------------------------------------------------------


@pytest.fixture(scope="module")
def match():
    return synth_match(seed=3, n_rallies=8, fmt="doubles", created_at="2026-11-14T00:00:00Z")


def test_synth_validates_and_is_deterministic(match):
    Match.model_validate(match)
    again = synth_match(seed=3, n_rallies=8, fmt="doubles", created_at="2026-11-14T00:00:00Z")
    assert again == match


def test_synth_shots_are_reproducible_from_json(match):
    """p0, v0 and drag_coeff in the JSON regenerate the stored samples: the fit's ground truth."""
    for rally in match["rallies"]:
        for shot in rally["shots"]:
            tr = shot["trajectory"]
            f = simulate(tr["p0_m"], tr["v0_mps"], k=tr["drag_coeff"])
            t = np.array([s["t"] for s in tr["samples"]])
            p = np.array([s["p"] for s in tr["samples"]])
            np.testing.assert_allclose(f.position(t), p, atol=2e-3)
            _, z_net = f.net_crossing()
            assert z_net > NET_HEIGHT_CENTRE_M
            assert p[:, 2].max() <= CEILING_M
            assert p[-1, 1] * p[0, 1] < 0  # ends on the other side


def test_synth_timeline_is_consistent(match):
    for rally in match["rallies"]:
        shots = rally["shots"]
        for a, b in zip(shots, shots[1:], strict=False):
            assert b["hit_s"] == pytest.approx(a["end_s"], abs=1e-3)  # next hit = interception
            np.testing.assert_allclose(
                b["trajectory"]["p0_m"], a["trajectory"]["samples"][-1]["p"], atol=2e-3
            )
        assert "landing" in shots[-1] and all("landing" not in s for s in shots[:-1])
        assert shots[-1]["trajectory"]["samples"][-1]["p"][2] == pytest.approx(0, abs=1e-3)


def test_synth_2d_track_is_projection_of_flight(match):
    cam = Camera.look_at()
    by_frame = {d["frame"]: d["p_px"] for d in match["shuttle_track"]}
    fps = match["video"]["fps"]
    shot = match["rallies"][0]["shots"][0]
    tr = shot["trajectory"]
    f = simulate(tr["p0_m"], tr["v0_mps"], k=tr["drag_coeff"])
    for fr in range(shot["hit_frame"], shot["end_frame"]):
        if fr in by_frame:
            t = np.clip(fr / fps - shot["hit_s"], 0, f.t_end)
            np.testing.assert_allclose(cam.project(f.position(t)[None])[0], by_frame[fr], atol=0.05)
