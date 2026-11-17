import numpy as np
import pytest

from clearshot.court import CORNERS_M, COURT_POINTS_M, CourtPlane
from clearshot.physics.calibrate import CORNERS_3D, calibrate, calibrate_court, focal_guess
from clearshot.physics.camera import Camera

CAMERAS = {
    "behind baseline": Camera.look_at(),
    "corner": Camera.look_at((-5, -9, 3.0), (0, 0, 0), focal_px=1200),
    "low and wide": Camera.look_at((0, -8.5, 2.0), (0, 0, 0), focal_px=900),
}


@pytest.mark.parametrize("name", CAMERAS)
def test_exact_corners_give_back_the_camera(name):
    true = CAMERAS[name]
    cam, err = calibrate(true.project(CORNERS_3D), true.width, true.height)
    assert err < 0.01
    assert cam.K[0, 0] == pytest.approx(true.K[0, 0], rel=1e-3)
    np.testing.assert_allclose(cam.position, true.position, atol=0.01)


def test_closed_form_focal_guess_is_close():
    true = CAMERAS["behind baseline"]
    f = focal_guess(true.project(CORNERS_3D), true.width, true.height)
    assert f == pytest.approx(true.K[0, 0], rel=0.01)


def test_clicks_off_by_a_pixel_still_place_the_camera_within_centimetres():
    rng = np.random.default_rng(0)
    true = CAMERAS["corner"]
    for _ in range(10):
        clicks = true.project(CORNERS_3D) + rng.normal(0, 1.0, (4, 2))
        cam, err = calibrate(clicks, true.width, true.height)
        assert err < 3
        assert cam.K[0, 0] == pytest.approx(true.K[0, 0], rel=0.03)
        assert np.linalg.norm(cam.position - true.position) < 0.2


def test_clicks_that_are_not_a_court_show_a_large_error():
    clicks = np.array([[100, 900], [1800, 950], [1000, 300], [1200, 700]], float)  # zig-zag
    _, err = calibrate(clicks, 1920, 1080)
    assert err > 20


# ---- any 4+ court points (near corners cut off) ----------------------------------------

CLOSE = Camera.look_at((0, -9.5, 3.5), (0, -1, 0), focal_px=1000)  # near corners just off-frame
NEAR_CUT = [
    "far-left",
    "far-right",
    "near-long-service-left",
    "near-long-service-right",
    "near-short-service-left",
    "near-short-service-right",
]


def court_points(names) -> np.ndarray:
    return np.array([COURT_POINTS_M[k] for k in names])


def test_far_corners_and_near_service_lines_give_back_the_camera():
    pts_m = court_points(NEAR_CUT)
    clicks = CLOSE.project(np.c_[pts_m, np.zeros(len(pts_m))])
    cam, err = calibrate(clicks, CLOSE.width, CLOSE.height, pts_m)
    assert err < 0.01
    assert cam.K[0, 0] == pytest.approx(CLOSE.K[0, 0], rel=1e-3)
    np.testing.assert_allclose(cam.position, CLOSE.position, atol=0.01)


def test_calibrate_court_uses_the_clicked_points():
    court = CourtPlane(
        {
            k: p
            for k, p in zip(
                NEAR_CUT, CLOSE.project(np.c_[court_points(NEAR_CUT), np.zeros(6)]), strict=True
            )
        }
    )
    cam, err = calibrate_court(court, CLOSE.width, CLOSE.height)
    assert err < 0.01
    np.testing.assert_allclose(cam.position, CLOSE.position, atol=0.01)


def test_near_service_lines_are_about_as_good_as_the_near_corners():
    """Same 1 px click noise. All 4 corners vs far corners + near long service line corners
    (12.64 m end to end instead of 13.4 m): the camera lands about as close either way."""
    rng = np.random.default_rng(1)
    swap = ["far-left", "far-right", "near-long-service-left", "near-long-service-right"]
    misses = {"corners": [], "service": []}
    for _ in range(40):
        for key, pts_m in (("corners", CORNERS_M), ("service", court_points(swap))):
            clicks = CLOSE.project(np.c_[pts_m, np.zeros(4)]) + rng.normal(0, 1.0, (4, 2))
            cam, _ = calibrate(clicks, CLOSE.width, CLOSE.height, pts_m)
            misses[key].append(np.linalg.norm(cam.position - CLOSE.position))
    corners, service = np.median(misses["corners"]), np.median(misses["service"])
    assert service < 0.2
    assert service < 1.5 * corners
