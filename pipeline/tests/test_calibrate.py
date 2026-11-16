import numpy as np
import pytest

from clearshot.physics.calibrate import CORNERS_3D, calibrate, focal_guess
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
