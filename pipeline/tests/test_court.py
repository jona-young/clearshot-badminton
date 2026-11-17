import json

import numpy as np
import pytest

from clearshot.court import CORNER_NAMES, CORNERS_M, COURT_POINTS_M, CourtPlane
from clearshot.physics.camera import Camera

# a camera close behind the baseline: the near corners fall just below the bottom of the
# picture, the near long service line is still in it
CLOSE = Camera.look_at((0, -9.5, 3.5), (0, -1, 0), focal_px=1000)

# what the friend's videos show: far corners plus the near service lines
NEAR_CUT = [
    "far-left",
    "far-right",
    "near-long-service-left",
    "near-long-service-right",
    "near-short-service-left",
    "near-short-service-right",
]


def project(cam: Camera, names) -> dict[str, np.ndarray]:
    pts = np.array([COURT_POINTS_M[k] for k in names])
    return dict(zip(names, cam.project(np.c_[pts, np.zeros(len(pts))]), strict=True))


def test_point_table():
    assert len(COURT_POINTS_M) == 30  # 2 sides x 3 lines across x 5 lines along
    assert COURT_POINTS_M["near-left"] == (-3.05, -6.7)
    assert COURT_POINTS_M["far-long-service-singles-right"] == pytest.approx((2.59, 5.94))
    assert COURT_POINTS_M["near-short-service-centre"] == (0.0, -1.98)


def test_close_camera_really_cuts_off_the_near_corners():
    near = CLOSE.project(np.array([[-3.05, -6.7, 0], [3.05, -6.7, 0]]))
    assert (near[:, 1] > CLOSE.height).all()
    seen = np.array(list(project(CLOSE, NEAR_CUT).values()))
    assert (seen[:, 1] < CLOSE.height).all()


def test_hidden_corners_come_out_where_the_camera_puts_them():
    court = CourtPlane(project(CLOSE, NEAR_CUT))
    true = CLOSE.project(np.c_[CORNERS_M, np.zeros(4)])
    np.testing.assert_allclose(court.corners_px, true, atol=1e-3)
    np.testing.assert_allclose(court.residuals_px(), 0, atol=1e-3)


def test_a_bad_click_shows_up_in_the_residuals():
    # with 6 points the fit spreads one bad click over its neighbours, so this says "a
    # click is off", not reliably which one
    clicks = project(CLOSE, NEAR_CUT)
    clicks["near-short-service-left"] = clicks["near-short-service-left"] + [25, 0]
    assert CourtPlane(clicks).residuals_px().max() > 10


@pytest.mark.parametrize(
    "names",
    [
        ["far-left", "far-right", "near-left"],  # only 3
        ["far-left", "far-back-centre", "far-right", "far-back-singles-left"],  # one line
    ],
)
def test_too_few_or_lined_up_points_are_refused(names):
    with pytest.raises(ValueError, match="at least 4"):
        CourtPlane(project(CLOSE, names))


def test_unknown_point_names_are_refused():
    with pytest.raises(ValueError, match="unknown"):
        CourtPlane({"near-left-ish": [0, 0], **project(CLOSE, NEAR_CUT)})


def test_four_corner_list_still_works_and_old_files_load(tmp_path):
    corners = [[100, 700], [1180, 700], [900, 300], [380, 300]]
    np.testing.assert_allclose(CourtPlane(corners).corners_px, corners, atol=1e-3)
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"corner_order": list(CORNER_NAMES), "corners_px": corners}))
    np.testing.assert_allclose(CourtPlane.load(old).corners_px, corners, atol=1e-3)


def test_save_load_keeps_the_clicked_points(tmp_path):
    court = CourtPlane(project(CLOSE, NEAR_CUT))
    court.save(tmp_path / "c.json")
    data = json.loads((tmp_path / "c.json").read_text())
    assert list(data["points_px"]) == NEAR_CUT
    assert len(data["corners_px"]) == 4  # still there for readers that only know corners
    back = CourtPlane.load(tmp_path / "c.json")
    assert back.names == NEAR_CUT
    np.testing.assert_allclose(back.corners_px, court.corners_px, atol=0.2)
