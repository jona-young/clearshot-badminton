from clearshot.court import COURT_POINTS_M
from clearshot.phase0.court_picker import SUGGESTED, next_point, try_court


def test_suggested_covers_every_point_once():
    assert sorted(SUGGESTED) == sorted(COURT_POINTS_M)
    assert SUGGESTED[:4] == ["far-left", "far-right", "near-left", "near-right"]


def test_skipping_cut_off_corners_moves_on_to_the_service_line():
    placed = {"far-left": (0, 0), "far-right": (1, 0)}
    assert next_point(placed, set(), after="far-right") == "near-left"
    assert next_point(placed, {"near-left", "near-right"}, after="near-right") == (
        "near-long-service-left"
    )


def test_three_points_are_not_a_court_yet():
    assert (
        try_court({"far-left": (500, 300), "far-right": (1400, 300), "near-left": (0, 1000)})
        is None
    )
