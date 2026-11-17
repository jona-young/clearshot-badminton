import pytest

pytest.importorskip("torch")  # ShuttleTrack lives in phase0/shuttle.py, which imports torch
from clearshot.phase0.shuttle_chain import best_chain, chain_track  # noqa: E402

W, FPS = 1920, 60.0


def test_smooth_weaker_shuttle_beats_a_stronger_one_that_jumps_around():
    # our shuttle moves smoothly (score 0.6); another court's spot flips sides (score 0.9)
    cands = []
    for f in range(30):
        ours = [600.0 + 8 * f, 500.0, 0.6]
        other = [100.0 if f % 2 else 1800.0, 200.0, 0.9]
        cands.append([other, ours])
    chosen = best_chain(cands, W, FPS)
    assert all(c[0] == pytest.approx(600 + 8 * f) for f, c in enumerate(chosen))


def test_single_clear_spot_is_followed():
    cands = [[[300.0 + 5 * f, 400.0, 0.8]] for f in range(20)]
    assert all(
        c is not None and c[0] == 300 + 5 * f for f, c in enumerate(best_chain(cands, W, FPS))
    )


def test_weak_spots_only_means_no_shuttle():
    cands = [[[300.0, 400.0, 0.31]] if f % 3 else [] for f in range(30)]  # faint flicker
    assert all(c is None for c in best_chain(cands, W, FPS))


def test_spot_over_our_court_beats_one_off_to_the_side():
    corners = [[400, 1000], [1500, 1000], [1300, 400], [600, 400]]
    # equally strong and equally smooth; one is over our court, one far to the left
    cands = [[[100.0, 600.0 + f, 0.7], [900.0, 600.0 + f, 0.7]] for f in range(20)]
    assert all(c[0] == 900.0 for c in best_chain(cands, W, FPS, corners))


def test_chain_track_marks_chosen_frames_as_tracknet():
    cands = [[[300.0, 400.0, 0.8]], [], [[310.0, 400.0, 0.8]]]
    t = chain_track(cands, W, FPS)
    assert list(t.source) == [1, 0, 1]  # nothing to pick in frame 1
