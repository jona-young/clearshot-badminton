import numpy as np
import pytest

from clearshot.physics.camera import Camera
from clearshot.physics.fit import fit_shot, fly, ray_at_height
from clearshot.physics.flight import simulate
from clearshot.physics.synth import synth_match

CAM = Camera.look_at()


def shots_with_tracks(noise: float, rallies: int = 2, seed: int = 3):
    """(shot, seconds since hit, pixels) for every shot of a synthetic match."""
    m = synth_match(seed=seed, n_rallies=rallies, fmt="doubles", pixel_noise=noise)
    track = {d["frame"]: d["p_px"] for d in m["shuttle_track"]}
    for r in m["rallies"]:
        for s in r["shots"]:
            frames = [f for f in range(s["hit_frame"], s["end_frame"]) if f in track]
            if len(frames) >= 8:
                t = np.array(frames) / 60 - s["hit_s"]
                yield s, t, np.array([track[f] for f in frames])


def landing_error_m(shot, fit) -> float:
    f = fit.flight()
    return float(np.linalg.norm(f.position(f.t_end)[:2] - np.array(shot["landing"]["p_m"])))


def test_fly_matches_the_exact_flight():
    f = simulate([0, -6, 2.5], [0, 60, -8], 0.215)  # a smash: the hardest case for RK4
    t = np.linspace(0, f.t_end, 50)
    np.testing.assert_allclose(fly(f.p0, f.v0, f.k, t), f.position(t), atol=1e-4)


def test_ray_at_height_lands_on_the_pixel():
    p = ray_at_height(CAM, np.array([900.0, 400.0]), 1.7)
    assert p[2] == pytest.approx(1.7)
    np.testing.assert_allclose(CAM.project(p[None])[0], [900, 400], atol=1e-6)


def test_perfect_dots_give_back_the_true_flight():
    for shot, t, px in shots_with_tracks(noise=0.0):
        fit = fit_shot(CAM, t, px)
        assert fit.rmse_px < 0.5
        assert fit.flight().peak_height() == pytest.approx(shot["peak_height_m"], abs=0.05)
        if shot.get("landing"):
            assert landing_error_m(shot, fit) < 0.05


def test_noisy_dots_still_give_landing_and_height_within_centimetres():
    landings, peaks = [], []
    for shot, t, px in shots_with_tracks(noise=1.0):
        fit = fit_shot(CAM, t, px)
        peaks.append(abs(fit.flight().peak_height() - shot["peak_height_m"]))
        if shot.get("landing"):
            landings.append(landing_error_m(shot, fit))
    assert landings and np.median(landings) < 0.15
    assert np.median(peaks) < 0.10


def test_a_warm_started_fit_matches_a_fresh_one():
    # growing a flight refits it from its fit with fewer dots (shot_finder.py)
    for _, t, px in list(shots_with_tracks(noise=1.0, rallies=1))[:3]:
        fresh = fit_shot(CAM, t, px)
        warm = fit_shot(CAM, t, px, guess=fit_shot(CAM, t[:-5], px[:-5]))
        assert warm.rmse_px < fresh.rmse_px + 0.1
        assert np.allclose(warm.p0, fresh.p0, atol=0.05)


def test_knowing_where_the_hitter_stands_fixes_the_depth_of_a_short_piece():
    # the first ~0.15 s after a hit is nearly a straight line: depth is hard to read
    for shot, t, px in list(shots_with_tracks(noise=1.0, rallies=2))[:6]:
        true_p0 = np.array(shot["trajectory"]["p0_m"])
        feet = true_p0[:2] + [0.3, -0.4]  # the hitter stands within reach of the shuttle
        fit = fit_shot(CAM, t[:9], px[:9], start_xy=feet)
        assert np.hypot(*(fit.p0[:2] - true_p0[:2])) < 1.0


def test_knowing_where_the_receiver_stands_fixes_the_depth_of_the_end():
    # the same for the end of a short piece: it is where the next hitter stands
    for shot, t, px in list(shots_with_tracks(noise=1.0, rallies=2))[:6]:
        tr = shot["trajectory"]
        p0, v0, k = np.array(tr["p0_m"]), np.array(tr["v0_mps"]), tr["drag_coeff"]
        true_end = fly(p0, v0, k, t[:9])[-1]
        receiver = true_end[:2] + [0.3, -0.4]  # within reach of the shuttle
        fit = fit_shot(CAM, t[:9], px[:9], end_xy=receiver)
        end = fly(fit.p0, fit.v0, fit.k, t[:9])[-1]
        assert np.hypot(*(end[:2] - true_end[:2])) < 1.0
