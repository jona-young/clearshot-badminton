import numpy as np

from clearshot.physics.camera import Camera
from clearshot.physics.fit import FitResult
from clearshot.physics.flight import DEFAULT_K
from clearshot.physics.synth import synth_match
from clearshot.shot_finder import (
    Piece,
    Rally,
    _fit,
    drop_dead_hits,
    drop_moving_starts,
    find_pieces,
    find_rallies,
    group_rallies,
    join_cut_pieces,
    move_starts_back,
    rally_winners,
    refit_serves,
)

CAM = Camera.look_at()
FPS = 60.0


def track(m: dict):
    n = m["video"]["frame_count"]
    x, y = np.full(n, np.nan), np.full(n, np.nan)
    for d in m["shuttle_track"]:
        x[d["frame"]], y[d["frame"]] = d["p_px"]
    return x, y, ~np.isnan(x)


def test_finds_the_hits_and_landing_of_a_synthetic_rally():
    m = synth_match(seed=3, n_rallies=1, fmt="singles", pixel_noise=1.0)  # 3 shots, 4 s
    truth = m["rallies"][0]["shots"]
    rallies = find_rallies(CAM, *track(m), FPS)
    assert len(rallies) == 1
    found = [p.start for p in rallies[0].shots]
    assert len(found) == len(truth)
    for f, s in zip(found, truth, strict=True):
        assert abs(f - s["hit_frame"]) <= 2  # within ~0.03 s
    flight = rallies[0].shots[-1].fit.flight()
    land = flight.position(flight.t_end)[:2]
    assert np.hypot(*(land - truth[-1]["landing"]["p_m"])) < 0.5


def test_junk_between_rallies_makes_no_rally():
    # a shuttle held still for 2 s, then carried slowly across the image for 2 s
    n = 240
    x = np.r_[np.full(120, 900.0), np.linspace(900, 1100, 120)]
    y = np.r_[np.full(120, 600.0), np.linspace(600, 590, 120)]
    x, y = x + np.random.default_rng(0).normal(0, 1, n), y
    assert find_rallies(CAM, x, y, np.ones(n, bool), FPS) == []


def test_a_track_shorter_than_one_flight_gives_no_pieces():
    x = np.full(5, 900.0)
    assert find_pieces(CAM, x, x, np.ones(5, bool), FPS) == []


def piece(start: int, end: int, over_net: bool, z: float = 1.5) -> Piece:
    """A shot from the near side hit at height z (1.5 m looks like a serve): high over the
    net, or a low push that drops short."""
    v0 = [0.0, 14.0, 5.0] if over_net else [0.0, 3.0, 0.0]
    fit = FitResult(p0=np.array([0.0, -4.0, z]), v0=np.array(v0), k=DEFAULT_K, rmse_px=1.0,
                    n_points=end - start)  # fmt: skip
    return Piece(start=start, end=end, fit=fit)


def test_a_piece_is_a_rally_shot_only_when_it_crosses_the_net_high():
    assert piece(0, 30, over_net=True).rally_shot
    assert not piece(0, 30, over_net=False).rally_shot
    off_court = piece(0, 30, over_net=True)
    off_court.fit.p0[1] = -11.0  # starts 4 m behind the baseline
    assert not off_court.rally_shot


def test_rally_shots_close_in_time_are_one_rally_with_a_final_shot():
    pieces = [
        piece(100, 140, True),
        piece(140, 180, True),
        piece(180, 200, False),  # final shot: into the net
        piece(220, 240, False),  # junk after the rally
        piece(2000, 2040, True),  # far later: a lone shot, not a rally
    ]
    rallies = group_rallies(pieces, FPS)
    assert len(rallies) == 1
    assert [p.start for p in rallies[0].shots] == [100, 140, 180]


def test_one_missed_shot_does_not_split_a_rally():
    # a high clear lost off the top of the frame leaves a ~2 s gap between rally shots; the
    # shot after it is hit overhead (2.5 m), so it doesn't look like a serve
    pieces = [piece(100, 140, True), piece(140, 180, True), piece(300, 340, True, z=2.5)]
    assert len(group_rallies(pieces, FPS)) == 1
    pieces[2] = piece(400, 440, True)  # 3.7 s later: more than one flight, so not this rally
    rallies = group_rallies(pieces, FPS)  # (and alone it is no rally: it is dropped)
    assert [[p.start for p in r.shots] for r in rallies] == [[100, 140]]


def test_a_serve_after_a_pause_starts_a_new_rally():
    # the shuttle passed back over the net (hit high, 2.2 m), then a 1.3 s pause, then a serve
    pieces = [
        piece(100, 140, True, z=2.2),
        piece(140, 180, True, z=2.2),
        piece(180, 200, False, z=2.2),
        piece(260, 300, True),  # serve-like: hit at 1.5 m, 1.3 s after the last rally shot
        piece(300, 340, True, z=2.5),
    ]
    rallies = group_rallies(pieces, FPS)
    # the pass-back alone: 3 shots without a serve, so it is still a rally (unavoidable)
    assert [[p.start for p in r.shots] for r in rallies] == [[100, 140, 180], [260, 300]]
    # a low shot right after the last one (0.2 s) is just the next rally shot
    pieces[3] = piece(212, 300, True)
    assert len(group_rallies(pieces, FPS)) == 1


def test_a_short_rally_without_a_serve_is_dropped():
    two_high = [piece(100, 140, True, z=2.2), piece(140, 180, True, z=2.5)]
    assert group_rallies(two_high, FPS) == []
    three_high = [*two_high, piece(180, 220, True, z=2.5)]
    assert len(group_rallies(three_high, FPS)) == 1


def test_a_short_rally_that_starts_while_players_walk_is_dropped():
    pass_back = Rally(shots=[piece(100, 140, True), piece(140, 180, True)])
    long_rally = Rally(shots=[piece(500 + 40 * i, 540 + 40 * i, True) for i in range(4)])
    serve = Rally(shots=[piece(1000, 1040, True), piece(1040, 1080, True)])
    moved = {100: 0.8, 500: 0.8, 1000: 0.1}  # walking, walking, still
    kept = drop_moving_starts([pass_back, long_rally, serve], moved.get)
    assert kept == [long_rally, serve]  # a long rally is kept: its serve may have been missed
    assert drop_moving_starts([pass_back], lambda f: None) == [pass_back]  # unknown: kept


def test_hits_in_dead_time_are_dropped():
    live = np.zeros(3000)
    live[1000:1300] = 0.9  # a rally from frame 1000 (16.7 s) to 1300
    rally = Rally(shots=[piece(1000, 1040, True), piece(1040, 1080, True)])
    late_serve = Rally(shots=[piece(970, 1000, True)])  # detector turns live 0.5 s after it
    after_end = Rally(shots=[piece(1250, 1290, True), piece(1400, 1440, True)])
    between = Rally(shots=[piece(2000, 2040, True), piece(2040, 2080, True)])
    kept = drop_dead_hits([rally, late_serve, after_end, between], live, FPS)
    assert kept[0] == rally
    assert kept[1] == late_serve
    assert [p.start for p in kept[2].shots] == [1250]  # the hit 1.7 s after the end is dropped
    assert len(kept) == 3  # the rally with only dead hits is gone


def flight_to_floor(start: int, v0: list[float], y0: float = -4.0, z0: float = 2.0) -> Piece:
    """A shot from (0, y0, z0) whose dots follow it all the way to the floor."""
    fit = FitResult(p0=np.array([0.0, y0, z0]), v0=np.array(v0), k=DEFAULT_K, rmse_px=1.0,
                    n_points=10)  # fmt: skip
    t_end = fit.flight().t_end
    return Piece(start=start, end=start + round(t_end * FPS), fit=fit)


def test_the_winner_comes_from_where_the_last_shot_lands():
    serve = piece(0, 30, True)
    rally_in = Rally(shots=[serve, flight_to_floor(30, [0.0, 12.0, 4.0])])  # lands far side, in
    rally_out = Rally(shots=[serve, flight_to_floor(30, [0.0, 40.0, 8.0])])  # past the baseline
    rally_net = Rally(shots=[serve, flight_to_floor(30, [0.0, 2.0, 0.0])])  # drops on own side
    assert rally_winners([rally_in], FPS, 3.05) == ["near"]
    assert rally_winners([rally_out], FPS, 3.05) == ["far"]
    assert rally_winners([rally_net], FPS, 3.05) == ["far"]


def test_when_the_last_shot_was_cut_short_the_next_serve_decides():
    # the last shot's dots stop 0.5 s after the hit, long before it would land "in": it was
    # returned, so its landing means nothing; the next rally is served from the far side
    cut = flight_to_floor(30, [0.0, 12.0, 4.0])
    cut.end = 30 + round(0.5 * FPS)
    far_serve = piece(500, 530, True)
    far_serve.fit.p0[1] = 3.0
    rallies = [
        Rally(shots=[piece(0, 30, True), cut]),
        Rally(shots=[far_serve, piece(530, 560, True)]),
    ]
    assert rally_winners(rallies, FPS, 3.05)[0] == "far"
    rallies[1].shots[0].fit.p0[2] = 2.5  # next "serve" hit overhead: no hint, landing it is
    assert rally_winners(rallies, FPS, 3.05)[0] == "near"


def test_inside_a_rally_the_hitter_is_looked_up_on_the_other_side():
    m = synth_match(seed=3, n_rallies=1, fmt="singles", pixel_noise=1.0)  # 3 shots
    asked = []

    def hitter_at(frame, px, side):
        asked.append((frame, side))
        return None  # nobody found: the fit runs without a pull

    rallies = find_rallies(CAM, *track(m), FPS, hitter_at=hitter_at)
    starts = [p.start for p in rallies[0].shots]
    sides = {f: s for f, s in asked if f in starts[1:] and s is not None}
    first_side = "near" if rallies[0].shots[0].fit.p0[1] < 0 else "far"
    other = "far" if first_side == "near" else "near"
    assert sides[starts[1]] == other  # the 2nd shot is looked up across the net
    assert sides[starts[2]] == first_side  # and the 3rd back again


def test_a_shot_that_starts_late_is_moved_back_to_the_hit():
    # the first dots after a hit are sometimes not accepted, so the shot starts late
    m = synth_match(seed=3, n_rallies=1, fmt="singles", pixel_noise=1.0)
    x, y, vis = track(m)
    pieces = find_pieces(CAM, x, y, vis, FPS)
    k = next(i for i, p in enumerate(pieces) if i and p.rally_shot and pieces[i - 1].end == p.start)
    hit = pieces[k].start
    frames = np.flatnonzero(vis)
    late = np.flatnonzero(frames >= hit + 6)[0]
    end = np.searchsorted(frames, pieces[k].end, "right")
    fit = _fit(CAM, frames[late:end], np.c_[x[frames], y[frames]][late:end], FPS)
    delayed = list(pieces)
    delayed[k] = Piece(int(frames[late]), pieces[k].end, fit)
    assert delayed[k].rally_shot
    moved = move_starts_back(delayed, CAM, x, y, vis, FPS, lambda f, px, side: None)
    assert abs(moved[k].start - hit) <= 2
    assert moved[k - 1].end <= moved[k].start  # the previous piece no longer overlaps it


def test_a_misplaced_serve_before_a_rally_is_refit_from_across_the_net():
    m = synth_match(seed=2, n_rallies=1, fmt="singles", pixel_noise=1.0)  # 6 shots
    x, y, vis = track(m)
    pieces = find_pieces(CAM, x, y, vis, FPS)
    serve = pieces[0]
    server = "near" if serve.fit.p0[1] < 0 else "far"
    # the serve's flight comes out misplaced: it drops on the server's side, no shot
    drop = FitResult(p0=serve.fit.p0.copy(), v0=np.array([0.0, 0.0, -1.0]), k=DEFAULT_K,
                     rmse_px=1.0, n_points=10)  # fmt: skip
    pieces[0] = Piece(serve.start, serve.end, drop)
    assert not pieces[0].rally_shot
    assert group_rallies(pieces, FPS)[0].shots[0] is pieces[1]  # the rally starts at the return

    def hitter_at(frame, px, side):  # each side's player stands where the synthetic one hit
        shot = next(s for s in m["rallies"][0]["shots"] if s["hit_frame"] >= frame - 2)
        p0 = np.array(shot["trajectory"]["p0_m"][:2])
        return p0 if side is None or (p0[1] < 0) == (side == "near") else None

    out = refit_serves(pieces, CAM, x, y, vis, FPS, hitter_at)
    assert out[0].rally_shot
    assert ("near" if out[0].fit.p0[1] < 0 else "far") == server


def test_a_shot_cut_in_two_right_after_the_hit_is_joined_again():
    m = synth_match(seed=3, n_rallies=1, fmt="singles", pixel_noise=1.0)
    x, y, vis = track(m)
    pieces = find_pieces(CAM, x, y, vis, FPS)
    k = next(i for i, p in enumerate(pieces) if p.rally_shot and p.end - p.start > 30)
    shot = pieces[k]
    frames = np.flatnonzero(vis)
    px = np.c_[x[frames], y[frames]]
    lo, hi = np.searchsorted(frames, shot.start), np.searchsorted(frames, shot.end, "right")
    cut = int(frames[lo + 9])
    # the first piece comes out too short to cross the net; the rest is its own piece
    drop = FitResult(p0=shot.fit.p0.copy(), v0=np.array([0.0, 0.0, -1.0]), k=DEFAULT_K,
                     rmse_px=1.0, n_points=10)  # fmt: skip
    rest = _fit(CAM, frames[lo + 9 : hi], px[lo + 9 : hi], FPS)
    cut_up = (
        pieces[:k] + [Piece(shot.start, cut, drop), Piece(cut, shot.end, rest)] + pieces[k + 1 :]
    )
    assert not cut_up[k].rally_shot

    out = join_cut_pieces(cut_up, CAM, x, y, vis, FPS, lambda f, px, side: None)
    assert len(out) == len(pieces)
    assert (out[k].start, out[k].end) == (shot.start, shot.end) and out[k].rally_shot
    assert [p.start for p in out] == [p.start for p in pieces]  # real hits are never joined over
