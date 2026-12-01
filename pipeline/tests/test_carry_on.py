from clearshot.hit_names import RALLY_PAUSE_S, Hit, Rally, carry_on, keep_heard

FPS = 30.0
GAP = round(RALLY_PAUSE_S * FPS)


def rally(frames, end=None):
    r = Rally(frames[0], end or frames[-1], True)
    r.hits = [Hit(f, True, 0) for f in frames]
    return r


def frames(rallies):
    return [[h.frame for h in r.hits] for r in rallies]


def test_dip_mid_rally_is_bridged_and_rallies_join():
    # live/dead kept 100-130 and 200-230; the panel also found 160 (in the dip)
    kept = [rally([100, 130]), rally([200, 230], end=260)]
    every = [(f, True) for f in (100, 130, 160, 200, 230)]
    out = carry_on(kept, every, FPS)
    assert frames(out) == [[100, 130, 160, 200, 230]]
    assert out[0].serve_frame == 100 and out[0].end_frame == 260


def test_carries_on_after_last_kept_hit_until_a_pause():
    out = carry_on([rally([100, 130])], [(f, True) for f in (100, 130, 160, 160 + GAP + 1)], FPS)
    assert frames(out) == [[100, 130, 160]]


def test_hits_before_a_rally_and_in_dead_time_are_not_added():
    out = carry_on([rally([500, 530])], [(f, True) for f in (10, 480, 500, 530)], FPS)
    assert frames(out) == [[500, 530]]


def test_long_pause_inside_a_kept_rally_splits_it():
    r = rally([100, 100 + GAP + 5])
    r.hits[1].near = False
    out = carry_on([r], [(100, True), (100 + GAP + 5, False)], FPS)
    assert frames(out) == [[100], [100 + GAP + 5]]
    assert out[1].serve_near is False


def test_keep_heard_drops_quiet_carried_hits_but_never_the_serve():
    out = carry_on([rally([100, 130])], [(f, True) for f in (100, 130, 160, 190)], FPS)
    out = keep_heard(out, {130, 190})
    assert frames(out) == [[100, 130, 190]]
    assert out[0].end_frame == 190
