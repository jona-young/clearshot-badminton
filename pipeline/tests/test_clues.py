import numpy as np

from clearshot.clues import two_piles


def test_two_piles_finds_the_swapped_stretches():
    rng = np.random.default_rng(0)
    a, b = np.array([0.0, 0.0, 5.0]), np.array([3.0, 1.0, 4.0])  # two partners' clues
    swapped = rng.random(20) < 0.5
    X = np.array([[b, a] if s else [a, b] for s in swapped]) + rng.normal(0, 0.2, (20, 2, 3))
    way, c1, c2 = two_piles(X)
    assert (way == swapped).all() or (way == ~swapped).all()  # which pile is person 0 is free
    assert min(np.linalg.norm(c1 - a), np.linalg.norm(c1 - b)) < 0.3
