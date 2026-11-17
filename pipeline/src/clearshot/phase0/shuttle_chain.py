"""Pick the shuttle from TrackNet's candidate spots by choosing the best chain over time.

TrackNet's heatmap often has several shuttle-like spots in a frame: our shuttle, shuttles on
other courts, a white shoe. Taking one spot per frame on its own (the biggest, or the
strongest) jumps between them. Here every frame keeps up to 4 candidates plus the option
"no shuttle", and we choose the whole chain at once:

  points   each spot adds its heatmap score; spots over our court (or straight above it)
           add a bonus, spots off to the side lose points
  jumps    moving between frames costs points, quadratically: small steps are nearly free,
           a jump across the screen is very expensive
  gaps     switching to or from "no shuttle" costs a fixed amount, so the chain neither
           drops the shuttle for nothing nor clings to a weak spot

The best chain is found with the Viterbi algorithm (dynamic programming): going frame by
frame, keep for each candidate only the best chain that ends there. That is O(n * k^2) for n
frames and k candidates, instead of trying all k^n chains.

Measured on bench clip 001 (rally frames, against the hand labels): the real shuttle is among
the candidates 97% of the time. Today's pick (biggest spot) is right 62% of the time, the
strongest spot 70%, this chain 82% (precision 59% -> 76%). Jump costs from 0.2 to 0.3 score
the same; the court bonus is worth about 4 points.
"""

from __future__ import annotations

import numpy as np

from clearshot.phase0.shuttle import ShuttleTrack

W_PEAK = 1.0  # points per unit of heatmap score
COURT_BONUS = 0.3  # over our court or straight above it
OFF_COURT = -0.5  # off to the side
NONE_SCORE = 0.45  # "no shuttle" is worth this much per frame
W_JUMP = 0.3  # cost of a jump of one max_step; grows with the square of the distance
GAP_COST = 0.6  # switching between a spot and "no shuttle"
MAX_STEP_FRAC = 0.04  # of image width per frame at 60 fps: a fast shot's step


def court_test(corners_px, width: int):
    """True for pixels over our court or straight above it (the shuttle flies high), widened
    sideways by 15%. Same region as the labeller's off-court filter."""
    import cv2

    if corners_px is None:
        return lambda x, y: True
    c = np.asarray(corners_px, float)
    hull = cv2.convexHull(np.vstack([c, c - [0, 10_000]]).astype(np.float32)).reshape(-1, 2)
    cx = c[:, 0].mean()
    hull[:, 0] = cx + (hull[:, 0] - cx) * 1.15
    poly = hull.astype(np.float32)
    return lambda x, y: cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def best_chain(
    candidates: list[list[list[float]]], width: int, fps: float, corners_px=None
) -> list[list[float] | None]:
    """candidates[f] = [[x, y, peak], ...] for frame f. Returns the chosen [x, y, peak] or
    None for every frame."""
    n = len(candidates)
    if n == 0:
        return []
    max_step = MAX_STEP_FRAC * width * 60.0 / fps
    on_court = court_test(corners_px, width)

    def points(c: list[float]) -> float:
        return W_PEAK * c[2] + (COURT_BONUS if on_court(c[0], c[1]) else OFF_COURT)

    # state 0 is "no shuttle"; states 1.. are the frame's candidates
    score = np.array([NONE_SCORE] + [points(c) for c in candidates[0]])
    back: list[np.ndarray] = []
    for f in range(1, n):
        prev, cur = candidates[f - 1], candidates[f]
        node = np.array([NONE_SCORE] + [points(c) for c in cur])
        # trans[i, j]: from state i in frame f-1 to state j in frame f
        trans = np.full((len(prev) + 1, len(cur) + 1), -GAP_COST)
        trans[0, 0] = 0.0
        if prev and cur:
            a = np.array(prev)[:, :2]
            b = np.array(cur)[:, :2]
            d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) / max_step
            trans[1:, 1:] = -W_JUMP * d**2
        total = score[:, None] + trans  # (prev states, cur states)
        best_prev = total.argmax(axis=0)
        score = total[best_prev, np.arange(total.shape[1])] + node
        back.append(best_prev)

    # walk back from the best final state
    out: list[list[float] | None] = [None] * n
    s = int(score.argmax())
    for f in range(n - 1, -1, -1):
        out[f] = None if s == 0 else list(candidates[f][s - 1])
        if f > 0:
            s = int(back[f - 1][s])
    return out


def chain_track(
    candidates: list[list[list[float]]], width: int, fps: float, corners_px=None
) -> ShuttleTrack:
    """The chosen chain as a raw ShuttleTrack (source 1 = TrackNet), ready for inpainting."""
    chosen = best_chain(candidates, width, fps, corners_px)
    n = len(chosen)
    x, y, conf = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    src = np.zeros(n, np.int64)
    for f, c in enumerate(chosen):
        if c is not None:
            x[f], y[f], conf[f], src[f] = c[0], c[1], c[2], 1
    return ShuttleTrack(x=x, y=y, conf=conf, source=src)
