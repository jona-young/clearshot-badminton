"""Fit a 3D shuttle flight to one shot's 2D track (pixels over time) from a single camera.

The unknowns are where the shot starts (p0, metres), how it was hit (v0, m/s) and, for long
shots, the shuttle's drag (k). For a guess of those we fly the shuttle with the same physics
as flight.py, project every position into the camera, and measure how far the projected dots
are from the detected dots. scipy's least_squares then nudges the guess to shrink that
distance until it stops improving.

One camera can't see depth directly. Gravity fixes it: a fall of 9.81 m/s^2 looks smaller in
pixels when the shuttle is further away, so only one distance fits the curve of the track.

The flight is integrated here with a fixed-step Runge-Kutta (RK4) at 60 steps per second,
not scipy's solve_ivp: the fit runs the flight hundreds of times, and fixed-step RK4 is much
faster while staying within 0.03 mm of the exact path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from clearshot.physics.camera import Camera
from clearshot.physics.flight import DEFAULT_K, GRAVITY, simulate

K_BOUNDS = (0.12, 0.35)  # 1/m: terminal speeds ~5.3-9 m/s, wider than real shuttles
FIT_K_MIN_S = 0.8  # shorter shots don't curve enough to tell drag apart from speed
START_HEIGHTS_M = (0.6, 1.5, 2.6)  # contact heights to try: low lift, drive, overhead
# A shot's start can be pulled toward where the hitter stands (start_xy): one camera can't see
# depth, and a few dots after a hit fit flights at many depths almost equally well. Being
# START_SIGMA_M away from start_xy costs as much as one dot START_WEIGHT_PX off its flight.
# The same holds for the flight's last dot and end_xy: where the receiver stands, when the
# flight ends at the next hit (shot_finder.py).
START_SIGMA_M = 1.0  # feet-to-shuttle reach plus the error of the feet position
START_WEIGHT_PX = 5.0


@dataclass
class FitResult:
    p0: np.ndarray  # (3,) start position, m
    v0: np.ndarray  # (3,) start velocity, m/s
    k: float  # drag, 1/m
    rmse_px: float  # how far the fitted path's projection is from the dots
    n_points: int

    def flight(self, t_max: float = 5.0):
        """The fitted flight, continued until it reaches the floor (for the landing spot)."""
        return simulate(self.p0, self.v0, self.k, t_max=t_max)


STEPS_PER_S = 60  # RK4 stays within 0.03 mm of the exact path even for a smash


def fly(p0, v0, k: float, t) -> np.ndarray:
    """Positions (len(t), 3) at the times t (seconds after the hit, ascending), RK4.

    Plain Python floats on purpose: for 3-number vectors, numpy's per-call overhead is most of
    the cost, and this runs hundreds of times per fit (measured 4x faster than numpy)."""
    g = -GRAVITY[2]

    def acc(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
        s = k * math.sqrt(vx * vx + vy * vy + vz * vz)
        return -s * vx, -s * vy, -g - s * vz

    px, py, pz = (float(c) for c in p0)
    vx, vy, vz = (float(c) for c in v0)
    now, out = 0.0, []
    for target in t:
        span = float(target) - now
        if span > 0:
            n = max(1, math.ceil(span * STEPS_PER_S))
            h = span / n
            for _ in range(n):
                a1 = acc(vx, vy, vz)
                a2 = acc(vx + 0.5 * h * a1[0], vy + 0.5 * h * a1[1], vz + 0.5 * h * a1[2])
                a3 = acc(vx + 0.5 * h * a2[0], vy + 0.5 * h * a2[1], vz + 0.5 * h * a2[2])
                a4 = acc(vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
                px += h * (vx + h / 6 * (a1[0] + a2[0] + a3[0]))
                py += h * (vy + h / 6 * (a1[1] + a2[1] + a3[1]))
                pz += h * (vz + h / 6 * (a1[2] + a2[2] + a3[2]))
                vx += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
                vy += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
                vz += h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
            now = float(target)
        out.append((px, py, pz))
    return np.array(out)


def ray_at_height(cam: Camera, px: np.ndarray, z: float) -> np.ndarray:
    """The court point at height z that the camera sees at pixel px."""
    d = np.linalg.inv(cam.K) @ np.array([px[0], px[1], 1.0])
    d = cam.R.T @ d  # ray direction in the court frame
    c = cam.position
    s = (z - c[2]) / d[2]
    return c + s * d


def initial_guess(cam: Camera, t: np.ndarray, px: np.ndarray, z0: float) -> np.ndarray:
    """Start on the first dot's ray at height z0; end on the last dot's ray at a plausible
    height; pick v0 so a drag-free flight connects the two."""
    p_start = ray_at_height(cam, px[0], z0)
    z_end = max(0.3, z0 - 0.5)
    p_end = ray_at_height(cam, px[-1], z_end)
    T = max(float(t[-1]), 1e-3)
    v0 = (p_end - p_start) / T - 0.5 * GRAVITY * T
    return np.concatenate([p_start, v0])


def height_near(cam: Camera, px: np.ndarray, xy: np.ndarray) -> float:
    """Height of the point on pixel px's ray that passes closest above court point xy."""
    d = cam.R.T @ np.linalg.inv(cam.K) @ np.array([px[0], px[1], 1.0])
    c = cam.position
    s = float((np.asarray(xy) - c[:2]) @ d[:2] / (d[:2] @ d[:2]))
    return float(np.clip(c[2] + s * d[2], 0.3, 3.5))


def fit_shot(
    cam: Camera,
    t: np.ndarray,
    px: np.ndarray,
    guess: FitResult | None = None,
    start_xy: np.ndarray | None = None,
    end_xy: np.ndarray | None = None,
) -> FitResult:
    """t: seconds since the hit for each dot (ascending, t[0] may be > 0); px: (n, 2).
    guess: a fit of nearly the same dots (e.g. one dot fewer). The fit then starts from it
    alone instead of from START_HEIGHTS_M, which is ~3x faster.
    start_xy: where the hitter stands on the court (m), if known; pulls the start toward it.
    end_xy: where the receiver stands, if known; pulls the position at the last dot toward it."""
    t, px = np.asarray(t, float), np.asarray(px, float)
    fit_k = t[-1] - t[0] >= FIT_K_MIN_S
    pull = START_WEIGHT_PX / START_SIGMA_M

    def dots(params: np.ndarray) -> np.ndarray:
        k = params[6] if fit_k else DEFAULT_K
        proj = cam.project(fly(params[:3], params[3:6], k, t))
        return (proj - px).ravel()

    def residuals(params: np.ndarray) -> np.ndarray:
        if end_xy is None:
            if start_xy is None:
                return dots(params)
            return np.concatenate([dots(params), (params[:2] - start_xy) * pull])
        # fly once for both the dots and the end position
        pos = fly(params[:3], params[3:6], params[6] if fit_k else DEFAULT_K, t)
        r = [(cam.project(pos) - px).ravel()]
        if start_xy is not None:
            r.append((params[:2] - start_xy) * pull)
        r.append((pos[-1, :2] - end_xy) * pull)
        return np.concatenate(r)

    best = None
    if guess is not None:
        starts = [np.concatenate([guess.p0, guess.v0])]
    else:
        heights = list(START_HEIGHTS_M)
        if start_xy is not None:  # also start right above the hitter
            heights.insert(0, height_near(cam, px[0], start_xy))
        starts = [initial_guess(cam, t, px, z0) for z0 in heights]
    for x0 in starts:
        lo = [-10, -12, 0.0, -60, -60, -60]
        hi = [10, 12, 4.0, 60, 60, 60]
        if fit_k:
            x0 = np.append(x0, guess.k if guess is not None else DEFAULT_K)
            lo, hi = lo + [K_BOUNDS[0]], hi + [K_BOUNDS[1]]
        x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        r = least_squares(
            residuals, x0, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=3.0
        )
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    rmse = float(np.sqrt(np.mean(dots(p).reshape(-1, 2) ** 2) * 2))
    return FitResult(
        p0=p[:3], v0=p[3:6], k=float(p[6]) if fit_k else DEFAULT_K, rmse_px=rmse, n_points=len(t)
    )


def fit_shot_robust(
    cam: Camera,
    t: np.ndarray,
    px: np.ndarray,
    outlier_px: float = 15.0,
    min_keep: float = 0.6,
    guess: FitResult | None = None,
    start_xy: np.ndarray | None = None,
    end_xy: np.ndarray | None = None,
) -> tuple[FitResult, np.ndarray] | tuple[None, None]:
    """fit_shot, then drop dots that sit more than outlier_px off the fitted flight (another
    shuttle, a bad detection) and fit again, up to twice. Returns the fit and a mask of the
    dots it kept, or (None, None) when fewer than min_keep of the dots fit one flight: then
    the "shot" is probably two shots or mostly wrong dots, and no number is better than a
    wrong one."""
    t, px = np.asarray(t, float), np.asarray(px, float)
    keep = np.ones(len(t), bool)
    fit = None
    for _ in range(3):
        if keep.sum() < 8:
            return None, None
        # end_xy belongs to the last dot: if that dot is dropped, so is the pull
        end = end_xy if keep[-1] else None
        fit = fit_shot(cam, t[keep], px[keep], guess=guess, start_xy=start_xy, end_xy=end)
        err = np.linalg.norm(cam.project(fly(fit.p0, fit.v0, fit.k, t)) - px, axis=1)
        new_keep = err <= outlier_px
        if (new_keep == keep).all():
            break
        keep = new_keep
    if keep.mean() < min_keep or keep.sum() < 8:
        return None, None
    return fit, keep
