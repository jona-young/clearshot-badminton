"""Shuttle flight: point mass under gravity and quadratic drag.

    a = g - k |v| v,   g = (0, 0, -9.81) m/s^2,   k in 1/m

A falling shuttle settles at terminal speed v_t = sqrt(g / k). Measured terminal speeds for
feather shuttles are about 6.5-7 m/s, so k is about 0.20-0.23 /m. Court frame as in the match
schema: metres, origin at the net centre on the floor, y along the court, z up.
Written from first principles (clean-room; see docs/PLAN.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

G = 9.81
GRAVITY = np.array([0.0, 0.0, -G])
DEFAULT_K = 0.215  # 1/m  -> terminal speed ~6.75 m/s
NET_HEIGHT_CENTRE_M = 1.524
NET_HEIGHT_POSTS_M = 1.55


def terminal_speed(k: float) -> float:
    return float(np.sqrt(G / k))


def _rhs(k: float):
    def f(_t: float, s: np.ndarray) -> np.ndarray:
        v = s[3:]
        a = GRAVITY - k * np.linalg.norm(v) * v
        return np.concatenate([v, a])

    return f


@dataclass
class Flight:
    """Simulated flight from the hit until it reaches the floor (or t_max)."""

    p0: np.ndarray
    v0: np.ndarray
    k: float
    t_end: float
    landed: bool
    _sol: object  # scipy OdeSolution

    def state(self, t: np.ndarray | float) -> np.ndarray:
        """(..., 6) position + velocity at time(s) t in [0, t_end]."""
        return self._sol(np.asarray(t, dtype=float)).T  # type: ignore[operator]

    def position(self, t: np.ndarray | float) -> np.ndarray:
        return self.state(t)[..., :3]

    def sample(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Times 0, dt, 2dt, ... plus t_end, and positions there."""
        t = np.arange(0.0, self.t_end, dt)
        t = np.append(t, self.t_end) if self.t_end - t[-1] > 1e-9 else t
        return t, self.position(t)

    def net_crossing(self) -> tuple[float, float] | None:
        """(t, z) where the flight crosses y = 0, or None if it doesn't."""
        t, p = self.sample(1e-3)
        sign = np.sign(p[:, 1])
        idx = np.nonzero(sign[:-1] * sign[1:] < 0)[0]
        if len(idx) == 0:
            return None
        i = int(idx[0])
        # linear refine between samples
        f = p[i, 1] / (p[i, 1] - p[i + 1, 1])
        return float(t[i] + f * (t[i + 1] - t[i])), float(p[i, 2] + f * (p[i + 1, 2] - p[i, 2]))

    def peak_height(self) -> float:
        _, p = self.sample(1e-3)
        return float(p[:, 2].max())


def simulate(
    p0, v0, k: float = DEFAULT_K, t_max: float = 5.0, rtol: float = 1e-9, atol: float = 1e-9
) -> Flight:
    """Integrate from p0 (m) with velocity v0 (m/s) until z = 0 or t_max."""
    p0 = np.asarray(p0, dtype=float)
    v0 = np.asarray(v0, dtype=float)

    def ground(_t, s):
        return s[2]

    ground.terminal = True  # type: ignore[attr-defined]
    ground.direction = -1  # type: ignore[attr-defined]

    sol = solve_ivp(
        _rhs(k),
        (0.0, t_max),
        np.concatenate([p0, v0]),
        method="DOP853",
        events=ground,
        dense_output=True,
        rtol=rtol,
        atol=atol,
    )
    landed = len(sol.t_events[0]) > 0
    t_end = float(sol.t_events[0][0]) if landed else float(sol.t[-1])
    return Flight(p0=p0, v0=v0, k=k, t_end=t_end, landed=landed, _sol=sol.sol)
