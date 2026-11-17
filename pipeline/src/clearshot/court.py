"""Badminton court geometry and the image <-> court-floor homography.

Court frame (shared/README.md): origin at the net centre on the floor, metres, x across the
court (+x = right as seen from the camera), y along it (+y = far side from the camera).

Calibration uses named court points: places where two painted lines cross, at known spots on
the court. Any 4 or more of them work, so a video with the near corners cut off can use the
service lines instead. Positions are to the outer edge of the lines, like the corners; the
4 cm line width is ignored.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import cv2
import numpy as np

COURT_LENGTH_M = 13.4
COURT_WIDTH_M = 6.1  # doubles sidelines

_HL, _HW = COURT_LENGTH_M / 2, COURT_WIDTH_M / 2

SINGLES_HALF_WIDTH_M = 2.59  # singles court is 5.18 m wide
LONG_SERVICE_M = _HL - 0.76  # doubles long service line: 0.76 m inside the back line
SHORT_SERVICE_M = 1.98  # short service line: 1.98 m from the net

# Order the user clicks the outer (doubles) corners in, as seen from the camera.
CORNER_NAMES = ("near-left", "near-right", "far-right", "far-left")
CORNERS_M = np.array([[-_HW, -_HL], [_HW, -_HL], [_HW, _HL], [-_HW, _HL]], dtype=np.float64)

# Lines across the court (y) and along it (x), for naming the points where they cross.
_ACROSS = {"back": _HL, "long-service": LONG_SERVICE_M, "short-service": SHORT_SERVICE_M}
_ALONG = {
    "left": -_HW,
    "singles-left": -SINGLES_HALF_WIDTH_M,
    "centre": 0.0,
    "singles-right": SINGLES_HALF_WIDTH_M,
    "right": _HW,
}


def _court_points() -> dict[str, tuple[float, float]]:
    """Every crossing of painted lines, named '<side>-<line across>-<line along>', e.g.
    'near-short-service-centre'. The 4 outer corners keep their short names ('near-left')."""
    pts = dict(zip(CORNER_NAMES, map(tuple, CORNERS_M.tolist()), strict=True))
    for side, sign in (("near", -1.0), ("far", 1.0)):
        for across, y in _ACROSS.items():
            for along, x in _ALONG.items():
                if across == "back" and along in ("left", "right"):
                    continue  # the corners, named above
                pts[f"{side}-{across}-{along}"] = (x, sign * y)
    return pts


COURT_POINTS_M: dict[str, tuple[float, float]] = _court_points()

# Painted lines as floor segments (m), for drawing the court over a picture.
COURT_LINES_M: list[tuple[tuple[float, float], tuple[float, float]]] = [
    *(((x, -_HL), (x, _HL)) for x in (-_HW, -SINGLES_HALF_WIDTH_M, SINGLES_HALF_WIDTH_M, _HW)),
    *(((-_HW, s * y), (_HW, s * y)) for s in (-1, 1) for y in _ACROSS.values()),
    *(((0.0, s * SHORT_SERVICE_M), (0.0, s * _HL)) for s in (-1, 1)),  # centre lines
]


def has_four_spread_points(pts_m: np.ndarray) -> bool:
    """True if some 4 of the points have no 3 on one line: the least a homography needs."""
    pts = np.asarray(pts_m, float)

    def area2(a, b, c) -> float:
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    for quad in itertools.combinations(range(len(pts)), 4):
        if all(area2(*pts[list(tri)]) > 1e-6 for tri in itertools.combinations(quad, 3)):
            return True
    return False


class CourtPlane:
    """Homography between image pixels and the court floor (z = 0).

    Built from named court points: {name: (x_px, y_px)} with names from COURT_POINTS_M, or a
    plain list of the 4 corners in CORNER_NAMES order (the older format)."""

    def __init__(self, points_px: dict[str, list[float]] | np.ndarray | list) -> None:
        if not isinstance(points_px, dict):
            points_px = dict(
                zip(CORNER_NAMES, np.asarray(points_px, float).reshape(4, 2), strict=True)
            )
        unknown = sorted(set(points_px) - set(COURT_POINTS_M))
        if unknown:
            raise ValueError(f"unknown court points: {unknown}")
        self.names = list(points_px)
        self.points_px = np.array([points_px[k] for k in self.names], dtype=np.float64)
        self.points_m = np.array([COURT_POINTS_M[k] for k in self.names], dtype=np.float64)
        if len(self.names) < 4 or not has_four_spread_points(self.points_m):
            raise ValueError(
                "need at least 4 court points, and not all on one line (got "
                f"{', '.join(self.names) or 'none'})"
            )
        # least squares through every point (method 0): with exactly 4 it fits them exactly
        H, _ = cv2.findHomography(self.points_px, self.points_m, 0)
        if H is None:
            raise ValueError("these clicks don't fit a court")
        self.img_to_court = H
        self.court_to_img = np.linalg.inv(H)

    @property
    def corners_px(self) -> np.ndarray:
        """The 4 outer corners in the picture, in CORNER_NAMES order. When a corner wasn't
        clicked (cut off by the frame) this is where it would be, possibly outside the image."""
        return self.to_image(CORNERS_M)

    def residuals_px(self) -> np.ndarray:
        """How far each clicked point is from where the fitted court puts it (px). All ~0 with
        exactly 4 points; with more, a large value means some click is off (the fit spreads
        one bad click over its neighbours, so not always the largest one)."""
        return np.linalg.norm(self.to_image(self.points_m) - self.points_px, axis=1)

    def to_court(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.img_to_court).reshape(-1, 2)

    def to_image(self, pts_m: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_m, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.court_to_img).reshape(-1, 2)

    def on_court(self, pts_px: np.ndarray, margin_m: float = 1.5) -> np.ndarray:
        """True for floor points inside the court grown by `margin_m` on every side."""
        xy = self.to_court(pts_px)
        return (np.abs(xy[:, 0]) <= _HW + margin_m) & (np.abs(xy[:, 1]) <= _HL + margin_m)

    def to_dict(self) -> dict:
        """The clicked points, plus the 4 corners for readers that only know corners."""
        return {
            "points_px": {
                k: p.round(1).tolist() for k, p in zip(self.names, self.points_px, strict=True)
            },
            "corner_order": list(CORNER_NAMES),
            "corners_px": self.corners_px.round(1).tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CourtPlane:
        """Reads to_dict() output, or the older {"corners_px": [...]} format."""
        return cls(data["points_px"] if "points_px" in data else data["corners_px"])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> CourtPlane:
        return cls.from_dict(json.loads(path.read_text()))
