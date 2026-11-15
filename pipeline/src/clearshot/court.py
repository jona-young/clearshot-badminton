"""Badminton court geometry and the image <-> court-floor homography.

Court frame (shared/README.md): origin at the net centre on the floor, metres, x across the
court (+x = right as seen from the camera), y along it (+y = far side from the camera).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

COURT_LENGTH_M = 13.4
COURT_WIDTH_M = 6.1  # doubles sidelines

_HL, _HW = COURT_LENGTH_M / 2, COURT_WIDTH_M / 2

# Order the user clicks the outer (doubles) corners in, as seen from the camera.
CORNER_NAMES = ("near-left", "near-right", "far-right", "far-left")
CORNERS_M = np.array([[-_HW, -_HL], [_HW, -_HL], [_HW, _HL], [-_HW, _HL]], dtype=np.float64)


class CourtPlane:
    """Homography between image pixels and the court floor (z = 0)."""

    def __init__(self, corners_px: np.ndarray | list) -> None:
        self.corners_px = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
        self.img_to_court = cv2.getPerspectiveTransform(
            self.corners_px.astype(np.float32), CORNERS_M.astype(np.float32)
        )
        self.court_to_img = np.linalg.inv(self.img_to_court)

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

    def save(self, path: Path) -> None:
        data = {
            "corner_order": list(CORNER_NAMES),
            "corners_px": self.corners_px.round(1).tolist(),
        }
        path.write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> CourtPlane:
        return cls(json.loads(path.read_text())["corners_px"])
