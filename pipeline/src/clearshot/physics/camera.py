"""Pinhole camera in the court frame, OpenCV conventions (x right, y down, z forward).

Used to make synthetic data: a fake camera that projects simulated 3D flights to pixels,
the same way the real calibration (stage 1, solvePnP) will.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Outer doubles corners, order near-left, near-right, far-right, far-left (match schema).
# Same values as clearshot.court.CORNERS_M on the phase0 branch; use that once both are merged.
CORNERS_M = np.array([[-3.05, -6.7], [3.05, -6.7], [3.05, 6.7], [-3.05, 6.7]])


@dataclass
class Camera:
    """Default: tripod 3.5 m high, 4.3 m behind the near baseline, ~73 deg horizontal FOV
    (phone main lens at 1080p): all four court corners in frame, as the filming guide asks."""

    K: np.ndarray  # 3x3 intrinsics
    R: np.ndarray  # 3x3 rotation, court -> camera
    t: np.ndarray  # (3,) translation, court -> camera
    width: int
    height: int

    @classmethod
    def look_at(
        cls,
        position_m=(0.0, -11.0, 3.5),
        target_m=(0.0, 0.0, 0.0),
        focal_px: float = 1300.0,
        width: int = 1920,
        height: int = 1080,
    ) -> Camera:
        c = np.asarray(position_m, dtype=float)
        fwd = np.asarray(target_m, dtype=float) - c
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])
        K = np.array([[focal_px, 0, width / 2], [0, focal_px, height / 2], [0, 0, 1]], float)
        return cls(K=K, R=R, t=-R @ c, width=width, height=height)

    @property
    def position(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def rvec(self) -> np.ndarray:
        return cv2.Rodrigues(self.R)[0].ravel()

    def project(self, pts_m: np.ndarray) -> np.ndarray:
        """(N, 3) court-frame points -> (N, 2) pixels."""
        cam = np.asarray(pts_m, dtype=float).reshape(-1, 3) @ self.R.T + self.t
        uv = cam @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def calibration(self) -> dict:
        """Match-schema Calibration block (exact camera, so zero reprojection error)."""
        corners3 = np.c_[CORNERS_M, np.zeros(4)]
        return {
            "image_corners_px": self.project(corners3).round(2).tolist(),
            "camera_matrix": self.K.tolist(),
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "rvec": self.rvec.round(6).tolist(),
            "tvec": self.t.round(6).tolist(),
            "camera_position_m": self.position.round(4).tolist(),
            "reprojection_error_px": 0.0,
        }
