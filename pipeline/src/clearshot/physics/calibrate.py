"""Camera calibration from clicked court points.

The court's lines are at known places, so how the clicked points appear in the picture says
where the camera is (3 numbers), which way it points (3) and how zoomed in it is (focal
length, 1). That is 7 unknowns. Each point gives 2 measurements (its x and y in the picture),
so 4 points give 8, and every extra point is a further check. The 4 outer corners are the
default; any 4+ named points from clearshot.court work (e.g. far corners plus near service
lines when the near corners are cut off). Assumptions, standard for phone video: the image
centre is the middle of the picture, pixels are square, and the lens is not distorted (phones
correct their main lens).

How:
  1. A homography H maps the court floor (metres) to the picture (pixels). 4 points fix it;
     with more it is the best fit through all of them.
  2. A real camera's H has to come from a rotation, which gives two equations for the focal
     length (the floor's x and y axes must stay at right angles and the same length once the
     zoom is taken out). That is the starting guess.
  3. For a focal length f, OpenCV's solvePnP gives the best position and direction. We then
     search f for the smallest reprojection error: how far the points, projected through
     the camera, land from the clicks.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from clearshot.court import CORNERS_M, CourtPlane
from clearshot.physics.camera import Camera

CORNERS_3D = np.c_[CORNERS_M, np.zeros(4)].astype(np.float64)


def focal_guess(
    points_px: np.ndarray, width: int, height: int, points_m: np.ndarray = CORNERS_M
) -> float | None:
    """Closed-form focal length from the floor homography (step 2), or None if degenerate."""
    H, _ = cv2.findHomography(np.asarray(points_m, float), np.asarray(points_px, float), 0)
    if H is None:
        return None
    T = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]], float)
    h1, h2 = (T @ H)[:, 0], (T @ H)[:, 1]
    guesses = []
    if abs(h1[2] * h2[2]) > 1e-12:  # columns at right angles
        guesses.append(-(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2]))
    if abs(h2[2] ** 2 - h1[2] ** 2) > 1e-12:  # columns the same length
        guesses.append(
            (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / (h2[2] ** 2 - h1[2] ** 2)
        )
    good = [np.sqrt(g) for g in guesses if g > 0]
    return float(np.mean(good)) if good else None


def pose_for_focal(
    points_px: np.ndarray, f: float, width: int, height: int, points_m: np.ndarray = CORNERS_M
) -> tuple[Camera, float]:
    """Best camera for a fixed focal length, and its reprojection error (RMS px)."""
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], float)
    pts3 = np.c_[points_m, np.zeros(len(points_m))].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        pts3, points_px.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE
    )
    if not ok:
        return None, np.inf
    if len(points_m) > 4:  # IPPE solves from the floor homography; polish on every point
        rvec, tvec = cv2.solvePnPRefineLM(pts3, points_px.astype(np.float64), K, None, rvec, tvec)
    cam = Camera(K=K, R=cv2.Rodrigues(rvec)[0], t=tvec.ravel(), width=width, height=height)
    err = float(np.sqrt(np.mean(np.sum((cam.project(pts3) - points_px) ** 2, axis=1))))
    return cam, err


def calibrate(
    points_px, width: int, height: int, points_m: np.ndarray = CORNERS_M
) -> tuple[Camera, float]:
    """Camera from clicked court points, plus the reprojection error in pixels. points_m are
    their court positions (metres on the floor); the default is the 4 corners (near-left,
    near-right, far-right, far-left). A large error means the clicks don't look like a court."""
    pts_m = np.asarray(points_m, float).reshape(-1, 2)
    pts = np.asarray(points_px, float).reshape(len(pts_m), 2)
    lo, hi = 0.3 * width, 6.0 * width  # very wide angle .. strong zoom
    guess = focal_guess(pts, width, height, pts_m)

    def cost(f: float) -> float:
        cam, err = pose_for_focal(pts, f, width, height, pts_m)
        if cam is None or cam.position[2] <= 0:  # camera must be above the floor
            return 1e9
        return err

    # search around the closed-form guess first; fall back to the whole range
    brackets = [(max(lo, 0.7 * guess), min(hi, 1.4 * guess))] if guess and lo < guess < hi else []
    best = None
    for a, b in [*brackets, (lo, hi)]:
        r = minimize_scalar(cost, bounds=(a, b), method="bounded", options={"xatol": 0.05})
        if best is None or r.fun < best.fun:
            best = r
    cam, err = pose_for_focal(pts, float(best.x), width, height, pts_m)
    return cam, err


def calibrate_court(court: CourtPlane, width: int, height: int) -> tuple[Camera, float]:
    """Camera from a CourtPlane's clicked points (whichever ones were clicked)."""
    return calibrate(court.points_px, width, height, court.points_m)
