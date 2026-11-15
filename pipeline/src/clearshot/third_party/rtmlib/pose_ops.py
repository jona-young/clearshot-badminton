# Copyright Tau-J and rtmlib contributors. Licensed under the Apache License, Version 2.0
# (see LICENSE in this folder).
#
# Derived from rtmlib @ 5ea82df: rtmlib/tools/pose_estimation/pre_processings.py
# (bbox_xyxy2cs, _rotate_point, _get_3rd_point, get_warp_matrix, top_down_affine) and
# post_processings.py (get_simcc_maximum).
#
# Modifications by Clearshot:
#   - top_down_affine takes one bbox and returns the warp matrix too; rotation and shift removed.
#   - get_simcc_maximum handles only the batched (N, K, W) case.
#   - Type hints and docstrings shortened.

from __future__ import annotations

import cv2
import numpy as np


def bbox_xyxy2cs(bbox: np.ndarray, padding: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(x1, y1, x2, y2) -> center (x, y), scale (w, h) * padding."""
    x1, y1, x2, y2 = bbox
    center = np.array([x1 + x2, y1 + y2], dtype=np.float64) * 0.5
    scale = np.array([x2 - x1, y2 - y1], dtype=np.float64) * padding
    return center, scale


def _get_3rd_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = a - b
    return b + np.r_[-direction[1], direction[0]]


def get_warp_matrix(center: np.ndarray, scale: np.ndarray, output_size: tuple[int, int]):
    """Affine matrix mapping the bbox region onto an output of `output_size` (w, h)."""
    src_w = scale[0]
    dst_w, dst_h = output_size
    src_dir = np.array([0.0, src_w * -0.5])
    dst_dir = np.array([0.0, dst_w * -0.5])

    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + src_dir
    src[2] = _get_3rd_point(src[0], src[1])

    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = dst[0] + dst_dir
    dst[2] = _get_3rd_point(dst[0], dst[1])
    return cv2.getAffineTransform(src, dst)


def top_down_affine(
    input_size: tuple[int, int], scale: np.ndarray, center: np.ndarray, img: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Crop the bbox (aspect-fixed to `input_size` (w, h)) into a model-sized image."""
    w, h = input_size
    aspect = w / h
    b_w, b_h = scale
    scale = np.array([b_w, b_w / aspect] if b_w > b_h * aspect else [b_h * aspect, b_h])
    warp = get_warp_matrix(center, scale, (w, h))
    out = cv2.warpAffine(img, warp, (int(w), int(h)), flags=cv2.INTER_LINEAR)
    return out, scale


def get_simcc_maximum(simcc_x: np.ndarray, simcc_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SimCC (N, K, Wx), (N, K, Wy) -> locs (N, K, 2), scores (N, K) (mean of axis maxima)."""
    n, k, _ = simcc_x.shape
    sx = simcc_x.reshape(n * k, -1)
    sy = simcc_y.reshape(n * k, -1)
    locs = np.stack((np.argmax(sx, axis=1), np.argmax(sy, axis=1)), axis=-1).astype(np.float32)
    vals = 0.5 * (np.amax(sx, axis=1) + np.amax(sy, axis=1))
    locs[vals <= 0.0] = -1
    return locs.reshape(n, k, 2), vals.reshape(n, k)
