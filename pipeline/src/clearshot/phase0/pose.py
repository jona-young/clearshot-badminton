"""Person detection (YOLOX-m, HumanArt+COCO) + 17-keypoint pose (RTMPose-m, body7) via ONNX Runtime.

Preprocessing follows the pipeline.json shipped inside each OpenMMLab ONNX archive:
  - YOLOX: BGR, keep-ratio resize to 640, pad 114 to a square (top-left aligned), no normalise.
    The exported graph includes NMS: outputs dets (1, N, 5) = x1, y1, x2, y2, score.
  - RTMPose: bbox padded 1.25x, affine crop to 192x256, RGB (to_rgb: true; rtmlib feeds BGR),
    ImageNet mean/std. Outputs SimCC x (N, 17, 384) and y (N, 17, 512), split ratio 2.
Phase 0 uses a greedy IoU tracker for IDs; ByteTrack replaces it in phase 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from clearshot.third_party.rtmlib.pose_ops import bbox_xyxy2cs, get_simcc_maximum, top_down_affine
from clearshot.weights import weight_path

COCO17 = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip
SKELETON = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)  # fmt: skip
L_ANKLE, R_ANKLE = 15, 16


def _session(path, device: str):
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if device.startswith("cuda") and "CUDAExecutionProvider" in available:
        providers.insert(0, "CUDAExecutionProvider")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class PersonDetector:
    SIZE = 640

    def __init__(self, device: str = "cuda", score_thr: float = 0.3) -> None:
        self.session = _session(weight_path("yolox_m_humanart", "model.onnx"), device)
        self.score_thr = score_thr
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> boxes (n, 4) xyxy in image px, scores (n,)."""
        h, w = bgr.shape[:2]
        ratio = min(self.SIZE / h, self.SIZE / w)
        resized = cv2.resize(bgr, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.SIZE, self.SIZE, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        x = padded.transpose(2, 0, 1)[None].astype(np.float32)
        dets, labels = self.session.run(None, {self.input_name: x})
        dets, labels = dets[0], labels[0]
        keep = (dets[:, 4] > self.score_thr) & (labels == 0)
        boxes = dets[keep, :4] / ratio
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        return boxes.astype(np.float32), dets[keep, 4].astype(np.float32)


class PoseEstimator:
    INPUT_SIZE = (192, 256)  # w, h
    MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    SIMCC_SPLIT = 2.0

    def __init__(self, device: str = "cuda") -> None:
        self.session = _session(weight_path("rtmpose_m_body7", "model.onnx"), device)
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, bgr: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> keypoints (n, 17, 2) image px, scores (n, 17)."""
        if len(boxes) == 0:
            return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crops, centers, scales = [], [], []
        for box in boxes:
            center, scale = bbox_xyxy2cs(box, padding=1.25)
            crop, scale = top_down_affine(self.INPUT_SIZE, scale, center, rgb)
            crops.append((crop.astype(np.float32) - self.MEAN) / self.STD)
            centers.append(center)
            scales.append(scale)
        x = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32)
        simcc_x, simcc_y = self.session.run(None, {self.input_name: x})
        locs, scores = get_simcc_maximum(simcc_x, simcc_y)
        centers_a, scales_a = np.array(centers)[:, None], np.array(scales)[:, None]
        kpts = locs / self.SIMCC_SPLIT / np.array(self.INPUT_SIZE) * scales_a
        kpts = kpts + centers_a - scales_a / 2
        return kpts.astype(np.float32), scores.astype(np.float32)


def foot_point(box: np.ndarray, kpts: np.ndarray | None, scores: np.ndarray | None) -> np.ndarray:
    """Floor contact point in px: mean of confident ankles, else bbox bottom centre."""
    if kpts is not None and scores is not None:
        ok = [k for k in (L_ANKLE, R_ANKLE) if scores[k] > 0.3]
        if ok:
            return kpts[ok].mean(axis=0)
    return np.array([(box[0] + box[2]) / 2, box[3]], dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


@dataclass
class IouTracker:
    """Greedy IoU matching against each track's last box. Unmatched boxes start new IDs."""

    iou_thr: float = 0.3
    max_age: int = 15  # in update() calls
    _boxes: dict[int, np.ndarray] = field(default_factory=dict)
    _age: dict[int, int] = field(default_factory=dict)
    _next_id: int = 1

    def update(self, boxes: np.ndarray) -> list[int]:
        ids = list(self._boxes)
        prev = np.array([self._boxes[i] for i in ids]).reshape(-1, 4)
        iou = iou_matrix(boxes.reshape(-1, 4), prev)
        assigned: list[int | None] = [None] * len(boxes)
        used: set[int] = set()
        for flat in np.argsort(-iou, axis=None):
            r, c = divmod(int(flat), max(len(ids), 1))
            if iou[r, c] < self.iou_thr:
                break
            if assigned[r] is None and c not in used:
                assigned[r] = ids[c]
                used.add(c)
        for r, tid in enumerate(assigned):
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                assigned[r] = tid
            self._boxes[tid] = boxes[r]
            self._age[tid] = 0
        for tid in ids:
            if tid not in assigned:
                self._age[tid] += 1
                if self._age[tid] > self.max_age:
                    del self._boxes[tid], self._age[tid]
        return [int(t) for t in assigned]  # type: ignore[arg-type]

    @property
    def ids_created(self) -> int:
        return self._next_id - 1
