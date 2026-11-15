"""Overlay drawing and the annotated-video writer."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from clearshot.phase0.pose import SKELETON

SHUTTLE_TRACKNET = (0, 255, 255)  # BGR yellow
SHUTTLE_INPAINT = (0, 140, 255)  # orange
COURT = (255, 255, 255)
OFF_COURT = (150, 150, 150)
TRAIL = 8
KPT_THR = 0.3


def id_color(tid: int) -> tuple[int, int, int]:
    hue = (tid * 47) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_court(img: np.ndarray, corners_px: np.ndarray) -> None:
    cv2.polylines(img, [corners_px.astype(np.int32).reshape(-1, 1, 2)], True, COURT, 2, cv2.LINE_AA)


def draw_shuttle(img: np.ndarray, xs, ys, sources, i: int) -> None:
    lo = max(0, i - TRAIL + 1)
    pts = [(xs[j], ys[j], sources[j]) for j in range(lo, i + 1) if sources[j] > 0]
    for k, (x, y, src) in enumerate(pts):
        color = SHUTTLE_TRACKNET if src == 1 else SHUTTLE_INPAINT
        r = 3 + int(4 * (k + 1) / len(pts))
        cv2.circle(img, (int(x), int(y)), r, color, -1 if k == len(pts) - 1 else 1, cv2.LINE_AA)


def draw_person(img: np.ndarray, p: dict) -> None:
    box = p["box"]
    x1, y1, x2, y2 = (int(v) for v in box)
    if not p.get("on_court", True):
        cv2.rectangle(img, (x1, y1), (x2, y2), OFF_COURT, 1)
        return
    color = id_color(p["id"]) if p.get("id") is not None else (255, 255, 255)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if p.get("id") is not None:
        cv2.putText(img, f"#{p['id']}", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color, 2, cv2.LINE_AA)  # fmt: skip
    kpts = p.get("kpts")
    if kpts is None:
        return
    for a, b in SKELETON:
        if kpts[a][2] > KPT_THR and kpts[b][2] > KPT_THR:
            pa = (int(kpts[a][0]), int(kpts[a][1]))
            pb = (int(kpts[b][0]), int(kpts[b][1]))
            cv2.line(img, pa, pb, color, 2, cv2.LINE_AA)
    for x, y, s in kpts:
        if s > KPT_THR:
            cv2.circle(img, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)


def draw_hud(img: np.ndarray, frame: int, fps: float) -> None:
    text = f"frame {frame}   t = {frame / fps:.2f} s"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(img, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                cv2.LINE_AA)  # fmt: skip


class VideoWriter:
    """H.264 via the ffmpeg CLI when available (plays everywhere), else OpenCV mp4v."""

    def __init__(self, path: Path, fps: float, width: int, height: int) -> None:
        self.path = path
        self._proc = None
        self._cv = None
        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}",
                "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ]  # fmt: skip
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv = cv2.VideoWriter(str(path), fourcc, fps, (width, height))

    def write(self, frame: np.ndarray) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(frame.tobytes())
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.close()
            if self._proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")
        else:
            self._cv.release()
