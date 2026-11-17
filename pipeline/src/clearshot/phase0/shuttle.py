"""Stock TrackNetV3 shuttle tracking, streamed over a video.

Reimplements the inference path of TrackNetV3's predict.py (eval_mode='weight') without holding
the whole video in memory:
  - TrackNet: 8-frame sliding windows (step 1) with the median background frame concatenated
    first, 288x512 RGB in [0, 1]. Each frame's heatmap is the position-weighted average over the
    8 windows that contain it; threshold 0.5; the largest blob's bbox centre is the shuttle.
  - InpaintNet: fills gaps where the shuttle vanishes mid-flight (16-frame windows over the
    normalised coordinate track, same weighted ensemble).
Deliberate differences from upstream: frames are resized with cv2 INTER_AREA instead of PIL
bicubic, the median is taken over downscaled frames, edge frames use the weight-normalised
average, coordinates are kept as floats, and each detection gets a confidence (peak heatmap
value inside the chosen blob).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from clearshot.third_party.tracknetv3.model import InpaintNet, TrackNet
from clearshot.weights import weight_path

HEIGHT, WIDTH = 288, 512
HEATMAP_THRESHOLD = 0.5
COOR_TH = 50 / math.sqrt(HEIGHT**2 + WIDTH**2)  # upstream: normalised coords below this = no ball


def ensemble_weight(seq_len: int) -> np.ndarray:
    """Upstream 'weight' mode: 1, 2, ..., peak, ..., 2, 1, normalised to sum 1."""
    w = np.ones(seq_len, dtype=np.float32)
    for i in range(math.ceil(seq_len / 2)):
        w[i] = i + 1
        w[seq_len - i - 1] = i + 1
    return w / w.sum()


CANDIDATE_THRESHOLD = 0.3  # weaker spots are kept as candidates, not as the shuttle
MAX_CANDIDATES = 4


def heatmap_to_candidates(heat: np.ndarray) -> list[tuple[float, float, float]]:
    """Every shuttle-like spot in the heatmap, not just the one heatmap_to_point picks:
    blobs above CANDIDATE_THRESHOLD, strongest MAX_CANDIDATES by peak value, as
    (cx, cy, peak) in heatmap pixels. shuttle_chain.py chooses between them later."""
    mask = (heat > CANDIDATE_THRESHOLD).astype(np.uint8)
    if not mask.any():
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        out.append((x + w / 2, y + h / 2, float(heat[y : y + h, x : x + w].max())))
    return sorted(out, key=lambda p: -p[2])[:MAX_CANDIDATES]


def heatmap_to_point(heat: np.ndarray) -> tuple[float, float, float] | None:
    """Largest-area blob above threshold -> (cx, cy, peak) in heatmap pixels, or None."""
    mask = (heat > HEATMAP_THRESHOLD).astype(np.uint8)
    if not mask.any():
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(c) for c in contours]
    x, y, w, h = max(rects, key=lambda r: r[2] * r[3])  # first max wins, as upstream
    peak = float(heat[y : y + h, x : x + w].max())
    return x + w / 2, y + h / 2, peak


def to_model_frame(bgr: np.ndarray) -> np.ndarray:
    """Full-res BGR frame -> 288x512 RGB uint8."""
    small = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def median_frame(frames: list[np.ndarray], device: str = "cpu") -> np.ndarray:
    """Per-pixel median (lower median for even counts). On GPU: ~1 s for 1800 frames vs ~1 min
    with np.median."""
    stack = torch.from_numpy(np.stack(frames)).to(device)
    return stack.median(dim=0).values.cpu().numpy()


def inpaint_mask(y: np.ndarray, vis: np.ndarray, th_h: float) -> np.ndarray:
    """Port of upstream generate_inpaint_mask: mark gaps the ball should be inpainted over.

    A gap is inpainted when the ball is visible and below `th_h` (pixels from the top) on both
    sides of it; gaps at the top of the frame are treated as the ball leaving the view.
    """
    n = len(vis)
    mask = np.zeros(n, dtype=np.float32)
    i = j = 0
    while j < n:
        while i < n - 1 and vis[i] == 1:
            i += 1
        j = i
        while j < n - 1 and vis[j] == 0:
            j += 1
        if j == i:
            break
        elif i == 0 and y[j] > th_h:
            mask[:j] = 1
        elif (i > 1 and y[i - 1] > th_h) and (j < n and y[j] > th_h):
            mask[i:j] = 1
        i = j
    return mask


@dataclass
class ShuttleTrack:
    """Per-frame track in original-video pixels. Invisible frames have x = y = nan."""

    x: np.ndarray
    y: np.ndarray
    conf: np.ndarray  # TrackNet peak heatmap value; nan where invisible or inpainted
    source: np.ndarray  # 0 = none, 1 = tracknet, 2 = inpaint

    @property
    def visible(self) -> np.ndarray:
        return self.source > 0


class ShuttleTracker:
    def __init__(self, device: str = "cuda", batch_size: int = 16, amp: bool = True) -> None:
        self.device = torch.device(device)
        self.batch = batch_size
        self.amp = amp and self.device.type == "cuda"

        ckpt = torch.load(
            weight_path("tracknetv3", "TrackNet_best.pt"), map_location="cpu", weights_only=True
        )
        p = ckpt["param_dict"]
        if p["bg_mode"] != "concat":
            raise ValueError(f"unsupported TrackNet bg_mode {p['bg_mode']!r}")
        self.seq_len = int(p["seq_len"])
        self.tracknet = TrackNet(in_dim=(self.seq_len + 1) * 3, out_dim=self.seq_len)
        self.tracknet.load_state_dict(ckpt["model"])
        self.tracknet.to(self.device).eval()

        ickpt = torch.load(
            weight_path("tracknetv3", "InpaintNet_best.pt"), map_location="cpu", weights_only=True
        )
        self.inpaint_seq_len = int(ickpt["param_dict"]["seq_len"])
        self.inpaintnet = InpaintNet()
        self.inpaintnet.load_state_dict(ickpt["model"])
        self.inpaintnet.to(self.device).eval()

        self.weight = torch.from_numpy(ensemble_weight(self.seq_len)).to(self.device)

    # ---- streaming TrackNet -------------------------------------------------------------

    def begin(self, median_rgb: np.ndarray) -> None:
        self._median = torch.from_numpy(median_rgb).to(self.device).permute(2, 0, 1).float() / 255.0
        cap = self.batch + self.seq_len - 1
        self._pending: list[np.ndarray] = []  # model frames not yet finalised
        self._acc = torch.zeros((cap, HEIGHT, WIDTH), device=self.device)
        self._wsum = torch.zeros(cap, device=self.device)
        self._seen = 0
        self._emitted = 0

    def push(self, rgb_small: np.ndarray) -> list[tuple]:
        """Add the next frame; returns (local index, point, candidates) for finalised frames,
        all in heatmap pixels: point is upstream's pick (or None), candidates every spot."""
        self._pending.append(rgb_small)
        self._seen += 1
        if len(self._pending) < self.batch + self.seq_len - 1:
            return []
        self._run(self.batch)
        return self._emit(self.batch)

    def finish(self) -> list[tuple]:
        n_real = len(self._pending)
        if n_real == 0:
            return []
        if self._seen < self.seq_len:  # clip shorter than one window: repeat the last frame
            self._pending += [self._pending[-1]] * (self.seq_len - n_real)
        # Windows starting at pending[0] onward have not run yet (earlier ones have).
        if len(self._pending) >= self.seq_len:
            self._run(len(self._pending) - self.seq_len + 1)
        return self._emit(n_real)

    @torch.inference_mode()
    def _run(self, n_windows: int) -> None:
        n_frames = n_windows + self.seq_len - 1
        frames = torch.from_numpy(np.stack(self._pending[:n_frames])).to(self.device)
        frames = frames.permute(0, 3, 1, 2).float() / 255.0  # (n, 3, H, W)
        wins = torch.stack(
            [
                torch.cat([self._median, frames[s : s + self.seq_len].reshape(-1, HEIGHT, WIDTH)])
                for s in range(n_windows)
            ]
        )
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            y = self.tracknet(wins).float()  # (n_windows, seq_len, H, W)
        for s in range(n_windows):
            self._acc[s : s + self.seq_len] += y[s] * self.weight[:, None, None]
            self._wsum[s : s + self.seq_len] += self.weight

    @torch.inference_mode()
    def _emit(self, k: int) -> list[tuple]:
        heat = (self._acc[:k] / self._wsum[:k, None, None].clamp_min(1e-6)).cpu().numpy()
        out = [
            (self._emitted + i, heatmap_to_point(heat[i]), heatmap_to_candidates(heat[i]))
            for i in range(k)
        ]
        self._emitted += k
        # shift the still-open frames to the front
        rest = self._acc.shape[0] - k
        self._acc[:rest] = self._acc[k:].clone()
        self._acc[rest:] = 0
        self._wsum[:rest] = self._wsum[k:].clone()
        self._wsum[rest:] = 0
        self._pending = self._pending[k:]
        return out

    # ---- InpaintNet ---------------------------------------------------------------------

    @torch.inference_mode()
    def inpaint(self, track: ShuttleTrack, width: int, height: int) -> ShuttleTrack:
        """Fill mid-flight gaps. Returns a new track; TrackNet detections are kept as-is."""
        vis = track.visible.astype(np.int32)
        n = len(vis)
        if n == 0 or vis.sum() == 0:
            return track
        xs = np.where(vis == 1, track.x, 0.0)
        ys = np.where(vis == 1, track.y, 0.0)
        mask = inpaint_mask(ys, vis, th_h=height * 0.05)
        if not mask.any():
            return track

        L = self.inpaint_seq_len
        coor = np.stack([xs / width, ys / height], axis=1).astype(np.float32)
        m = mask[:, None].astype(np.float32)
        if n < L:
            coor = np.concatenate([coor, np.repeat(coor[-1:], L - n, 0)])
            m = np.concatenate([m, np.repeat(m[-1:], L - n, 0)])
        c = torch.from_numpy(coor).to(self.device)
        mm = torch.from_numpy(m).to(self.device)
        win_c = c.unfold(0, L, 1).permute(0, 2, 1)  # (n_win, L, 2)
        win_m = mm.unfold(0, L, 1).permute(0, 2, 1)
        outs = []
        for b in range(0, len(win_c), 1024):
            pc, pm = win_c[b : b + 1024], win_m[b : b + 1024]
            out = self.inpaintnet(pc, pm)
            out = out * pm + pc * (1 - pm)
            out[(out[..., 0] < COOR_TH) & (out[..., 1] < COOR_TH)] = 0.0
            outs.append(out)
        out = torch.cat(outs)  # (n_win, L, 2); window s covers frames s .. s+L-1
        n_win = len(out)
        w = ensemble_weight(L)
        acc = torch.zeros_like(c)
        wsum = torch.zeros(len(c), device=self.device)
        for p in range(L):
            acc[p : p + n_win] += out[:, p] * float(w[p])
            wsum[p : p + n_win] += float(w[p])
        res = (acc / wsum[:, None].clamp_min(1e-6)).cpu().numpy()[:n]
        res[(res[:, 0] < COOR_TH) & (res[:, 1] < COOR_TH)] = 0.0

        x, y = track.x.copy(), track.y.copy()
        conf, source = track.conf.copy(), track.source.copy()
        fill = (mask == 1) & (vis == 0) & (res[:, 0] > 0) & (res[:, 1] > 0)
        x[fill] = res[fill, 0] * width
        y[fill] = res[fill, 1] * height
        source[fill] = 2
        return ShuttleTrack(x=x, y=y, conf=conf, source=source)
