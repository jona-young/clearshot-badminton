"""Fine-tune TrackNet (the shuttle finder) on hand-labelled stretches of our own matches.

Data: train/labels/shuttle_stretches.json lists ~2 s stretches per match; the labeller's
--stretches mode saves the clicks to train/labels/wip/shuttle/<match>.json (shuttle position in
full-res pixels, or None when it can't be seen, plus which frames were reviewed).

The model sees exactly what it sees at inference (phase0/shuttle.py): the match's median
background and 8 frames in a row, all at 288x512, concatenated into 27 channels. It outputs one
heatmap per frame. The target heatmap is upstream TrackNetV3's: 1 inside a circle of radius 2.5
model pixels around the shuttle, 0 elsewhere (all 0 when it can't be seen). The loss is
upstream's weighted binary cross-entropy. Frames nobody reviewed don't count in the loss.

Training starts from the stock TrackNetV3 weights. BatchNorm statistics stay frozen (the
batches are small and come from few matches).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from clearshot.phase0.shuttle import (
    HEIGHT,
    WIDTH,
    ShuttleTracker,
    heatmap_to_candidates,
    heatmap_to_point,
    median_frame,
    to_model_frame,
)

SEQ = 8
RADIUS = 2.5  # target circle, model pixels (upstream sigma)
MEDIAN_SAMPLES = 1800  # same as phase0/run.py


@dataclass
class Stretch:
    match: str
    start: int  # first labelled frame
    frames: np.ndarray  # (L + 2*(SEQ-1), H, W, 3) uint8 RGB at model size, from start-(SEQ-1)
    xy: np.ndarray  # (L, 2) model pixels, nan when hidden
    labelled: np.ndarray  # (L,) bool: reviewed in the labeller
    scale: tuple[float, float]  # full-res px per model px (x, y)


def _read(cap: cv2.VideoCapture, first: int, count: int) -> list[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, first))
    out = []
    for _ in range(count):
        ok, img = cap.read()
        if not ok:
            break
        out.append(to_model_frame(img))
    return out


def match_median(video: Path, cache: Path, device: str) -> np.ndarray:
    """The match's median background at model size, as phase0/run.py computes it (cached)."""
    if cache.exists():
        return np.load(cache)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, n // MEDIAN_SAMPLES)
    picks = []
    for f in range(n):
        if f % step:
            if not cap.grab():
                break
            continue
        ok, img = cap.read()
        if not ok:
            break
        picks.append(to_model_frame(img))
    med = median_frame(picks, device)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, med)
    return med


def load_match(train_root: Path, match: str, cache_dir: Path, device: str):
    """(median, [Stretch, ...]) for one match; decoded frames are cached in cache_dir."""
    video = train_root / "clips" / f"{match}.mp4"
    labels = json.loads((train_root / "labels" / "wip" / "shuttle" / f"{match}.json").read_text())
    rows = json.loads((train_root / "labels" / "shuttle_stretches.json").read_text())
    med = match_median(video, cache_dir / match / "median.npy", device)
    cap = cv2.VideoCapture(str(video))
    sx = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / WIDTH
    sy = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / HEIGHT
    out = []
    for r in sorted((r for r in rows if r["match"] == match), key=lambda r: r["start"]):
        a, b = r["start"], r["end"]
        L = b - a + 1
        path = cache_dir / match / f"{a}.npy"
        if path.exists():
            frames = np.load(path)
        else:
            frames = np.stack(_read(cap, a - (SEQ - 1), L + 2 * (SEQ - 1)))
            np.save(path, frames)
        xy = np.full((L, 2), np.nan)
        for k in range(L):
            p = labels["shuttle"][a + k]
            if p is not None:
                xy[k] = p[0] / sx, p[1] / sy
        lab = np.array([bool(labels["reviewed"][a + k]) for k in range(L)])
        out.append(Stretch(match, a, frames, xy, lab, (sx, sy)))
    return med, out


def target(xy: np.ndarray) -> np.ndarray:
    """(n, 2) model px (nan = hidden) -> (n, H, W) float32 circle heatmaps."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    out = np.zeros((len(xy), HEIGHT, WIDTH), np.float32)
    for i, (x, y) in enumerate(xy):
        if np.isfinite(x):
            out[i] = ((xx - x) ** 2 + (yy - y) ** 2) <= RADIUS**2
    return out


def windows(stretches: list[Stretch], meds: dict[str, np.ndarray]):
    """Every 8-frame window holding at least one labelled frame: (stretch index, window start
    in the stretch's frames array)."""
    out = []
    for si, s in enumerate(stretches):
        L = len(s.xy)
        for w in range(L + SEQ - 1):  # frames[w:w+8] covers labelled frames w-7 .. w
            ks = [w - (SEQ - 1) + j for j in range(SEQ)]
            if any(0 <= k < L and s.labelled[k] for k in ks):
                out.append((si, w))
    return out


def make_batch(items, stretches, meds, flip: np.ndarray, device):
    xs, ys, ms = [], [], []
    for (si, w), fl in zip(items, flip, strict=True):
        s = stretches[si]
        L = len(s.xy)
        fr = s.frames[w : w + SEQ]
        med = meds[s.match]
        ks = [w - (SEQ - 1) + j for j in range(SEQ)]
        xy = np.array([s.xy[k] if 0 <= k < L else (np.nan, np.nan) for k in ks])
        m = np.array([0 <= k < L and s.labelled[k] for k in ks], np.float32)
        if fl:
            fr, med = fr[:, :, ::-1], med[:, ::-1]
            xy = xy.copy()
            xy[:, 0] = WIDTH - 1 - xy[:, 0]
        x = np.concatenate([med[None], fr]).transpose(0, 3, 1, 2).reshape(-1, HEIGHT, WIDTH)
        xs.append(np.ascontiguousarray(x))
        ys.append(target(xy))
        ms.append(m)
    x = torch.from_numpy(np.stack(xs)).to(device).float() / 255.0
    return x, torch.from_numpy(np.stack(ys)).to(device), torch.from_numpy(np.stack(ms)).to(device)


def wbce(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Upstream TrackNetV3 loss, averaged over labelled frames only."""
    p = pred.clamp(1e-6, 1 - 1e-6)
    loss = -((1 - p) ** 2 * gt * torch.log(p) + p**2 * (1 - gt) * torch.log(1 - p))
    per_frame = loss.mean(dim=(2, 3))
    return (per_frame * mask).sum() / mask.sum().clamp_min(1)


def freeze_bn(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def train(
    model: torch.nn.Module,
    stretches: list[Stretch],
    meds: dict[str, np.ndarray],
    epochs: int,
    lr: float,
    batch: int,
    device: str,
    seed: int = 0,
    log=print,
) -> None:
    rng = np.random.default_rng(seed)
    items = windows(stretches, meds)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    for ep in range(epochs):
        model.train()
        freeze_bn(model)
        order = rng.permutation(len(items))
        tot = n = 0
        for i in range(0, len(order), batch):
            chunk = [items[j] for j in order[i : i + batch]]
            x, y, m = make_batch(chunk, stretches, meds, rng.random(len(chunk)) < 0.5, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                pred = model(x)
            loss = wbce(pred.float(), y, m)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(chunk)
            n += len(chunk)
        log(f"epoch {ep + 1}/{epochs}  loss {tot / n:.5f}  ({len(items)} windows)")


@torch.inference_mode()
def evaluate(tracker: ShuttleTracker, stretches, meds, tol_px: float) -> dict:
    """Run the real inference path (8-frame windows, weighted average, biggest blob) over each
    stretch and compare with the labels. tol_px is in full-res pixels."""
    tracker.tracknet.eval()
    c = dict(frames=0, seen=0, pick_right=0, in_cands=0, hidden=0, hidden_ok=0)
    for s in stretches:
        tracker.begin(meds[s.match])
        res = []
        for fr in s.frames:
            res += tracker.push(fr)
        res += tracker.finish()
        sx, sy = s.scale
        for i, pt, cands in res:
            k = i - (SEQ - 1)
            if not (0 <= k < len(s.xy)) or not s.labelled[k]:
                continue
            c["frames"] += 1
            x, y = s.xy[k]
            if np.isfinite(x):
                c["seen"] += 1
                d = lambda p: np.hypot((p[0] - x) * sx, (p[1] - y) * sy)  # noqa: E731, B023
                c["pick_right"] += pt is not None and d(pt) <= tol_px
                c["in_cands"] += any(d(q) <= tol_px for q in cands)
            else:
                c["hidden"] += 1
                c["hidden_ok"] += pt is None
    return c


__all__ = [
    "evaluate",
    "heatmap_to_candidates",
    "heatmap_to_point",
    "load_match",
    "train",
]
