"""Pick our shuttle from TrackNet's candidate spots with a small learned model.

TrackNet's heatmap often has several shuttle-like spots in a frame: our shuttle, shuttles on
other courts, a white shoe. For every frame this model looks at the first 4 spots (strongest
first) and scores each one, plus the option "no shuttle"; the highest score wins.

What it sees about each spot (27 numbers):
  the spot     where it is in the picture, its heatmap score, its rank, how many spots
  the court    whether it is over our court (or straight above it)
  the players  how far it is from the nearest player's box, whether it is between the
               players, how far above them
  nearby time  for 3 frames before and after: how far the closest spot there is (per frame
               of time, in fast-shot steps) and that spot's heatmap score
  the bodies   whether players face it (nose vs ears or shoulders), how close it is to a
               wrist or to the racket's likely spot, whether a wrist is above its shoulder

It is trained on the hand-labelled shuttle stretches of the training matches (BR01-08) by
bench/shuttle_pick.py, which saves weights/shuttle_pick.pt (weights never go in git). Without
that file the pipeline falls back to the chain step (shuttle_chain.py).

Measured on the bench (run A, 2026-11-22): near the 99 missed hits, frames with a wrong dot
fell from 616 to 203; missed hits with dots mostly on our shuttle went from 46 to 71.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from clearshot.phase0.shuttle import ShuttleTrack
from clearshot.phase0.shuttle_chain import MAX_STEP_FRAC, court_test
from clearshot.weights import weights_dir

K = 4  # spots looked at per frame
OFFSETS = (-3, -2, -1, 1, 2, 3)  # nearby frames looked at
MIN_KPT = 0.3  # body points below this confidence are ignored
N_FEATURES = 9 + 2 * len(OFFSETS) + 6
MODEL_FILE = "shuttle_pick.pt"
MODEL_INFO = {"name": "Clearshot shuttle picker", "weights": MODEL_FILE, "license": "own"}


def model_path() -> Path:
    return weights_dir() / MODEL_FILE


class PickerNet(nn.Module):
    """Scores each spot (a small 2-layer network, same for every spot) and "no shuttle"
    (one learned number). Input features are scaled by the training set's mean and spread."""

    def __init__(self, n_features: int = N_FEATURES) -> None:
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        self.none = nn.Parameter(torch.zeros(1))
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: frames x K x features, mask: frames x K (spot exists) -> frames x (K + 1) scores;
        the last column is "no shuttle"."""
        z = self.f((x - self.mean) / self.std).squeeze(-1).masked_fill(~mask, -1e9)
        return torch.cat([z, self.none.expand(len(z), 1)], 1)

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: Path) -> PickerNet:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = cls()
        net.load_state_dict(ck["state"])
        return net.eval()


def train(x: np.ndarray, mask: np.ndarray, y: np.ndarray, iters: int = 1500, seed: int = 0):
    """x: frames x K x features, mask: frames x K, y: the right spot per frame (K = none)."""
    torch.manual_seed(seed)
    xt, mt, yt = torch.tensor(x), torch.tensor(mask), torch.tensor(y)
    flat = xt.reshape(-1, xt.shape[-1])
    net = PickerNet(xt.shape[-1])
    net.mean.copy_(flat.mean(0))
    net.std.copy_(flat.std(0) + 1e-6)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(iters):
        i = torch.randint(0, len(yt), (256,))
        loss = nn.functional.cross_entropy(net(xt[i], mt[i]), yt[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Scene:
    """What the features need about one video: size, court, players over time."""

    def __init__(self, width, height, fps, corners_px, poses: list[dict], start_frame: int):
        self.width, self.height = width, height
        self.on_court = court_test(corners_px, width)
        self.step = MAX_STEP_FRAC * width * 60.0 / fps  # a fast shot's step per frame, px
        self.poses = poses
        self.pose_frames = np.array([p["frame"] - start_frame for p in poses])

    @classmethod
    def from_doc(cls, doc: dict) -> Scene:
        v = doc["video"]
        corners = doc["court"]["corners_px"] if doc.get("court") else None
        return cls(
            v["width"], v["height"], v["fps"], corners, doc["poses"], v.get("start_frame", 0)
        )

    def people(self, f: int):
        """Boxes (n x 4) and body points (list of 17 x 3) of the on-court players nearest in
        time to frame f (frames counted from the start of the run)."""
        if not len(self.pose_frames):
            return np.zeros((0, 4)), []
        pose = self.poses[int(np.argmin(np.abs(self.pose_frames - f)))]
        on = [q for q in pose["people"] if q.get("on_court")]
        return np.array([q["box"] for q in on]).reshape(-1, 4), [np.array(q["kpts"]) for q in on]


def _body(x: float, y: float, kpts: list[np.ndarray], bh: float) -> list[float]:
    cos, reach, raised = [], [], 0.0
    for kp in kpts:
        nose, ears, shoulders = kp[0], kp[3:5], kp[5:7]
        back = [e[:2] for e in ears if e[2] >= MIN_KPT] or [
            s[:2] for s in shoulders if s[2] >= MIN_KPT
        ]
        if nose[2] >= MIN_KPT and back:
            facing = nose[:2] - np.mean(back, 0)
            to_spot = np.array([x, y]) - nose[:2]
            if np.linalg.norm(facing) > 1 and np.linalg.norm(to_spot) > 1:
                cos.append(facing @ to_spot / np.linalg.norm(facing) / np.linalg.norm(to_spot))
        for elbow, wrist, shoulder in ((kp[7], kp[9], kp[5]), (kp[8], kp[10], kp[6])):
            if wrist[2] < MIN_KPT:
                continue
            reach.append(np.hypot(x - wrist[0], y - wrist[1]) / bh)
            if elbow[2] >= MIN_KPT:
                v = wrist[:2] - elbow[:2]
                nv = np.linalg.norm(v)
                if nv > 1:  # past the wrist along the forearm: where the racket likely is
                    racket = wrist[:2] + v / nv * 0.35 * bh
                    reach.append(np.hypot(*(np.array([x, y]) - racket)) / bh)
            if shoulder[2] >= MIN_KPT and wrist[1] < shoulder[1]:
                raised = 1.0
    return [
        np.mean(cos) if cos else 0.0,
        max(cos) if cos else 0.0,
        len(cos) / 4,
        float(sum(c > 0.7 for c in cos)),
        min(min(reach), 5.0) if reach else 5.0,
        raised,
    ]


def features(cands: list[list[list[float]]], f: int, scene: Scene):
    """K x N_FEATURES numbers for frame f's spots, and which of the K rows hold a spot."""
    spots = cands[f][:K]
    boxes, kpts = scene.people(f)
    W, H = scene.width, scene.height
    bh = (boxes[:, 3] - boxes[:, 1]).mean() if len(boxes) else H / 6  # a player's height, px
    out = np.zeros((K, N_FEATURES), np.float32)
    mask = np.zeros(K, bool)
    for j, (x, y, peak) in enumerate(spots):
        mask[j] = True
        if len(boxes):
            zero = np.zeros(len(boxes))
            dx = np.maximum.reduce([boxes[:, 0] - x, zero, x - boxes[:, 2]])
            dy = np.maximum.reduce([boxes[:, 1] - y, zero, y - boxes[:, 3]])
            to_player = np.hypot(dx, dy).min() / bh
            between = boxes[:, 0].min() - bh <= x <= boxes[:, 2].max() + bh
            above = (boxes[:, 1].min() - y) / bh
        else:
            to_player, between, above = 3.0, 0.5, 0.0
        nearby = []
        for d in OFFSETS:
            other = cands[f + d][:K] if 0 <= f + d < len(cands) else []
            if other:
                dist = [np.hypot(x - a, y - b) / (scene.step * abs(d)) for a, b, _ in other]
                i = int(np.argmin(dist))
                nearby += [min(dist[i], 5.0), other[i][2]]
            else:
                nearby += [5.0, 0.0]
        out[j] = [
            x / W,
            y / H,
            peak,
            j,
            len(spots),
            float(scene.on_court(x, y)),
            min(to_player, 5.0),
            float(between),
            np.clip(above, -5, 5),
            *nearby,
            *_body(x, y, kpts, bh),
        ]
    return out, mask


@torch.no_grad()
def pick_track(cands: list[list[list[float]]], scene: Scene, net: PickerNet) -> ShuttleTrack:
    """One spot (or none) per frame, as a raw ShuttleTrack (source 1 = TrackNet)."""
    n = len(cands)
    x, y, conf = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    src = np.zeros(n, np.int64)
    for s0 in range(0, n, 500):
        frames = range(s0, min(n, s0 + 500))
        fs = [features(cands, f, scene) for f in frames]
        xt = torch.tensor(np.array([a for a, _ in fs]))
        mt = torch.tensor(np.array([b for _, b in fs]))
        best = net(xt, mt).argmax(1).numpy()
        for f, j in zip(frames, best, strict=True):
            if j < K and j < len(cands[f]):
                x[f], y[f], conf[f] = cands[f][j][:3]
                src[f] = 1
    return ShuttleTrack(x=x, y=y, conf=conf, source=src)


def load_picker(path: Path | None = None) -> PickerNet | None:
    path = path or model_path()
    if not path.exists():
        print(f"shuttle picker: {path} missing, using the chain step instead", file=sys.stderr)
        return None
    return PickerNet.load(path)
