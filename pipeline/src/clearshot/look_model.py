"""The look model: turns a picture of a player into a fingerprint (FP_DIM numbers).

Pictures of the same person give fingerprints that point the same way; different people's
point apart. Trained on our own videos without labels (bench/look_model.py): inside a rally
the players are followed by position, so two pictures of one number in one rally are the same
person, and pictures of two numbers in one rally are different people.

A small network built from scratch (no outside weights): 4 blocks of convolutions, each
halving the picture, then an average over the picture.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

FP_DIM = 64


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class LookNet(nn.Module):
    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.width = width
        self.body = nn.Sequential(
            _block(3, width), _block(width, 2 * width), _block(2 * width, 4 * width),
            _block(4 * width, 4 * width),
        )  # fmt: skip
        self.head = nn.Linear(4 * width, FP_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: batch x 3 x H x W, values 0..1 -> batch x FP_DIM, length 1."""
        f = self.body(x).mean(dim=(2, 3))
        return nn.functional.normalize(self.head(f), dim=1)

    @torch.no_grad()
    def fingerprints(self, crops_bgr: np.ndarray, device: str = "cpu", batch: int = 512):
        """N x H x W x 3 uint8 (BGR) -> N x FP_DIM."""
        self.eval()
        out = []
        for s in range(0, len(crops_bgr), batch):
            x = to_tensor(crops_bgr[s : s + batch], device)
            out.append(self(x).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, FP_DIM), np.float32)

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"width": self.width, "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> LookNet:
        ck = torch.load(path, map_location=device, weights_only=True)
        net = cls(ck["width"])
        net.load_state_dict(ck["state"])
        return net.to(device)


def to_tensor(crops_bgr: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(crops_bgr[..., ::-1])).to(device)
    return x.permute(0, 3, 1, 2).float() / 255.0
