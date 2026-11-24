"""A small 1D convolutional network: per time step, how likely a hit is right there.

Same build as the live/dead detector: blocks that each look 3 steps wide, with the steps
spread further apart in each block (1, 2, 4, 8, 16), so the last block sees about 2 s either
side of a step (at 30 steps a second). It looks both ways in time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from clearshot.live_dead.model import _Block

DILATIONS = (1, 2, 4, 8, 16)


class HitNet(nn.Module):
    def __init__(self, n_features: int, ch: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.n_features = n_features
        self.ch = ch
        self.inp = nn.Conv1d(n_features, ch, 5, padding=2)
        self.blocks = nn.Sequential(*[_Block(ch, d, dropout) for d in DILATIONS])
        self.out = nn.Conv1d(ch, 1, 1)
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: batch x steps x features -> batch x steps (logits; sigmoid = chance of a hit)."""
        x = ((x - self.mean) / self.std).transpose(1, 2)
        return self.out(self.blocks(torch.relu(self.inp(x)))).squeeze(1)

    @torch.no_grad()
    def predict(self, feats: np.ndarray, device: str = "cpu") -> np.ndarray:
        self.eval()
        x = torch.from_numpy(feats).float().unsqueeze(0).to(device)
        return torch.sigmoid(self(x))[0].cpu().numpy()

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"n_features": self.n_features, "ch": self.ch, "state": self.state_dict(), **extra},
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> HitNet:
        ck = torch.load(path, map_location=device, weights_only=True)
        net = cls(ck["n_features"], ck["ch"])
        net.load_state_dict(ck["state"])
        return net.to(device)
