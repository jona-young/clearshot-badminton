"""Run the trained live/dead detector on a phase0 output: the chance play is live, per frame.

The model file is weights/live_dead.pt (trained by bench/live_dead.py; not in git). When it
is missing the pipeline carries on without it and says so.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from clearshot.weights import weights_dir

MODEL_FILE = "live_dead.pt"
MODEL_INFO = {"name": "Clearshot live/dead detector", "weights": MODEL_FILE, "license": "own"}


def model_path() -> Path:
    return weights_dir() / MODEL_FILE


def live_per_frame(doc: dict, path: Path | None = None) -> np.ndarray | None:
    """One chance of live play per entry of doc["shuttle"]["frame"], or None without a model."""
    path = path or model_path()
    if not path.exists():
        print(f"live/dead detector: {path} missing, hits in dead time are not dropped",
              file=sys.stderr)  # fmt: skip
        return None
    import torch

    from clearshot.live_dead.features import features
    from clearshot.live_dead.model import LiveDeadNet

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, steps = features(doc)
    p = LiveDeadNet.load(path, device).predict(x, device)
    frames = np.asarray(doc["shuttle"]["frame"])
    return np.interp(frames, steps, p)
