import numpy as np
import torch

from clearshot.court import CORNER_NAMES, CORNERS_M
from clearshot.live_dead.features import NAMES, STEP_HZ, features, live_steps, step_frames
from clearshot.live_dead.model import LiveDeadNet
from clearshot.live_dead.run import live_per_frame


def _doc(fps: float, n: int, stride: int) -> dict:
    """A made-up phase0 output: a straight-down camera (1 m = 100 px), one near player walking."""
    corners = {
        k: [float(x * 100 + 1000), float(-y * 100 + 1000)]
        for k, (x, y) in zip(CORNER_NAMES, CORNERS_M, strict=True)
    }
    poses = []
    for f in range(0, n, stride):
        y = -6.0 + 0.5 * f / fps  # walks towards the net at 0.5 m/s
        kpts = [[0.0, 0.0, 0.0]] * 17
        poses.append(
            {
                "frame": f,
                "people": [
                    {
                        "id": 1,
                        "box": [0, 0, 10, 100],
                        "on_court": True,
                        "foot_m": [0.5, y],
                        "kpts": kpts,
                    }
                ],
            }
        )
    return {
        "video": {"fps": fps, "frame_count": n, "start_frame": 0, "end_frame": n},
        "court": {"points_px": corners},
        "shuttle": {
            "frame": list(range(n)),
            "x_px": [1000.0] * n,
            "y_px": [1000.0 - f for f in range(n)],
            "source": ["tracknet" if f % 2 else "none" for f in range(n)],
        },
        "poses": poses,
    }


def test_same_steps_at_30_and_60_fps():
    a, b = step_frames(600, 60.0), step_frames(300, 30.0)
    assert len(a) == len(b) == 300
    assert a[1] == 2 and b[1] == 1


def test_features_shape_and_walking_speed():
    doc = _doc(60.0, 600, 5)
    x, frames = features(doc)
    assert x.shape == (round(600 / 60 * STEP_HZ), len(NAMES))
    speed = x[:, NAMES.index("near0_foot_speed")] * 6.0
    assert np.allclose(speed[30:], 0.5, atol=0.03)  # 0.5 m/s once 0.5 s has passed
    assert x[:, NAMES.index("near0_present")].min() == 1.0
    assert x[:, NAMES.index("far0_present")].max() == 0.0


def test_live_steps():
    y = live_steps(np.array([0, 10, 20, 30, 40]), [(10, 30)])
    assert y.tolist() == [0, 1, 1, 1, 0]


def test_model_one_value_per_step(tmp_path):
    net = LiveDeadNet(len(NAMES))
    out = net(torch.zeros(2, 90, len(NAMES)))
    assert out.shape == (2, 90)
    net.save(tmp_path / "m.pt")
    p = LiveDeadNet.load(tmp_path / "m.pt").predict(np.zeros((90, len(NAMES)), np.float32))
    assert p.shape == (90,) and ((0 <= p) & (p <= 1)).all()


def test_live_per_frame_one_value_per_frame(tmp_path):
    doc = _doc(60.0, 600, 5)
    assert live_per_frame(doc, tmp_path / "missing.pt") is None  # no model: carry on without
    LiveDeadNet(len(NAMES)).save(tmp_path / "m.pt")
    p = live_per_frame(doc, tmp_path / "m.pt")
    assert p.shape == (600,) and ((0 <= p) & (p <= 1)).all()
