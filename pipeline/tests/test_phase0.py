import numpy as np
import pytest

from clearshot.court import CORNERS_M, CourtPlane
from clearshot.phase0.pose import IouTracker, foot_point, iou_matrix
from clearshot.third_party.rtmlib.pose_ops import (
    bbox_xyxy2cs,
    get_simcc_maximum,
    get_warp_matrix,
)

torch = pytest.importorskip("torch")
from clearshot.phase0 import shuttle as sh  # noqa: E402  (needs torch)

# ---- court ----------------------------------------------------------------------------

CORNERS_PX = [[100, 700], [1180, 700], [900, 300], [380, 300]]


def test_court_corners_map_to_metres():
    court = CourtPlane(CORNERS_PX)
    np.testing.assert_allclose(court.to_court(CORNERS_PX), CORNERS_M, atol=1e-6)
    np.testing.assert_allclose(court.to_image(CORNERS_M), CORNERS_PX, atol=1e-3)


def test_on_court_margin():
    court = CourtPlane(CORNERS_PX)
    inside = court.to_image([[0, 0]])
    just_out = court.to_image([[3.05 + 1.0, 0]])  # 1 m past the sideline
    far_out = court.to_image([[3.05 + 3.0, 0]])
    pts = np.vstack([inside, just_out, far_out])
    assert court.on_court(pts, margin_m=1.5).tolist() == [True, True, False]
    assert court.on_court(pts, margin_m=0.5).tolist() == [True, False, False]


def test_court_save_load(tmp_path):
    court = CourtPlane(CORNERS_PX)
    court.save(tmp_path / "c.json")
    np.testing.assert_allclose(
        CourtPlane.load(tmp_path / "c.json").corners_px, CORNERS_PX, atol=1e-3
    )


# ---- pose helpers ---------------------------------------------------------------------


def test_iou_tracker_keeps_ids_and_ages_out():
    t = IouTracker(iou_thr=0.3, max_age=1)
    a = np.array([[0, 0, 10, 10], [100, 100, 120, 130]], dtype=float)
    assert t.update(a) == [1, 2]
    assert t.update(a[::-1] + 1) == [2, 1]  # order swapped, small move: same IDs
    assert t.update(np.zeros((0, 4))) == []
    assert t.update(np.zeros((0, 4))) == []  # age 2 > max_age: tracks dropped
    assert t.update(a) == [3, 4]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]], atol=1e-6)


def test_foot_point_prefers_confident_ankles():
    box = np.array([0, 0, 10, 100], dtype=float)
    kpts = np.zeros((17, 2))
    kpts[15], kpts[16] = [2, 90], [6, 94]
    scores = np.zeros(17)
    np.testing.assert_allclose(foot_point(box, kpts, scores), [5, 100])  # no confident ankle
    scores[15] = scores[16] = 0.9
    np.testing.assert_allclose(foot_point(box, kpts, scores), [4, 92])


def test_pose_affine_maps_bbox_centre_to_crop_centre():
    center, scale = bbox_xyxy2cs(np.array([100.0, 50.0, 200.0, 250.0]), padding=1.25)
    warp = get_warp_matrix(center, np.array([scale[1] * 0.75, scale[1]]), (192, 256))
    np.testing.assert_allclose(warp @ np.r_[center, 1.0], [96, 128], atol=1e-4)


def test_simcc_maximum():
    sx = np.zeros((1, 2, 8), np.float32)
    sy = np.zeros((1, 2, 6), np.float32)
    sx[0, 0, 3], sy[0, 0, 5] = 0.8, 0.6
    locs, vals = get_simcc_maximum(sx, sy)
    np.testing.assert_allclose(locs[0, 0], [3, 5])
    np.testing.assert_allclose(vals[0], [0.7, 0.0])
    np.testing.assert_allclose(locs[0, 1], [-1, -1])  # zero response -> invalid


# ---- shuttle --------------------------------------------------------------------------


def test_ensemble_weight_matches_upstream():
    np.testing.assert_allclose(sh.ensemble_weight(8), np.array([1, 2, 3, 4, 4, 3, 2, 1]) / 20)
    w16 = sh.ensemble_weight(16)
    assert w16[7] == w16[8] == w16.max() and abs(w16.sum() - 1) < 1e-6


def test_heatmap_to_point_picks_largest_blob():
    heat = np.zeros((sh.HEIGHT, sh.WIDTH), np.float32)
    heat[10:12, 10:12] = 0.9  # small, brighter
    heat[100:106, 200:210] = 0.7  # larger
    x, y, peak = sh.heatmap_to_point(heat)
    assert (x, y) == (205.0, 103.0) and peak == pytest.approx(0.7)
    assert sh.heatmap_to_point(np.full_like(heat, 0.4)) is None


def test_inpaint_mask():
    y = np.array([500, 500, 0, 0, 0, 500, 500, 30, 0, 0, 500], dtype=float)
    vis = (y > 0).astype(int)
    m = sh.inpaint_mask(y, vis, th_h=54)
    # gap 2..4 is between two low (on-screen) points -> fill; gap 8..9 follows y=30 (top edge,
    # ball left the view) -> leave.
    assert m.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]


class _FakeTrackNet(torch.nn.Module):
    """Output for window position p = frame brightness * (p + 1): position-dependent, so the
    ensemble weights matter."""

    def forward(self, x):
        frames = x[:, 3:].reshape(x.shape[0], -1, 3, sh.HEIGHT, sh.WIDTH).mean(2)
        pos = torch.arange(1, frames.shape[1] + 1, dtype=x.dtype)[None, :, None, None]
        return frames * pos


def _fake_tracker(batch: int):
    t = sh.ShuttleTracker.__new__(sh.ShuttleTracker)
    t.device, t.batch, t.amp, t.seq_len = torch.device("cpu"), batch, False, 8
    t.tracknet = _FakeTrackNet()
    t.weight = torch.from_numpy(sh.ensemble_weight(8))
    return t


@pytest.mark.parametrize("n,batch", [(3, 4), (8, 4), (11, 4), (12, 4), (23, 4), (40, 16)])
def test_streaming_ensemble_matches_brute_force(monkeypatch, n, batch):
    monkeypatch.setattr(sh, "heatmap_to_point", lambda h: (float(h.mean()), 0.0, 0.0))
    vals = np.arange(1, n + 1, dtype=np.float32) * 2  # per-frame brightness
    frames = [np.full((sh.HEIGHT, sh.WIDTH, 3), v, np.uint8) for v in vals]

    t = _fake_tracker(batch)
    t.begin(np.zeros((sh.HEIGHT, sh.WIDTH, 3), np.uint8))
    out = []
    for f in frames:
        out += t.push(f)
    out += t.finish()
    assert [i for i, _, _ in out] == list(range(n))

    # brute force: every window (padded by repeating the last frame if n < 8)
    L, w = 8, sh.ensemble_weight(8)
    seq = list(vals / 255) + [vals[-1] / 255] * max(0, L - n)
    num, den = np.zeros(len(seq)), np.zeros(len(seq))
    for s in range(len(seq) - L + 1):
        for p in range(L):
            num[s + p] += w[p] * seq[s + p] * (p + 1)
            den[s + p] += w[p]
    expected = (num / den)[:n]
    np.testing.assert_allclose([pt[0] for _, pt, _ in out], expected, rtol=1e-5)


def test_heatmap_candidates_keep_every_spot_strongest_first():
    heat = np.zeros((sh.HEIGHT, sh.WIDTH), np.float32)
    heat[10:14, 20:24] = 0.9  # strong
    heat[100:110, 200:210] = 0.6  # bigger but weaker: heatmap_to_point would pick this one
    heat[200:202, 400:402] = 0.35  # weak, still a candidate
    heat[250:252, 50:52] = 0.2  # too weak
    cands = sh.heatmap_to_candidates(heat)
    assert [round(p, 2) for _, _, p in cands] == [0.9, 0.6, 0.35]
    assert cands[0][:2] == (22.0, 12.0)
    assert sh.heatmap_to_point(heat)[2] == pytest.approx(0.6)
