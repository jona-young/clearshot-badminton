import numpy as np
import torch

from clearshot.phase0.shuttle_pick import N_FEATURES, K, PickerNet, Scene, features, pick_track


def scene(poses=()):
    return Scene(1920, 1080, 60.0, None, list(poses), start_frame=100)


def player(box, wrist):
    kpts = [[0.0, 0.0, 0.0]] * 17
    kpts[9] = [*wrist, 0.9]
    return {"box": box, "on_court": True, "kpts": kpts}


def test_features_shape_and_mask():
    cands = [[[100.0, 200.0, 0.9], [900.0, 300.0, 0.5]], [], [[105.0, 205.0, 0.8]]]
    x, mask = features(cands, 0, scene())
    assert x.shape == (K, N_FEATURES)
    assert mask.tolist() == [True, True, False, False]
    assert x[0, 0] == np.float32(100 / 1920) and x[0, 2] == np.float32(0.9)
    assert not x[2:].any()


def test_people_uses_frames_from_run_start():
    poses = [
        {"frame": 100, "people": []},
        {"frame": 110, "people": [player([0, 0, 10, 100], [5, 5])]},
    ]
    boxes, kpts = scene(poses).people(9)  # frame 109 of the video: nearest pose is 110
    assert boxes.shape == (1, 4) and len(kpts) == 1


def test_wrist_distance_feature():
    poses = [{"frame": 100, "people": [player([0, 0, 100, 200], [50.0, 50.0])]}]
    x, _ = features([[[50.0, 250.0, 0.9]]], 0, scene(poses))
    assert x[0, N_FEATURES - 2] == np.float32(1.0)  # 200 px from the wrist, players 200 px tall


def test_pick_track_takes_best_spot_or_none():
    # a network whose score is the spot's heatmap peak (feature 2); "no shuttle" scores 0.5
    net = PickerNet()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.f[0].weight[0, 2] = 1.0
        net.f[2].weight[0, 0] = 1.0
        net.f[4].weight[0, 0] = 1.0
        net.none.fill_(0.5)
    cands = [[[10.0, 20.0, 0.4], [30.0, 40.0, 0.9]], [[10.0, 20.0, 0.3]], []]
    t = pick_track(cands, scene(), net)
    assert t.x[0] == 30.0 and t.source[0] == 1
    assert np.isnan(t.x[1]) and np.isnan(t.x[2]) and t.source[1:].tolist() == [0, 0]
