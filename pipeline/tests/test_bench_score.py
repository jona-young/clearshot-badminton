import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))
import labels  # noqa: E402
from score import Prediction, match_frames, score_clip  # noqa: E402

EXAMPLE = labels.load(BENCH / "label.example.json")  # 1920 wide, 60 fps, hits at 120 and 175


def identity(pts):
    return np.asarray(pts, dtype=float) / 100  # pretend 1 px = 1 cm


def perfect() -> Prediction:
    lab = EXAMPLE
    return Prediction(
        shuttle={int(f): (x, y) for f, x, y in lab.shuttle},
        hits=[h.frame for r in lab.rallies for h in r.hits],
        landings=[
            (r.landing.frame, *identity([r.landing.p_px])[0]) for r in lab.rallies if r.landing
        ],
        boxes={
            s.frame: [(int(t.player_id[1]), s.bbox_px)]
            for t in lab.player_boxes.tracks
            for s in t.samples
        },
    )


def test_perfect_prediction_scores_perfectly():
    pred = perfect()
    pred.boxes = {}
    for t in EXAMPLE.player_boxes.tracks:
        for s in t.samples:
            pred.boxes.setdefault(s.frame, []).append((t.player_id, s.bbox_px))
    card = score_clip(EXAMPLE, pred, identity)
    assert card["shuttle"]["recall"] == 1 and card["shuttle"]["precision"] == 1
    assert card["hits"]["precision"] == 1 and card["hits"]["recall"] == 1
    assert card["landing"]["mean_error_cm"] == 0
    assert card["players"]["id_switches"] == 0 and card["players"]["coverage"] == 1


def test_shuttle_far_off_or_where_hidden_is_wrong():
    pred = perfect()
    pred.shuttle[120] = (0.0, 0.0)  # far from the labelled point
    pred.shuttle[130] = (500.0, 500.0)  # frame 130 is hidden in the labels
    s = score_clip(EXAMPLE, pred, identity)["shuttle"]
    assert s["correct"] == s["visible"] - 1
    assert s["predicted"] == s["visible"] + 1


def test_hits_match_within_tolerance_one_to_one():
    assert match_frames([100, 200], [103, 104, 260], tol=6) == [(0, 0)]
    pred = perfect()
    pred.hits = [124, 200, 900]  # 4 frames late (inside 0.1 s), a false hit, one between rallies
    h = score_clip(EXAMPLE, pred, identity)["hits"]
    assert (h["precision"], h["recall"]) == (0.5, 0.5)


def test_missing_stages_are_not_available_not_zero():
    pred = perfect()
    pred.hits, pred.landings = None, None
    card = score_clip(EXAMPLE, pred, identity)
    assert card["hits"]["recall"] is None and card["landing"]["mean_error_cm"] is None


def test_id_switch_counted_when_the_box_changes_id():
    pred = perfect()
    pred.boxes = {}
    for t in EXAMPLE.player_boxes.tracks:
        for k, s in enumerate(t.samples):
            pid = f"{t.player_id}-{k}" if t.player_id == "p1" else t.player_id  # p1 gets new ids
            pred.boxes.setdefault(s.frame, []).append((pid, s.bbox_px))
    p = score_clip(EXAMPLE, pred, identity)["players"]
    assert p["id_switches"] == 1  # p1 has 2 samples: one change


def test_hits_between_rallies_are_ignored():
    pred = perfect()
    pred.hits = [120, 175, 900]  # 900 is long after the only rally ends (236)
    h = score_clip(EXAMPLE, pred, identity)["hits"]
    assert (h["precision"], h["predicted"]) == (1.0, 2)


def test_events_only_clip_scores_hits_but_not_shuttle_or_players():
    lab = EXAMPLE.model_copy(
        update={
            "parts": [labels.Part.events],
            "shuttle": [],
            "player_boxes": labels.PlayerBoxes(tracks=[]),
        }
    )
    card = score_clip(lab, perfect(), identity)
    assert card["hits"]["recall"] == 1.0
    assert card["shuttle"]["recall"] is None and card["shuttle"]["predicted"] == 0
    assert card["players"]["coverage"] is None and card["players"]["boxes"] == 0


def test_shots_between_rallies_and_rally_starts_are_counted():
    serve = EXAMPLE.rallies[0].hits[0].frame
    pred = perfect()
    pred.hits = pred.hits + [serve + 2000]  # a shot long after the rally: between rallies
    pred.rally_starts = [serve + 10, serve + 2000]  # one real start (0.17 s late), one extra
    card = score_clip(EXAMPLE, pred, identity)
    assert card["hits"]["between"] == 1 and card["hits"]["precision"] == 1.0
    assert card["rallies"] == {"matched": 1, "labelled": len(EXAMPLE.rallies), "found": 2}


def test_winners_are_the_next_server_s_team():
    r1 = EXAMPLE.rallies[0]  # served by p1 (team A); ends at 236
    hits = [h.model_copy(update={"frame": h.frame + 500}) for h in r1.hits]
    hits[0].player_id, hits[1].player_id = "p2", "p1"  # served by p2 (team B)
    r2 = r1.model_copy(update={"hits": hits, "end_frame": r1.end_frame + 500})
    lab = EXAMPLE.model_copy(update={"rallies": [r1, r2]})
    pred = perfect()
    pred.winners = [(120, 236, "B"), (620, 736, "A")]  # B won rally 1; rally 2's is unknown
    assert score_clip(lab, pred, identity)["winners"] == {"right": 1, "wrong": 0, "known": 1}
    pred.winners = [(130, 200, "A")]
    assert score_clip(lab, pred, identity)["winners"] == {"right": 0, "wrong": 1, "known": 1}
    pred.winners = [(130, 200, None)]  # no winner named: neither right nor wrong
    assert score_clip(lab, pred, identity)["winners"] == {"right": 0, "wrong": 0, "known": 1}
