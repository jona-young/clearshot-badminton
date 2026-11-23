import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))
import labels  # noqa: E402

EXAMPLE = BENCH / "label.example.json"


def test_example_validates():
    lab = labels.load(EXAMPLE)
    assert lab.rallies[0].hits[0].player_id == "p1"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(unexpected=1),
        lambda d: d["rallies"][0]["hits"][1].update(player_id="p9"),
        lambda d: d["rallies"][0]["hits"].reverse(),
        lambda d: d["shuttle"].reverse(),
        lambda d: d["player_boxes"]["tracks"][0]["samples"][0].update(frame=121),
        lambda d: d["players"].pop(),
    ],
)
def test_rejects_bad_labels(mutate):
    data = json.loads(EXAMPLE.read_text())
    mutate(data)
    with pytest.raises(ValidationError):
        labels.ClipLabels.model_validate(data)


def events_only() -> dict:
    data = json.loads(EXAMPLE.read_text())
    data.update(parts=["events"], shuttle=[])
    data["player_boxes"]["tracks"] = []
    return data


def test_an_events_only_clip_validates_without_shuttle_or_boxes():
    lab = labels.ClipLabels.model_validate(events_only())
    assert lab.parts == [labels.Part.events] and lab.shuttle == []
    # files from before `parts` existed mean everything was labelled
    assert len(labels.load(EXAMPLE).parts) == 3


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(parts=["shuttle"]),  # events are always labelled
        lambda d: d.update(shuttle=[[100, 5.0, 5.0]]),
        lambda d: d["player_boxes"]["tracks"].append({"player_id": "p1", "samples": []}),
    ],
)
def test_events_only_rejects_what_it_says_was_not_labelled(mutate):
    data = events_only()
    mutate(data)
    with pytest.raises(ValidationError):
        labels.ClipLabels.model_validate(data)


def serves_only() -> dict:
    data = events_only()
    data.update(parts=["serves"])
    for r in data["rallies"]:
        r["hits"] = r["hits"][:1]
        r["landing"] = None
    return data


def test_a_serves_only_match_validates_with_one_hit_per_rally():
    lab = labels.ClipLabels.model_validate(serves_only())
    assert all(len(r.hits) == 1 for r in lab.rallies)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["rallies"][0]["hits"].append({"frame": 10**6, "player_id": "p1"}),
        lambda d: d.update(parts=["serves", "events"]),
        lambda d: d.update(parts=[]),
    ],
)
def test_serves_only_rejects_extra_hits_or_mixed_parts(mutate):
    data = serves_only()
    mutate(data)
    with pytest.raises(ValidationError):
        labels.ClipLabels.model_validate(data)


def hits_only() -> dict:
    data = events_only()
    data.update(parts=["hits"])
    for r in data["rallies"]:
        r["landing"] = None
    return data


def test_a_hits_only_match_validates_with_every_hit():
    lab = labels.ClipLabels.model_validate(hits_only())
    assert sum(len(r.hits) for r in lab.rallies) > len(lab.rallies)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(parts=["hits", "events"]),
        lambda d: d.update(parts=["hits", "serves"]),
        lambda d: d["rallies"][0].update(landing={"frame": 10**6, "p_px": [1, 1]}),
    ],
)
def test_hits_only_rejects_landings_or_mixed_parts(mutate):
    data = hits_only()
    mutate(data)
    with pytest.raises(ValidationError):
        labels.ClipLabels.model_validate(data)
