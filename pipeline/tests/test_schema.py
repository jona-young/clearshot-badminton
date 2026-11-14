import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from clearshot.schema import Match

EXAMPLE = Path(__file__).resolve().parents[2] / "shared" / "examples" / "minimal.match.json"


def test_example_validates():
    match = Match.model_validate(json.loads(EXAMPLE.read_text()))
    assert match.rallies[0].shots[0].trajectory.model.value == "gravity_quadratic_drag"


def test_rejects_unknown_fields():
    data = json.loads(EXAMPLE.read_text())
    data["unexpected"] = 1
    with pytest.raises(ValidationError):
        Match.model_validate(data)
