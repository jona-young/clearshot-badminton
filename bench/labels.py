"""Ground-truth label format for benchmark clips: one `bench/labels/<clip>.json` per clip.

The human guide (what to label and how, plus the CVAT setup) is bench/LABELS.md.
Frames are 0-based indices into the clip file. Pixels are in the clip's full resolution.
Everything is labelled in pixels; bench.py converts to the court frame with the 4 corners.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Px = Annotated[list[float], Field(min_length=2, max_length=2)]
Box = Annotated[list[float], Field(min_length=4, max_length=4)]
Keypoint = Annotated[list[float], Field(min_length=3, max_length=3)]
Frame = Annotated[int, Field(ge=0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Format(StrEnum):
    singles = "singles"
    doubles = "doubles"


class Part(StrEnum):
    events = "events"  # hits, rally ends, landings (always labelled)
    shuttle = "shuttle"  # the shuttle on every rally frame
    players = "players"  # player boxes
    serves = "serves"  # only each rally's serve and end (training labels in train/labels/)
    hits = "hits"  # every hit and rally end, no landings (training labels in train/labels/)


class Camera(StrEnum):
    baseline = "baseline"
    corner = "corner"


class Clip(_Strict):
    name: str
    """Clip file stem, e.g. "gymA-doubles-01"; matches bench/clips/<name>.mp4."""
    gym: str
    format: Format
    camera: Camera
    tags: list[str] = []
    """Hard conditions, e.g. "white-walls", "background-shuttles", "backlight", "low-light"."""
    fps: Annotated[float, Field(gt=0)]
    width: Annotated[int, Field(ge=1)]
    height: Annotated[int, Field(ge=1)]
    frame_count: Annotated[int, Field(ge=1)]


class Court(_Strict):
    corners_px: Annotated[list[Px], Field(min_length=4, max_length=4)]
    """Outer doubles corners: near-left, near-right, far-right, far-left (as seen from the camera)."""


class Player(_Strict):
    id: Annotated[str, Field(pattern=r"^p[1-4]$")]
    team: Literal["A", "B"]
    """Team A starts the clip on the near side."""


class Hit(_Strict):
    frame: Frame
    """Frame closest to racket-shuttle contact."""
    player_id: str


class Landing(_Strict):
    frame: Frame
    """First frame the shuttle touches the floor."""
    p_px: Px
    """Point where the cork touches the floor."""


class Rally(_Strict):
    hits: Annotated[list[Hit], Field(min_length=1)]
    """In order; the first hit is the serve and starts the rally."""
    end_frame: Frame
    """Last frame the shuttle is in play (landing, net, or play stops)."""
    landing: Landing | None = None
    """None when the shuttle never reaches the floor in view (net, caught, out of frame)."""


class PlayerSample(_Strict):
    frame: Frame
    bbox_px: Box
    """x1, y1, x2, y2 around the body, not the racket."""
    keypoints_px: Annotated[list[Keypoint], Field(min_length=17, max_length=17)] | None = None
    """17 COCO keypoints as [x, y, v]; v = 0 not labelled, 1 hidden (estimated), 2 visible."""


class PlayerTrack(_Strict):
    player_id: str
    samples: list[PlayerSample]


class PlayerBoxes(_Strict):
    stride: Annotated[int, Field(ge=1)] = 5
    """Boxes are kept on every `stride`-th frame (0, stride, 2*stride, ...)."""
    tracks: list[PlayerTrack]


class ClipLabels(_Strict):
    kind: Literal["clearshot.bench.labels"] = "clearshot.bench.labels"
    version: Literal[1] = 1
    clip: Clip
    court: Court
    players: Annotated[list[Player], Field(min_length=2, max_length=4)]
    parts: list[Part] = [Part.events, Part.shuttle, Part.players]
    """What was labelled. An events-only clip (hits, rally ends, landings) has no shuttle points
    and no player boxes, and bench reports those metrics as not labelled. A serves-only match
    has just one hit per rally, the serve, plus the rally end: it says when play is live, for
    training, and can't be benchmarked (its other hits weren't labelled). A hits-only match adds
every hit after the serve, still without landings, for training a hit detector."""
    rallies: list[Rally]
    shuttle: list[Annotated[list[float], Field(min_length=3, max_length=3)]]
    """[frame, x_px, y_px] for every frame the match shuttle is visible. A rally frame that is
    not listed means the shuttle is hidden or out of frame. Background shuttles are never labelled."""
    player_boxes: PlayerBoxes

    @model_validator(mode="after")
    def _check(self) -> ClipLabels:
        ids = {p.id for p in self.players}
        n = self.clip.frame_count
        want = 2 if self.clip.format == Format.singles else 4
        if len(ids) != len(self.players) or len(ids) != want:
            raise ValueError(f"{self.clip.format} needs {want} distinct player ids")
        if sum(p in self.parts for p in (Part.events, Part.serves, Part.hits)) != 1:
            raise ValueError("parts must include exactly one of events, serves and hits")
        for only in (Part.serves, Part.hits):
            if only in self.parts and set(self.parts) != {only}:
                raise ValueError(f"a {only}-only match has no other parts")
        if Part.serves in self.parts:
            if bad := [i for i, r in enumerate(self.rallies) if len(r.hits) != 1]:
                raise ValueError(f"serves-only: rallies {bad} need exactly one hit, the serve")
        if Part.shuttle not in self.parts and self.shuttle:
            raise ValueError("shuttle points given, but parts says the shuttle wasn't labelled")
        if Part.players not in self.parts and self.player_boxes.tracks:
            raise ValueError("player boxes given, but parts says players weren't labelled")
        frames = [int(f) for f, _, _ in self.shuttle]
        if frames != sorted(set(frames)) or (frames and not 0 <= frames[0] <= frames[-1] < n):
            raise ValueError("shuttle frames must be unique, ascending and inside the clip")
        prev_end = -1
        for i, r in enumerate(self.rallies):
            hf = [h.frame for h in r.hits]
            if hf != sorted(hf) or hf[0] <= prev_end or r.end_frame < hf[-1] or r.end_frame >= n:
                raise ValueError(f"rally {i}: frames out of order or outside the clip")
            if r.landing and Part.hits in self.parts:
                raise ValueError(f"rally {i}: hits-only labels have no landings")
            if r.landing and not hf[-1] < r.landing.frame <= r.end_frame:
                raise ValueError(f"rally {i}: landing must fall after the last hit, by end_frame")
            if bad := {h.player_id for h in r.hits} - ids:
                raise ValueError(f"rally {i}: unknown player ids {sorted(bad)}")
            prev_end = r.end_frame
        for t in self.player_boxes.tracks:
            if t.player_id not in ids:
                raise ValueError(f"player_boxes: unknown player id {t.player_id}")
            if any(s.frame % self.player_boxes.stride or s.frame >= n for s in t.samples):
                raise ValueError(f"player_boxes {t.player_id}: frame off the stride or clip")
        return self


def load(path: Path) -> ClipLabels:
    return ClipLabels.model_validate(json.loads(path.read_text()))
