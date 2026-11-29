# GENERATED from shared/match.schema.json by shared/generate.sh. Do not edit.

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from typing_extensions import TypeAliasType


class MatchFormat(StrEnum):
    singles = 'singles'
    doubles = 'doubles'


class CourtSide(StrEnum):
    """
    near = the half of the court closest to the camera (y < 0).
    """

    near = 'near'
    far = 'far'


Vec2 = TypeAliasType("Vec2", Annotated[list[float], Field(max_length=2, min_length=2)])


Vec3 = TypeAliasType("Vec3", Annotated[list[float], Field(max_length=3, min_length=3)])


Confidence = TypeAliasType("Confidence", Annotated[float, Field(ge=0.0, le=1.0)])


class VideoInfo(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    fps: Annotated[float, Field(gt=0.0)]
    width: Annotated[int, Field(ge=1)]
    height: Annotated[int, Field(ge=1)]
    frame_count: Annotated[int, Field(ge=0)]
    duration_s: Annotated[float, Field(ge=0.0)]
    source_uri: str | None = None
    """
    Storage key of the raw video (e.g. an R2 object key). May point to a deleted object after the retention window.
    """


class Calibration(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    image_corners_px: Annotated[list[Vec2], Field(max_length=4, min_length=4)]
    """
    Outer doubles-court corners in pixels, in order: near-left, near-right, far-right, far-left (as seen from the camera).
    """
    camera_matrix: Annotated[list[Vec3], Field(max_length=3, min_length=3)]
    """
    3x3 intrinsic matrix K, row-major.
    """
    dist_coeffs: list[float] | None = None
    """
    OpenCV distortion coefficients (k1, k2, p1, p2[, k3...]).
    """
    rvec: Vec3
    """
    Rodrigues rotation, court frame to camera frame (OpenCV solvePnP convention).
    """
    tvec: Vec3
    """
    Translation, court frame to camera frame, metres.
    """
    camera_position_m: Vec3
    """
    Camera centre in the court frame.
    """
    reprojection_error_px: Annotated[float, Field(ge=0.0)]


class TrajectorySample(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    t: Annotated[float, Field(ge=0.0)]
    p: Vec3


class Landing(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    p_m: Vec2
    """
    Landing point (x, y) on the floor, court frame.
    """
    in_bounds: bool
    """
    Judged against the court lines for the match format.
    """
    reached: bool | None = True
    """
    True: the shuttle reached the floor here (the rally's last shot). False: it was hit before landing; this is where its flight would have come down.
    """


class PlayerSample(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    frame: Annotated[int, Field(ge=0)]
    feet_m: Vec2
    """
    Midpoint between the ankles projected to the floor, court frame.
    """
    bbox_px: Annotated[list[float] | None, Field(max_length=4, min_length=4)] = None
    """
    x1, y1, x2, y2 in pixels.
    """
    keypoints_px: Annotated[list[Vec3] | None, Field(max_length=17, min_length=17)] = None
    """
    17 COCO keypoints as [x, y, score].
    """


class ShuttleDetection(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    frame: Annotated[int, Field(ge=0)]
    p_px: Vec2
    confidence: Confidence


class Team(StrEnum):
    """
    Doubles partners share a team; in singles each player is their own team.
    """

    A = 'A'
    B = 'B'


class TrajectoryModel(StrEnum):
    """
    Physics model used for the fit.
    """

    gravity_quadratic_drag = 'gravity_quadratic_drag'


class HeatmapKind(StrEnum):
    footwork = 'footwork'
    landing = 'landing'


class ModelInfo(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    name: str
    weights: str | None = None
    license: str


class ShotType(StrEnum):
    """
    Kind of shot, by what the shuttle does after the hit (not what came before it). unsure: a hit whose type couldn't be told.
    """

    serve = 'serve'
    clear = 'clear'
    drop = 'drop'
    smash = 'smash'
    net_shot = 'net_shot'
    drive = 'drive'
    lift = 'lift'
    push = 'push'
    block = 'block'
    net_kill = 'net_kill'
    unsure = 'unsure'


class Court(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    length_m: float
    width_m: float
    net_height_m: float | None = 1.55
    """
    Net height at the posts.
    """
    calibration: Calibration


class Player(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    id: Annotated[str, Field(min_length=1)]
    """
    Stable ID within this match, e.g. "p1".
    """
    side: CourtSide
    """
    Side at the start of the match.
    """
    team: Team | None = None
    display_name: str | None = None


class Trajectory3D(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    model: TrajectoryModel
    p0_m: Vec3
    """
    Position at hit_s, court frame.
    """
    v0_mps: Vec3
    """
    Velocity at hit_s, m/s.
    """
    drag_coeff: Annotated[float | None, Field(ge=0.0)] = None
    """
    Quadratic drag term k in a = g - k|v|v, 1/m.
    """
    samples: list[TrajectorySample]
    """
    Densely sampled path for rendering. t is seconds from hit_s.
    """
    fit_rmse_px: Annotated[float | None, Field(ge=0.0)] = None
    """
    Reprojection RMSE of the fit against the 2D track.
    """


class PlayerTrack(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    player_id: str
    samples: list[PlayerSample]


class Heatmap(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    kind: HeatmapKind
    player_id: str | None = None
    """
    Omitted for whole-match heatmaps.
    """
    cell_size_m: Annotated[float, Field(gt=0.0)]
    origin_m: Vec2
    """
    Court-frame (x, y) of the corner of cell [0][0].
    """
    nx: Annotated[int, Field(ge=1)]
    ny: Annotated[int, Field(ge=1)]
    values: list[list[float]]
    """
    Row-major, ny rows of nx values. Seconds spent (footwork) or counts (landing).
    """


class PipelineInfo(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    version: str
    git_commit: str | None = None
    models: list[ModelInfo] | None = None
    processing_time_s: Annotated[float | None, Field(ge=0.0)] = None


class Shot(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    id: Annotated[str, Field(min_length=1)]
    hitter_id: str
    """
    Player.id of the hitter.
    """
    shot_type: ShotType | None = None
    """
    What the shuttle does after the hit. Missing until the shot type model has run.
    """
    hit_frame: Annotated[int, Field(ge=0)]
    hit_s: Annotated[float, Field(ge=0.0)]
    end_frame: Annotated[int, Field(ge=0)]
    """
    Frame of the next hit or the landing.
    """
    end_s: Annotated[float, Field(ge=0.0)]
    trajectory: Trajectory3D | None = None
    """
    The fitted 3D flight. Missing when no flight fits the shuttle dots (shuttle hidden, too few dots); the hit and its hitter still count.
    """
    peak_height_m: float | None = None
    initial_speed_kmh: Annotated[float | None, Field(ge=0.0)] = None
    landing: Landing | None = None
    """
    Where the flight meets the floor: where it landed for a rally's last shot, else where it would have landed had nobody hit it (see Landing.reached). Missing without a trajectory.
    """
    net_height_m: float | None = None
    """
    Height of the flight where it crosses the net. Missing if it doesn't cross or there is no trajectory.
    """
    confidence: Confidence | None = None
    user_corrected: bool | None = False


class MatchStats(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    heatmaps: list[Heatmap] | None = None


class Rally(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
    )
    id: Annotated[str, Field(min_length=1)]
    start_frame: Annotated[int, Field(ge=0)]
    end_frame: Annotated[int, Field(ge=0)]
    start_s: Annotated[float, Field(ge=0.0)]
    end_s: Annotated[float, Field(ge=0.0)]
    winner_team: Team | None = None
    shots: list[Shot]


class Match(BaseModel):
    """
    Output of one processed match video: calibration, players, rallies, shots with fitted 3D trajectories, and court-plane stats. DRAFT: breaking changes allowed until 1.0.0.

    Coordinate frame (court frame): metres, right-handed, origin at the centre of the net on the floor. x runs across the court (sideline to sideline, -3.05..3.05), y runs along the court (baseline to baseline, -6.7..6.7, positive y is the far side from the camera), z is up. Times are seconds from the start of the video; frames are 0-based indices into the source video.
    """

    model_config = ConfigDict(
        extra='forbid',
    )
    schema_version: Literal['0.1.0']
    """
    Version of this schema the file was written against.
    """
    match_id: Annotated[str, Field(min_length=1)]
    created_at: AwareDatetime
    format: MatchFormat
    video: VideoInfo
    court: Court
    players: Annotated[list[Player], Field(max_length=4, min_length=1)]
    rallies: list[Rally]
    player_tracks: list[PlayerTrack] | None = None
    """
    Per-player footwork and pose samples. Optional; omitted in lightweight exports.
    """
    shuttle_track: list[ShuttleDetection] | None = None
    """
    Cleaned 2D shuttle detections, one per frame where the shuttle was seen. Optional; used for debugging and correction tools.
    """
    stats: MatchStats | None = None
    pipeline: PipelineInfo
