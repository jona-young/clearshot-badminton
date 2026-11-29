/* GENERATED from shared/match.schema.json by shared/generate.sh. Do not edit. */

export type MatchFormat = "singles" | "doubles";
/**
 * @minItems 2
 * @maxItems 2
 */
export type Vec2 = [number, number];
/**
 * @minItems 3
 * @maxItems 3
 */
export type Vec3 = [number, number, number];
/**
 * near = the half of the court closest to the camera (y < 0).
 */
export type CourtSide = "near" | "far";
/**
 * Doubles partners share a team; in singles each player is their own team.
 */
export type Team = "A" | "B";
/**
 * Kind of shot, by what the shuttle does after the hit (not what came before it). unsure: a hit whose type couldn't be told.
 */
export type ShotType =
  "serve" | "clear" | "drop" | "smash" | "net_shot" | "drive" | "lift" | "push" | "block" | "net_kill" | "unsure";
/**
 * Physics model used for the fit.
 */
export type TrajectoryModel = "gravity_quadratic_drag";
export type Confidence = number;
export type HeatmapKind = "footwork" | "landing";

/**
 * Output of one processed match video: calibration, players, rallies, shots with fitted 3D trajectories, and court-plane stats. DRAFT: breaking changes allowed until 1.0.0.
 *
 * Coordinate frame (court frame): metres, right-handed, origin at the centre of the net on the floor. x runs across the court (sideline to sideline, -3.05..3.05), y runs along the court (baseline to baseline, -6.7..6.7, positive y is the far side from the camera), z is up. Times are seconds from the start of the video; frames are 0-based indices into the source video.
 */
export interface Match {
  /**
   * Version of this schema the file was written against.
   */
  schema_version: "0.1.0";
  match_id: string;
  created_at: string;
  format: MatchFormat;
  video: VideoInfo;
  court: Court;
  /**
   * @minItems 1
   * @maxItems 4
   */
  players: [Player] | [Player, Player] | [Player, Player, Player] | [Player, Player, Player, Player];
  rallies: Rally[];
  /**
   * Per-player footwork and pose samples. Optional; omitted in lightweight exports.
   */
  player_tracks?: PlayerTrack[];
  /**
   * Cleaned 2D shuttle detections, one per frame where the shuttle was seen. Optional; used for debugging and correction tools.
   */
  shuttle_track?: ShuttleDetection[];
  stats?: MatchStats;
  pipeline: PipelineInfo;
}
export interface VideoInfo {
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  duration_s: number;
  /**
   * Storage key of the raw video (e.g. an R2 object key). May point to a deleted object after the retention window.
   */
  source_uri?: string;
}
export interface Court {
  length_m: number;
  width_m: number;
  /**
   * Net height at the posts.
   */
  net_height_m?: number;
  calibration: Calibration;
}
export interface Calibration {
  /**
   * Outer doubles-court corners in pixels, in order: near-left, near-right, far-right, far-left (as seen from the camera).
   *
   * @minItems 4
   * @maxItems 4
   */
  image_corners_px: [Vec2, Vec2, Vec2, Vec2];
  /**
   * 3x3 intrinsic matrix K, row-major.
   *
   * @minItems 3
   * @maxItems 3
   */
  camera_matrix: [Vec3, Vec3, Vec3];
  /**
   * OpenCV distortion coefficients (k1, k2, p1, p2[, k3...]).
   */
  dist_coeffs?: number[];
  /**
   * Rodrigues rotation, court frame to camera frame (OpenCV solvePnP convention).
   */
  rvec: Vec3;
  /**
   * Translation, court frame to camera frame, metres.
   */
  tvec: Vec3;
  /**
   * Camera centre in the court frame.
   */
  camera_position_m: Vec3;
  reprojection_error_px: number;
}
export interface Player {
  /**
   * Stable ID within this match, e.g. "p1".
   */
  id: string;
  /**
   * Side at the start of the match.
   */
  side: CourtSide;
  team?: Team;
  display_name?: string;
}
export interface Rally {
  id: string;
  start_frame: number;
  end_frame: number;
  start_s: number;
  end_s: number;
  winner_team?: Team;
  shots: Shot[];
}
export interface Shot {
  id: string;
  /**
   * Player.id of the hitter.
   */
  hitter_id: string;
  /**
   * What the shuttle does after the hit. Missing until the shot type model has run.
   */
  shot_type?: ShotType;
  hit_frame: number;
  hit_s: number;
  /**
   * Frame of the next hit or the landing.
   */
  end_frame: number;
  end_s: number;
  /**
   * The fitted 3D flight. Missing when no flight fits the shuttle dots (shuttle hidden, too few dots); the hit and its hitter still count.
   */
  trajectory?: Trajectory3D;
  peak_height_m?: number;
  initial_speed_kmh?: number;
  /**
   * Where the flight meets the floor: where it landed for a rally's last shot, else where it would have landed had nobody hit it (see Landing.reached). Missing without a trajectory.
   */
  landing?: Landing;
  /**
   * Height of the flight where it crosses the net. Missing if it doesn't cross or there is no trajectory.
   */
  net_height_m?: number;
  confidence?: Confidence;
  user_corrected?: boolean;
}
export interface Trajectory3D {
  model: TrajectoryModel;
  /**
   * Position at hit_s, court frame.
   */
  p0_m: Vec3;
  /**
   * Velocity at hit_s, m/s.
   */
  v0_mps: Vec3;
  /**
   * Quadratic drag term k in a = g - k|v|v, 1/m.
   */
  drag_coeff?: number;
  /**
   * Densely sampled path for rendering. t is seconds from hit_s.
   */
  samples: TrajectorySample[];
  /**
   * Reprojection RMSE of the fit against the 2D track.
   */
  fit_rmse_px?: number;
}
export interface TrajectorySample {
  t: number;
  p: Vec3;
}
export interface Landing {
  /**
   * Landing point (x, y) on the floor, court frame.
   */
  p_m: Vec2;
  /**
   * Judged against the court lines for the match format.
   */
  in_bounds: boolean;
  /**
   * True: the shuttle reached the floor here (the rally's last shot). False: it was hit before landing; this is where its flight would have come down.
   */
  reached?: boolean;
}
export interface PlayerTrack {
  player_id: string;
  samples: PlayerSample[];
}
export interface PlayerSample {
  frame: number;
  /**
   * Midpoint between the ankles projected to the floor, court frame.
   */
  feet_m: Vec2;
  /**
   * x1, y1, x2, y2 in pixels.
   *
   * @minItems 4
   * @maxItems 4
   */
  bbox_px?: [number, number, number, number];
  /**
   * 17 COCO keypoints as [x, y, score].
   *
   * @minItems 17
   * @maxItems 17
   */
  keypoints_px?: [Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3, Vec3];
}
export interface ShuttleDetection {
  frame: number;
  p_px: Vec2;
  confidence: Confidence;
}
export interface MatchStats {
  heatmaps?: Heatmap[];
}
export interface Heatmap {
  kind: HeatmapKind;
  /**
   * Omitted for whole-match heatmaps.
   */
  player_id?: string;
  cell_size_m: number;
  /**
   * Court-frame (x, y) of the corner of cell [0][0].
   */
  origin_m: Vec2;
  nx: number;
  ny: number;
  /**
   * Row-major, ny rows of nx values. Seconds spent (footwork) or counts (landing).
   */
  values: number[][];
}
export interface PipelineInfo {
  version: string;
  git_commit?: string;
  models?: ModelInfo[];
  processing_time_s?: number;
}
export interface ModelInfo {
  name: string;
  weights?: string;
  license: string;
}
