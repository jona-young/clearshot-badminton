// Pure playback helpers for the 3D replay. No React or three.js here.
//
// Court frame (match schema): metres, origin at the net centre on the floor, x across,
// y along (+y = far side), z up. The viewer renders in this frame inside a group rotated so
// court z becomes three.js "up"; see courtToThree for the explicit mapping.

import type { Match, Rally, Shot, Trajectory3D, Vec3 } from "@/types/match";

/** A shot with a fitted flight: the only kind the 3D replay can draw. */
export type FlownShot = Shot & { trajectory: Trajectory3D };
export type FlownRally = Omit<Rally, "shots"> & { shots: FlownShot[] };

/** The rally with only its shots that have a fitted flight (a hit can count without one). */
export function withFlights(rally: Rally): FlownRally {
  return { ...rally, shots: rally.shots.filter((s): s is FlownShot => s.trajectory !== undefined) };
}

export const COURT = {
  halfLength: 6.7,
  halfWidthDoubles: 3.05,
  halfWidthSingles: 2.59,
  shortService: 1.98,
  doublesLongService: 6.7 - 0.76,
  netHeightCentre: 1.524,
  netHeightPosts: 1.55,
  netDepth: 0.76,
  line: 0.04,
} as const;

/** Court frame (x, y, z-up) -> three.js world (x, y-up, z toward the near side). */
export function courtToThree([x, y, z]: Vec3): [number, number, number] {
  return [x, z, -y];
}

/** Linear interpolation of a shot's sampled path at `t` seconds after the hit (clamped). */
export function positionAt(shot: FlownShot, t: number): Vec3 {
  const s = shot.trajectory.samples;
  if (s.length === 0) return shot.trajectory.p0_m;
  if (t <= s[0].t) return s[0].p;
  const last = s[s.length - 1];
  if (t >= last.t) return last.p;
  // binary search for the segment containing t
  let lo = 0;
  let hi = s.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (s[mid].t <= t) lo = mid;
    else hi = mid;
  }
  const a = s[lo];
  const b = s[hi];
  const f = (t - a.t) / (b.t - a.t);
  return [
    a.p[0] + f * (b.p[0] - a.p[0]),
    a.p[1] + f * (b.p[1] - a.p[1]),
    a.p[2] + f * (b.p[2] - a.p[2]),
  ];
}

/** Index of the shot in flight at absolute video time `ts` (last shot once the rally is over). */
export function shotIndexAt(rally: FlownRally, ts: number): number {
  const shots = rally.shots;
  for (let i = shots.length - 1; i >= 0; i--) {
    if (ts >= shots[i].hit_s) return i;
  }
  return 0;
}

/** Shuttle position at absolute video time `ts` within a rally. */
export function rallyPositionAt(rally: FlownRally, ts: number): { shot: number; p: Vec3 } {
  const i = shotIndexAt(rally, ts);
  const shot = rally.shots[i];
  return { shot: i, p: positionAt(shot, ts - shot.hit_s) };
}

/** Sampled points of a shot up to `t` seconds after the hit, ending exactly at `t`. */
export function pathUntil(shot: FlownShot, t: number): Vec3[] {
  const pts: Vec3[] = [];
  for (const s of shot.trajectory.samples) {
    if (s.t >= t) break;
    pts.push(s.p);
  }
  pts.push(positionAt(shot, t));
  return pts;
}

export function apex(shot: FlownShot): Vec3 {
  let best = shot.trajectory.samples[0]?.p ?? shot.trajectory.p0_m;
  for (const s of shot.trajectory.samples) if (s.p[2] > best[2]) best = s.p;
  return best;
}

export function speedKmh(shot: FlownShot): number {
  if (shot.initial_speed_kmh !== undefined) return shot.initial_speed_kmh;
  const [vx, vy, vz] = shot.trajectory.v0_mps;
  return Math.hypot(vx, vy, vz) * 3.6;
}

export function peakHeight(shot: FlownShot): number {
  return shot.peak_height_m ?? apex(shot)[2];
}

/** Light structural check: enough to fail clearly on the wrong file, not a full validator. */
export function checkMatch(data: unknown): Match {
  const m = data as Partial<Match> | null;
  if (!m || typeof m !== "object") throw new Error("not a JSON object");
  if (m.schema_version !== "0.1.0")
    throw new Error(`unsupported schema_version ${String(m.schema_version)} (expected 0.1.0)`);
  if (!Array.isArray(m.rallies)) throw new Error("missing rallies");
  return m as Match;
}

export function formatClock(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
}
