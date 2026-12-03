// Pure helpers for the results page: who is who, and the numbers behind each question.
// No React here.
//
// Court frame (match schema): metres, origin at the net centre on the floor, x across,
// y along (+y = far side), z up.

import type { Match, Player, Rally, Shot, ShotType } from "@/types/match";

import { COURT } from "./replay";

export type Role = "you" | "partner" | "oppA" | "oppB";
export const ROLE_LABEL: Record<Role, string> = {
  you: "You",
  partner: "Partner",
  oppA: "Opponent A",
  oppB: "Opponent B",
};

/** A shot with the rally it belongs to, so a number can link back to its video moment. */
export type ShotRef = { rally: Rally; shot: Shot; index: number };

/**
 * Role of each player id. The uploader is "you"; the other player on the same team is the
 * partner; the other team, sorted by id, is opponent A then B.
 */
export function roles(players: Player[], youId: string): Map<string, Role> {
  const you = players.find((p) => p.id === youId);
  if (!you) throw new Error(`no player ${youId}`);
  const out = new Map<string, Role>([[you.id, "you"]]);
  const sameTeam = (p: Player) => p.team !== undefined && p.team === you.team;
  const partner = players.find((p) => p.id !== you.id && sameTeam(p));
  if (partner) out.set(partner.id, "partner");
  const opps = players.filter((p) => p.id !== you.id && !sameTeam(p)).sort((a, b) => a.id.localeCompare(b.id));
  if (opps[0]) out.set(opps[0].id, "oppA");
  if (opps[1]) out.set(opps[1].id, "oppB");
  return out;
}

/** Every shot of one player, in match order. */
export function shotsBy(match: Match, playerId: string): ShotRef[] {
  const out: ShotRef[] = [];
  for (const rally of match.rallies) {
    rally.shots.forEach((shot, index) => {
      if (shot.hitter_id === playerId) out.push({ rally, shot, index });
    });
  }
  return out;
}

// ---- Question 1: do my high shots land deep enough? ----

/** "Deep" = lands between the doubles back service line (0.76 m inside the baseline) and the baseline. */
export const DEEP_ZONE_M = COURT.halfLength - COURT.doublesLongService;

/** How far inside the baseline a landing is, in metres (negative = past the baseline). */
export function distFromBaseline(y: number): number {
  return COURT.halfLength - Math.abs(y);
}

export type DepthStat = {
  shotType: ShotType;
  total: number; // all shots of this type
  measured: ShotRef[]; // those with a landing point
  deep: ShotRef[];
  short: ShotRef[];
  long: ShotRef[]; // past the baseline
  medianFromBaseline: number | null;
};

export function depthStat(shots: ShotRef[], shotType: ShotType): DepthStat {
  const ofType = shots.filter((r) => r.shot.shot_type === shotType);
  const measured = ofType.filter((r) => r.shot.landing);
  const d = (r: ShotRef) => distFromBaseline(r.shot.landing!.p_m[1]);
  return {
    shotType,
    total: ofType.length,
    measured,
    deep: measured.filter((r) => d(r) >= 0 && d(r) <= DEEP_ZONE_M),
    short: measured.filter((r) => d(r) > DEEP_ZONE_M),
    long: measured.filter((r) => d(r) < 0),
    medianFromBaseline: median(measured.map(d)),
  };
}

// ---- Question 2: are my net shots too high? ----

/** A net shot crossing more than this above the net tape counts as too high (gives the opponent a kill). */
export const NET_TOO_HIGH_M = 0.3;

export type NetStat = {
  total: number;
  measured: ShotRef[]; // those with a net crossing height
  tooHigh: ShotRef[];
  medianAboveNet: number | null;
};

export function netStat(shots: ShotRef[], netHeight: number = COURT.netHeightCentre): NetStat {
  const ofType = shots.filter((r) => r.shot.shot_type === "net_shot");
  const measured = ofType.filter((r) => r.shot.net_height_m !== undefined);
  const above = (r: ShotRef) => r.shot.net_height_m! - netHeight;
  return {
    total: ofType.length,
    measured,
    tooHigh: measured.filter((r) => above(r) > NET_TOO_HIGH_M),
    medianAboveNet: median(measured.map(above)),
  };
}

// ---- Question 3: which corner and which shot loses most often? ----

export type Corner = "front-left" | "front-right" | "back-left" | "back-right" | "unknown";

/**
 * Corner of their own half the hitter stood in, from where the flight starts, as the hitter
 * sees it facing the net. Unknown without a flight.
 */
export function hitCorner(shot: Shot): Corner {
  const p = shot.trajectory?.p0_m;
  if (!p) return "unknown";
  const [x, y] = p;
  const depth = Math.abs(y) < COURT.halfLength / 2 ? "front" : "back";
  // near half (y < 0) faces +y, so their left is -x; far half faces -y, so their left is +x
  const left = y < 0 ? x < 0 : x > 0;
  return `${depth}-${left ? "left" : "right"}`;
}

/** Rallies the player's team lost where the player hit the last shot. */
export function lostOnShot(match: Match, playerId: string): ShotRef[] {
  const team = match.players.find((p) => p.id === playerId)?.team;
  const out: ShotRef[] = [];
  for (const rally of match.rallies) {
    const index = rally.shots.length - 1;
    const shot = rally.shots[index];
    if (!shot || shot.hitter_id !== playerId) continue;
    if (rally.winner_team === undefined || rally.winner_team === team) continue;
    out.push({ rally, shot, index });
  }
  return out;
}

/** Group shot refs by a key, biggest group first. */
export function groupBy<K extends string>(refs: ShotRef[], key: (r: ShotRef) => K): [K, ShotRef[]][] {
  const m = new Map<K, ShotRef[]>();
  for (const r of refs) {
    const k = key(r);
    m.set(k, [...(m.get(k) ?? []), r]);
  }
  return [...m.entries()].sort((a, b) => b[1].length - a[1].length);
}

export function median(xs: number[]): number | null {
  if (xs.length === 0) return null;
  const s = [...xs].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
