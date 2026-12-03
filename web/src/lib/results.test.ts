import { describe, expect, it } from "vitest";

import type { Match, Player, Rally, Shot } from "@/types/match";

import { depthStat, hitCorner, lostOnShot, median, netStat, roles, shotsBy } from "./results";

const PLAYERS: Player[] = [
  { id: "p1", side: "near", team: "A" },
  { id: "p2", side: "near", team: "A" },
  { id: "p4", side: "far", team: "B" },
  { id: "p3", side: "far", team: "B" },
];

// A made-up shot; start = where the flight starts (x, y), land = landing y.
function shot(hitter: string, type: Shot["shot_type"], extra: Partial<Shot> = {}): Shot {
  return { id: "s", hitter_id: hitter, shot_type: type, hit_frame: 0, hit_s: 0, end_frame: 0, end_s: 0, ...extra };
}
const flight = (x: number, y: number) =>
  ({ trajectory: { model: "gravity_quadratic_drag", p0_m: [x, y, 1], v0_mps: [0, 0, 0], samples: [] } }) as Partial<Shot>;
const land = (y: number) => ({ landing: { p_m: [0, y], in_bounds: true } }) as Partial<Shot>;

function match(rallies: Rally[]): Match {
  return { players: PLAYERS, rallies } as unknown as Match;
}
const rally = (shots: Shot[], winner_team?: "A" | "B"): Rally =>
  ({ id: "r", start_frame: 0, end_frame: 0, start_s: 0, end_s: 0, shots, winner_team }) as Rally;

describe("roles", () => {
  it("uploader is you, teammate is partner, other team sorted by id", () => {
    const r = roles(PLAYERS, "p1");
    expect(Object.fromEntries(r)).toEqual({ p1: "you", p2: "partner", p3: "oppA", p4: "oppB" });
  });
  it("works from the far side too", () => {
    expect(Object.fromEntries(roles(PLAYERS, "p4"))).toEqual({ p4: "you", p3: "partner", p1: "oppA", p2: "oppB" });
  });
});

describe("depthStat", () => {
  it("splits landings into deep (last 0.76 m), short and past the baseline, either end", () => {
    const m = match([
      rally([
        shot("p1", "lift", land(6.5)), // 0.2 m inside: deep
        shot("p1", "lift", land(-6.0)), // 0.7 m inside, other end: deep
        shot("p1", "lift", land(5.0)), // 1.7 m inside: short
        shot("p1", "lift", land(7.0)), // 0.3 m past: long
        shot("p1", "lift"), // no landing: not measured
        shot("p1", "clear", land(6.5)),
      ]),
    ]);
    const s = depthStat(shotsBy(m, "p1"), "lift");
    expect([s.total, s.measured.length, s.deep.length, s.short.length, s.long.length]).toEqual([5, 4, 2, 1, 1]);
    expect(s.medianFromBaseline).toBeCloseTo(0.45);
  });
});

describe("netStat", () => {
  it("counts net shots more than 30 cm over the tape", () => {
    const m = match([
      rally([
        shot("p1", "net_shot", { net_height_m: 1.6 }),
        shot("p1", "net_shot", { net_height_m: 1.9 }),
        shot("p1", "net_shot"),
        shot("p1", "drive", { net_height_m: 2.5 }),
      ]),
    ]);
    const s = netStat(shotsBy(m, "p1"), 1.5);
    expect([s.total, s.measured.length, s.tooHigh.length]).toEqual([3, 2, 1]);
    expect(s.medianAboveNet).toBeCloseTo(0.25);
  });
});

describe("hitCorner", () => {
  it("names the corner as the hitter sees it facing the net", () => {
    expect(hitCorner(shot("p1", "lift", flight(-2, -1)))).toBe("front-left"); // near half
    expect(hitCorner(shot("p1", "lift", flight(-2, -5)))).toBe("back-left");
    expect(hitCorner(shot("p3", "lift", flight(-2, 5)))).toBe("back-right"); // far half: mirrored
    expect(hitCorner(shot("p3", "lift"))).toBe("unknown");
  });
});

describe("lostOnShot", () => {
  it("keeps rallies the player's team lost on the player's own last shot", () => {
    const m = match([
      rally([shot("p3", "serve"), shot("p1", "smash")], "B"), // lost on p1's shot
      rally([shot("p3", "serve"), shot("p1", "smash")], "A"), // won
      rally([shot("p1", "serve"), shot("p3", "smash")], "B"), // lost, but on p3's shot
      rally([shot("p3", "serve"), shot("p1", "drive")]), // winner unknown
    ]);
    expect(lostOnShot(m, "p1").map((r) => r.shot.shot_type)).toEqual(["smash"]);
  });
});

describe("median", () => {
  it("handles empty, odd and even lists", () => {
    expect(median([])).toBeNull();
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 3, 2])).toBe(2.5);
  });
});
