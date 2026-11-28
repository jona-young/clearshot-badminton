import { describe, expect, it } from "vitest";

import {
  checkMatch,
  type FlownRally,
  type FlownShot,
  formatClock,
  peakHeight,
  positionAt,
  shotIndexAt,
  speedKmh,
} from "./replay";

// A made-up shot: hit at 10 s, three samples 0.5 s apart, highest point 4 m at 0.5 s.
function shot(hit_s: number, extra: Partial<FlownShot> = {}): FlownShot {
  return {
    hit_s,
    end_s: hit_s + 1,
    trajectory: {
      p0_m: [0, -5, 1],
      v0_mps: [0, 10, 0],
      samples: [
        { t: 0, p: [0, -5, 1] },
        { t: 0.5, p: [0, 0, 4] },
        { t: 1, p: [0, 5, 0] },
      ],
    },
    ...extra,
  } as unknown as FlownShot;
}

describe("positionAt", () => {
  it("is halfway between two samples halfway in time", () => {
    expect(positionAt(shot(10), 0.25)).toEqual([0, -2.5, 2.5]);
  });
  it("holds the first and last point outside the flight", () => {
    expect(positionAt(shot(10), -1)).toEqual([0, -5, 1]);
    expect(positionAt(shot(10), 9)).toEqual([0, 5, 0]);
  });
});

describe("shotIndexAt", () => {
  const rally = { shots: [shot(10), shot(11), shot(12)] } as unknown as FlownRally;
  it("picks the shot hit most recently", () => {
    expect(shotIndexAt(rally, 11.5)).toBe(1);
  });
  it("stays on the first shot before the serve and the last after the rally", () => {
    expect(shotIndexAt(rally, 5)).toBe(0);
    expect(shotIndexAt(rally, 99)).toBe(2);
  });
});

describe("shot numbers", () => {
  it("works out speed from the starting velocity: 10 m/s = 36 km/h", () => {
    expect(speedKmh(shot(0))).toBeCloseTo(36);
  });
  it("prefers the speed the pipeline wrote, when there is one", () => {
    expect(speedKmh(shot(0, { initial_speed_kmh: 200 }))).toBe(200);
  });
  it("finds the peak height from the highest sample", () => {
    expect(peakHeight(shot(0))).toBe(4);
  });
});

describe("checkMatch", () => {
  it("rejects a file that isn't a match", () => {
    expect(() => checkMatch(null)).toThrow("not a JSON object");
    expect(() => checkMatch({ schema_version: "9.9.9", rallies: [] })).toThrow("unsupported schema_version");
    expect(() => checkMatch({ schema_version: "0.1.0" })).toThrow("missing rallies");
  });
});

describe("formatClock", () => {
  it("shows minutes and seconds", () => {
    expect(formatClock(75.5)).toBe("1:15.50");
  });
});
