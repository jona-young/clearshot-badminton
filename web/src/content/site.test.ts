import { existsSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { clubTiers, footerLinks, nav, playerTiers } from "./site";

// Catches a menu or footer link that points at a page that doesn't exist.
describe("site links", () => {
  const app = join(__dirname, "..", "app", "(site)");
  for (const { href } of [...nav, ...footerLinks]) {
    it(`${href} has a page`, () => {
      expect(existsSync(join(app, href, "page.tsx"))).toBe(true);
    });
  }
});

describe("pricing", () => {
  it("every plan has a price and video hours", () => {
    for (const t of [...playerTiers, ...clubTiers]) {
      expect(t.price, t.name).toMatch(/^\$/);
      expect(t.videoHours, t.name).not.toBe("");
    }
  });
});
