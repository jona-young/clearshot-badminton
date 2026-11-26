import { fileURLToPath } from "node:url";

import { defineConfig } from "vitest/config";

// Unit tests: small, fast checks of plain functions and content. Browser tests live in e2e/
// and run with Playwright instead.
export default defineConfig({
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
  },
});
