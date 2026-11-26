import { defineConfig, devices } from "@playwright/test";

// Browser tests: build the site, start it, and click through it in a real browser.
// Run with `pnpm test:e2e`. Unit tests (Vitest) are `pnpm test`.
const PORT = 3123;

export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  reporter: "list",
  use: { baseURL: `http://localhost:${PORT}` },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] } },
    { name: "phone", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: `pnpm build && pnpm start -p ${PORT}`,
    url: `http://localhost:${PORT}`,
    // Always start a fresh build: reusing a server left running would test old code.
    reuseExistingServer: false,
    timeout: 180_000,
  },
});
