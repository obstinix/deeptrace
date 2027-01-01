import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "e2e",
  timeout: 120_000,
  workers: 1,
  reporter: "line",
  use: { baseURL: "http://localhost:4321/deeptrace/" },
  webServer: { command: "npx astro preview --port 4321", url: "http://localhost:4321/deeptrace/", reuseExistingServer: true },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"], channel: "chrome" } },
    { name: "edge", use: { ...devices["Desktop Edge"], channel: "msedge" }, testMatch: /engine/ },
    {
      name: "firefox",
      use: { ...devices["Desktop Firefox"], launchOptions: { firefoxUserPrefs: { "webgl.force-enabled": true, "gfx.webrender.software": true } } },
      grepInvert: /sends a real request|print with the scores/,
    },
    { name: "webkit", use: devices["Desktop Safari"], grepInvert: /sends a real request|print with the scores/ },
  ],
});
