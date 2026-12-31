// Draws public/social.png (1200 x 630) from the built site. Run after a build: node scripts/make-social-card.mjs
import { chromium } from "@playwright/test";
import { spawn } from "node:child_process";
const server = spawn(process.execPath, ["node_modules/astro/bin/astro.mjs", "preview", "--port", "4323"], { stdio: "ignore" });
await new Promise((resolve) => setTimeout(resolve, 2500));
const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, colorScheme: "light" });
await page.goto("http://localhost:4323/deeptrace/");
await page.waitForSelector(".strip img");
await page.addStyleTag({ content: "nav[aria-label=Pages], .actions, .promise { display: none !important } .stage { padding-top: 1.4rem }" });
await page.keyboard.press("2");
await page.waitForTimeout(900);
await page.screenshot({ path: "public/social.png" });
await browser.close();
server.kill();
