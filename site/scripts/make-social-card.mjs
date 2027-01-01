import { chromium } from "@playwright/test";

const address = process.argv[2] ?? "http://localhost:4321/deeptrace/";
const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, colorScheme: "light" });
await page.goto(address);
await page.getByRole("button", { name: "Examine this photo" }).click();
await page.locator(".result").waitFor({ timeout: 90_000 });
await page.addStyleTag({ content: ".pages, .bar .tools, .add, .trust, .result figcaption, .contact, .lenses { display: none !important } .print { --tall: 25rem !important }" });
await page.waitForTimeout(900);
await page.screenshot({ path: "public/social.png" });
await browser.close();
