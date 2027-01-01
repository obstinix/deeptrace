import { chromium } from "@playwright/test";

const address = process.argv[2] ?? "http://localhost:4321/deeptrace/";
const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 2, colorScheme: "light" });
await page.goto(address);
await page.locator("#game:not([data-waiting])").waitFor();
await page.addStyleTag({ content: ".pages, .bar .tools, .hero .go, .answer { display: none !important } :root { --bar: 64px !important } .hero h1 { font-size: 6.9cqi !important } .proof { --tall: 112px !important }" });
await page.waitForTimeout(900);
await page.screenshot({ path: "public/social.jpg", type: "jpeg", quality: 82, scale: "css" });
await browser.close();
