import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const fixtures = join(import.meta.dirname, "..", "..", "tests", "fixtures");
const guides = ["", "quick-start/", "browser/", "authentication/", "limits/", "errors/", "photos/", "group-photos/", "video-jobs/", "explanations/", "webhooks/", "models/", "self-hosting/", "environment/", "troubleshooting/"];
const reference = ["", "examine/", "video-jobs/", "explain/", "webhooks/", "models/", "keys/", "system/"];
const pages = ["./", "examine/", "break-it/", "results/", "how-it-works/", ...guides.map((p) => `docs/${p}`), ...reference.map((p) => `docs/api/${p}`), "404.html"];

for (const colorScheme of ["light", "dark"] as const) {
  test(`every page fits and is accessible, ${colorScheme}`, async ({ browser, baseURL }) => {
    for (const width of [360, 768, 1280, 1440, 1920]) {
      const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme, baseURL, reducedMotion: "reduce" });
      const page = await context.newPage();
      for (const path of pages) {
        await page.goto(path);
        if (path === "./") await expect(page.locator(".contact img").first()).toBeVisible();
        const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
        expect(overflow, `${path} at ${width}`).toBeLessThanOrEqual(0);
        if (width === 360 || width === 1440) {
          const { violations } = await new AxeBuilder({ page }).analyze();
          expect(violations.map((v) => `${path} ${width}: ${v.id} ${v.nodes.map((n) => n.target).join(" ")}`)).toEqual([]);
        }
      }
      await context.close();
    }
  });
}

test("a visitor adds a photo and gets a result for every face", async ({ page }) => {
  await page.goto("examine/");
  await expect(page.locator(".contact img").first()).toBeVisible();
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await expect(page.locator(".result")).toHaveCount(2, { timeout: 90_000 });
  await expect(page.locator(".result h2").first()).toHaveText(/No StyleGAN traces|Inconclusive|Likely fake/);
  await expect(page.locator(".marks g")).toHaveCount(2);
  for (const [width, height] of [[1280, 720], [1700, 500], [390, 800]]) {
    await page.setViewportSize({ width, height });
    const [photo, marks] = [await page.locator(".photo").boundingBox(), await page.locator(".marks").boundingBox()];
    for (const side of ["x", "y", "width", "height"] as const) expect(Math.abs(photo![side] - marks![side]), `${side} at ${width}`).toBeLessThan(1);
  }
  await page.getByText("File facts").click();
  await expect(page.locator(".hash")).toHaveText(/^[0-9a-f]{64}$/);
});

test("a photo without a face, a broken file and a HEIC file are explained", async ({ page }) => {
  await page.goto("examine/");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_noface.jpg"));
  await expect(page.getByRole("heading", { name: "No face found" })).toBeVisible({ timeout: 90_000 });
  await page.setInputFiles("input[type=file]", { name: "broken.jpg", mimeType: "image/jpeg", buffer: Buffer.from("not a picture") });
  await expect(page.getByRole("alert")).toContainText("could not be read as a picture");
  await page.setInputFiles("input[type=file]", { name: "photo.heic", mimeType: "image/heic", buffer: Buffer.from("x") });
  await expect(page.getByRole("alert")).toContainText("Export it as JPEG");
});

for (const length of ["stated", "missing"]) test(`a video becomes a contact sheet, and a frame can go under the loupe, length ${length}`, async ({ page, browserName }) => {
  test.skip(browserName === "webkit" && process.platform === "linux", "WebKit on Linux hands out no video frames");
  const video = readFileSync(join(fixtures, "two_faces.webm"));
  if (length === "missing") {
    const at = video.indexOf(Buffer.from([0x44, 0x89, 0x88]));
    expect(at).toBeGreaterThan(0);
    video.set([0xec, 0x89], at);
  }
  await page.goto("examine/");
  await page.setInputFiles("input[type=file]", { name: "clip.webm", mimeType: "video/webm", buffer: video });
  await expect(page.locator(".status")).toHaveText(/with a face/, { timeout: 90_000 });
  const frames = page.locator(".sheet li");
  await expect(frames).toHaveCount(6);
  await expect(page.locator(".timeline .bar")).toHaveCount(await frames.count());
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => `${v.id} ${v.nodes.map((n) => n.target).join(" ")}`)).toEqual([]);
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/film.png`, fullPage: true });
  await frames.nth(1).getByRole("button").click();
  await expect(page.locator(".film")).toBeHidden();
  await expect(page.locator(".result")).toHaveCount(2);
  await expect(page.locator(".marks g")).toHaveCount(2);
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/film-frame.png`, fullPage: true });
  await page.getByRole("button", { name: "clip.webm", exact: true }).click();
  await expect(page.locator(".film")).toBeVisible();
});

test("two pictures can be compared, by wiping and by difference", async ({ page }) => {
  await page.goto("examine/");
  await page.getByRole("button", { name: /Pasted/ }).click();
  await page.getByRole("button", { name: "Compare with another picture" }).click();
  await expect(page.locator(".stage")).toBeHidden();
  const line = page.getByRole("slider", { name: /Wipe line/ });
  await line.focus();
  await page.keyboard.press("End");
  await expect(page.locator(".pair")).toHaveAttribute("style", /--line: 100%/);
  await page.getByRole("combobox").last().selectOption({ label: "Retouched" });
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => `${v.id} ${v.nodes.map((n) => n.target).join(" ")}`)).toEqual([]);
  await page.getByRole("radio", { name: "Difference" }).check();
  const shares = await page.locator(".pair canvas").last().evaluate((canvas: HTMLCanvasElement) => {
    const { data } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
    let bright = 0;
    for (let i = 0; i < data.length; i += 4) bright += Number(data[i] + data[i + 1] + data[i + 2] > 60);
    return bright / (data.length / 4);
  });
  expect(shares).toBeGreaterThan(0.001);
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/compare.png` });
  await page.getByRole("button", { name: "Back to the loupe" }).click();
  await expect(page.locator(".stage")).toBeVisible();
});

test("the examination notes print with the scores, the hashes and the warning", async ({ page }) => {
  await page.addInitScript(() => { window.print = () => { document.documentElement.dataset.printed = "yes"; }; });
  await page.goto("examine/");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await page.getByRole("button", { name: "Save notes as PDF" }).click({ timeout: 90_000 });
  await expect(page.locator("html")).toHaveAttribute("data-printed", "yes");
  await page.emulateMedia({ media: "print" });
  const notes = page.locator(".examination-notes");
  await expect(notes).toBeVisible();
  await expect(page.locator("header.bar")).toBeHidden();
  await expect(notes).toContainText("not forensic certification");
  await expect(notes.locator("section")).toHaveCount(2);
  expect((await notes.innerText()).match(/[0-9a-f]{64}/g)).toHaveLength(2);
  if (process.env.SHOTS) await page.pdf({ path: `${process.env.SHOTS}/notes.pdf`, format: "A4", printBackground: true });
  await page.evaluate(() => dispatchEvent(new Event("afterprint")));
  await expect(notes).toHaveCount(0);
});

test("a broken video is explained", async ({ page }) => {
  await page.goto("examine/");
  await page.setInputFiles("input[type=file]", { name: "broken.mp4", mimeType: "video/mp4", buffer: Buffer.from("not a video") });
  await expect(page.locator(".film-error")).toContainText("could not be opened");
});

for (const file of ["**/models/efficientnet*.onnx", "**/models/blaze_face*.onnx"]) test(`a failed download can be tried again, ${file}`, async ({ page }) => {
  await page.route(file, (route) => route.abort());
  await page.goto("examine/");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await expect(page.getByRole("heading", { name: "This could not be examined" })).toBeVisible({ timeout: 60_000 });
  await page.unroute(file);
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.locator(".result")).toHaveCount(2, { timeout: 90_000 });
});

test("the loupe works with the keyboard and needs no model", async ({ page }) => {
  const models: string[] = [];
  page.on("request", (r) => { if (/\/models\//.test(r.url())) models.push(r.url()); });
  await page.goto("examine/");
  await expect(page.locator(".contact img").first()).toBeVisible();
  const glass = page.locator(".glass");
  await expect(glass).toHaveAttribute("style", /translate/);
  const before = await glass.getAttribute("style");
  await page.locator(".print").focus();
  await page.keyboard.press("Shift+ArrowLeft");
  await page.waitForTimeout(600);
  expect(await glass.getAttribute("style")).not.toBe(before);
  await page.keyboard.press("3");
  await expect(page.getByRole("radio", { name: /Frequency/ })).toBeChecked();
  expect(models).toEqual([]);
});

test("breaking the detector draws a curve, finds the worst case and exports it", async ({ page }) => {
  await page.goto("break-it/");
  await page.getByRole("button", { name: "Use the StyleGAN sample" }).click();
  await expect(page.locator(".lab circle")).toHaveCount(10, { timeout: 90_000 });
  const first = await page.locator(".lab figcaption b").innerText();
  await page.locator(".strength input").fill("9");
  await expect(page.locator(".lab figcaption b")).not.toHaveText(first);
  await page.getByRole("button", { name: "Find the worst case" }).click();
  await expect(page.locator(".worst")).toHaveText(/smallest change|Nothing on this page/, { timeout: 90_000 });
  const [csv] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Save as CSV" }).click()]);
  const text = readFileSync(await csv.path(), "utf-8").trim().split("\n");
  expect(text[0]).toBe("damage,level,score,outcome");
  expect(text).toHaveLength(71);
  const [png] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "PNG" }).click()]);
  expect(readFileSync(await png.path()).subarray(1, 4).toString()).toBe("PNG");
});

test("the samples say what the notes promise", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator(".contact img").first()).toBeVisible();
  for (const [name, answer] of [["StyleGAN face", "Likely fake"], ["Diffusion face", "No StyleGAN traces"], ["Real photo", "No StyleGAN traces"], ["Missed face", "No StyleGAN traces"]]) {
    await page.locator(".contact").getByRole("button", { name: new RegExp(`^${name}`) }).click();
    await expect(page.locator(".result h2")).toHaveText(answer, { timeout: 90_000 });
    await expect(page.locator(".trust")).toContainText("does not mean that a picture is real");
  }
});

test("a photo never leaves the device", async ({ page, baseURL }) => {
  const sent: string[] = [];
  page.on("request", (r) => {
    if (r.method() !== "GET" || r.postData() || !/^(blob|data):/.test(r.url()) && !r.url().startsWith(new URL(baseURL!).origin)) sent.push(`${r.method()} ${r.url()}`);
  });
  page.on("websocket", (socket) => sent.push(socket.url()));
  await page.goto("examine/");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await expect(page.locator(".result")).toHaveCount(2, { timeout: 90_000 });
  await page.getByText("File facts").click();
  await page.goto("break-it/");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await expect(page.locator(".lab circle")).toHaveCount(10, { timeout: 90_000 });
  expect(sent).toEqual([]);
});

test("search finds guides and endpoints, by keyboard", async ({ page }) => {
  await page.goto("./");
  await page.keyboard.press("Control+k");
  const input = page.getByRole("combobox", { name: /Search/ });
  await expect(input).toBeFocused();
  await input.fill("revoke key");
  await expect(page.getByRole("option").first()).toContainText("Revoke a key");
  const { violations } = await new AxeBuilder({ page }).include("#search").analyze();
  expect(violations.map((v) => v.id)).toEqual([]);
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/docs\/api\/keys\/#delete-keys-key-id$/);
  await expect(page.locator("#delete-keys-key-id")).toBeInViewport();
  await page.keyboard.press("Control+k");
  await input.fill("signature");
  await expect(page.getByRole("option").first()).toContainText(/signature/i);
  await input.fill("zzzz");
  await expect(page.locator("#search-status")).toContainText("Nothing found");
  await page.keyboard.press("Escape");
  await expect(page.locator("#search")).toBeHidden();
});

test("the theme switch is remembered", async ({ browser, baseURL }) => {
  const context = await browser.newContext({ colorScheme: "light", baseURL });
  const page = await context.newPage();
  await page.goto("./");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await page.getByRole("button", { name: "Switch between light and dark" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.goto("docs/");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await context.close();
});

test("on a phone the side panel is a drawer that keeps the focus", async ({ browser, baseURL }) => {
  const context = await browser.newContext({ viewport: { width: 390, height: 800 }, hasTouch: true, baseURL });
  const page = await context.newPage();
  await page.goto("docs/webhooks/");
  const side = page.locator("#side");
  const opener = page.getByRole("button", { name: "All pages" });
  await expect(side).toBeHidden();
  await opener.click();
  await expect(side).toBeVisible();
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => `${v.id} ${v.nodes.map((n) => n.target).join(" ")}`)).toEqual([]);
  for (let i = 0; i < 40; i++) {
    await page.keyboard.press("Tab");
    expect(await page.evaluate(() => document.getElementById("side")!.contains(document.activeElement))).toBe(true);
  }
  await page.keyboard.press("Escape");
  await expect(side).toBeHidden();
  await expect(opener).toBeFocused();
  await opener.click();
  await page.mouse.click(380, 400);
  await expect(side).toBeHidden();
  await context.close();
});

test("the markers follow the reader, and the pencil comes and goes", async ({ page }) => {
  await page.goto("docs/api/examine/");
  const current = page.locator("#side a[aria-current='true']");
  await expect(current).toContainText("Examine a photo");
  await page.locator("#post-predict-video").scrollIntoViewIfNeeded();
  await page.evaluate(() => document.getElementById("post-predict-video")!.scrollIntoView());
  await expect(current).toContainText("Submit a video job");
  await page.evaluate(() => scrollTo(0, 0));
  const address = page.locator("#post-predict-image .address [data-pencil]");
  await address.hover();
  await expect(address.locator(".pencil-layer path")).toHaveCount(1);
  await page.mouse.move(5, 5);
  await expect(address.locator(".pencil-layer")).toHaveCount(0);
});

test("the signature tester accepts a real signature and refuses a changed one", async ({ page }) => {
  await page.goto("docs/webhooks/");
  const check = page.getByRole("button", { name: "Check the signature" });
  await check.scrollIntoViewIfNeeded();
  await check.click();
  await expect(page.locator(".tester-good")).toContainText("The signature fits");
  const body = page.getByLabel("Payload, the raw body");
  await body.fill(`${await body.inputValue()} `);
  await check.click();
  await expect(page.locator(".console-problem")).toContainText("does not fit");
});

test("the request console sends a real request and explains a server it cannot reach", async ({ page }) => {
  const seen: { key?: string; url: string }[] = [];
  await page.route("http://localhost:8000/**", async (route) => {
    const request = route.request();
    if (request.method() === "OPTIONS") return route.fulfill({ status: 204, headers: { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*" } });
    seen.push({ key: request.headers()["x-api-key"], url: request.url() });
    return route.fulfill({ status: 200, contentType: "application/json", headers: { "Access-Control-Allow-Origin": "*", "Access-Control-Expose-Headers": "X-RateLimit-Minute-Used", "X-RateLimit-Minute-Used": "3" }, body: '{"jobs": []}' });
  });
  await page.goto("docs/api/video-jobs/");
  const section = page.locator("#get-jobs");
  const opener = section.getByRole("button", { name: "Send a request to your server" });
  await opener.scrollIntoViewIfNeeded();
  await opener.click();
  await section.getByLabel(/^Key/).fill("dt_secret");
  await section.getByLabel("limit").fill("5");
  await section.getByRole("button", { name: "Send", exact: true }).click();
  await expect(section.locator(".console-answer")).toContainText('"jobs": []');
  await expect(section.locator(".console-answer")).toContainText("200");
  expect(seen).toEqual([{ key: "dt_secret", url: "http://localhost:8000/api/jobs?limit=5" }]);
  expect(await page.evaluate(() => JSON.stringify([{ ...localStorage }, { ...sessionStorage }, location.href]))).not.toContain("dt_secret");
  await page.unroute("http://localhost:8000/**");
  await page.route("http://localhost:8000/**", (route) => route.abort());
  await section.getByRole("button", { name: "Send", exact: true }).click();
  await expect(section.locator(".console-problem")).toContainText("CORS_ORIGINS=http://localhost:4321");
});

test("every link, picture and anchor on the site leads somewhere", async ({ page, request }) => {
  const checked = new Map<string, string>();
  const broken: string[] = [];
  for (const path of pages) {
    await page.goto(path);
    const found = await page.evaluate(() => [...document.querySelectorAll<HTMLAnchorElement>("a[href]")].map((a) => a.href).concat([...document.images].map((i) => i.src)));
    for (const link of new Set(found)) {
      const url = new URL(link);
      if (url.origin !== new URL(page.url()).origin) continue;
      const address = url.origin + url.pathname;
      if (!checked.has(address)) {
        const answer = await request.get(address);
        checked.set(address, answer.ok() ? ((answer.headers()["content-type"] ?? "").includes("html") ? await answer.text() : "file") : "");
      }
      const text = checked.get(address)!;
      if (!text) broken.push(`${path}: ${link}`);
      else if (url.hash && !text.includes(`id="${decodeURIComponent(url.hash.slice(1))}"`)) broken.push(`${path}: ${link} has no such anchor`);
    }
  }
  expect(broken).toEqual([]);
});

test("no page logs an error", async ({ page }) => {
  const problems: string[] = [];
  page.on("console", (message) => { if (message.type() === "error" && !message.text().includes("document being hidden")) problems.push(`${page.url()}: ${message.text()}`); });
  page.on("pageerror", (error) => problems.push(`${page.url()}: ${error}`));
  for (const path of pages) {
    await page.goto(path);
    await page.evaluate(() => scrollTo(0, document.documentElement.scrollHeight));
    await page.waitForTimeout(150);
  }
  expect(problems).toEqual([]);
});

test("a click that comes before the page's code is carried out later", async ({ page }) => {
  await page.route(/_astro\/.*\.js/, async (route) => {
    await new Promise((done) => setTimeout(done, 1500));
    await route.continue();
  });
  await page.goto("./", { waitUntil: "commit" });
  const button = page.getByRole("button", { name: "Examine this photo" });
  await button.click();
  await expect(page.locator("astro-island[ssr]").first()).toBeAttached();
  await expect(page.getByRole("heading", { name: "Likely fake", exact: true })).toBeVisible({ timeout: 90_000 });
});
