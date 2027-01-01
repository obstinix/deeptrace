import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const photo = readFileSync(join(import.meta.dirname, "..", "..", "tests", "fixtures", "group_2face.jpg")).toString("base64");
const check = JSON.parse(readFileSync(join(import.meta.dirname, "..", "..", "reports", "check24.json"), "utf-8"));
const caught = check.pictures.filter((p: any) => p.kind !== "real" && p.website.outcome === "likely_fake").length;

const face = (page: Page, number: number) => page.locator(".proof button").nth(number - 1);
const count = (page: Page) => page.locator(".count");
const verdict = (page: Page) => page.locator(".verdict");
const ready = (page: Page) => expect(page.locator("#game:not([data-waiting])")).toBeVisible();
const reveal = async (page: Page) => {
  await page.getByRole("button", { name: "Show me" }).click();
  await expect(verdict(page)).toContainText("DeepTrace found", { timeout: 10_000 });
};
const labels = (page: Page) => page.locator(".proof .label").allTextContents();
const bring = (page: Page, type: "drop" | "paste", onto: string) => page.evaluate(({ base64, type, onto }) => {
  const data = new DataTransfer();
  data.items.add(new File([Uint8Array.from(atob(base64), (c) => c.charCodeAt(0))], "brought.jpg", { type: "image/jpeg" }));
  const event = type === "drop" ? new DragEvent("drop", { dataTransfer: data, bubbles: true, cancelable: true }) : new ClipboardEvent("paste", { bubbles: true, cancelable: true });
  if (type === "paste") Object.defineProperty(event, "clipboardData", { value: data });
  document.querySelector(onto)!.dispatchEvent(event);
}, { base64: photo, type, onto });

test("the first screen holds the headline, the buttons and the whole sheet", async ({ page }) => {
  for (const [width, height] of [[1440, 900], [1280, 720], [1920, 1080]]) {
    await page.setViewportSize({ width, height });
    await page.goto("./");
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Half of these people do not exist.");
    await expect(page.getByRole("link", { name: "Examine your own photo" })).toBeInViewport({ ratio: 1 });
    await expect(page.locator(".proof")).toBeInViewport({ ratio: 1 });
  }
});

test("a face is circled, the circle lifts off, and the count follows", async ({ page }) => {
  await page.goto("./");
  await ready(page);
  await expect(count(page)).toHaveText("Nothing circled yet");
  await face(page, 3).click();
  await expect(face(page, 3)).toHaveAttribute("aria-pressed", "true");
  await expect(face(page, 3).locator(".pencil-layer")).toHaveCount(1);
  await expect(count(page)).toHaveText("1 circled");
  await face(page, 8).click();
  await expect(count(page)).toHaveText("2 circled");
  await face(page, 3).click();
  await expect(face(page, 3)).toHaveAttribute("aria-pressed", "false");
  await expect(face(page, 3).locator(".pencil-layer")).toHaveCount(0);
  await expect(count(page)).toHaveText("1 circled");
  expect(await page.evaluate(() => localStorage.length + sessionStorage.length + document.cookie.length)).toBe(0);
});

test("the page does not give the answers away", async ({ page }) => {
  const files: string[] = [];
  page.on("request", (request) => { if (request.resourceType() === "image") files.push(request.url()); });
  await page.goto("./");
  await ready(page);
  await face(page, 2).hover();
  await expect(page.locator(".lens")).toBeVisible();
  const words = await page.locator(".hero").evaluate((hero) => [hero, ...hero.querySelectorAll("*")].flatMap((part) => Array.from(part.attributes, ({ name, value }) => `${name}=${value}`)));
  expect(words.filter((word) => /real|stylegan|diffusion|fake/i.test(word))).toEqual([]);
  expect(await page.locator(".proof img").evaluateAll((images) => images.map((image) => (image as HTMLImageElement).alt))).toEqual(Array.from({ length: 24 }, (_, i) => `Face ${i + 1}`));
  expect((await labels(page)).join("")).toBe("");
  expect(files.filter((file) => /\/check\//.test(file))).toEqual([]);
  expect(files.some((file) => /\/sheet\/\d\d\.jpg$/.test(file))).toBe(true);
});

test("the reveal breaks up the invented faces, keeps the circles and tells the score", async ({ page }) => {
  await page.goto("./");
  await ready(page);
  const below = await page.locator("#follow").evaluate((part) => part.getBoundingClientRect().top + scrollY);
  await reveal(page);
  await expect(verdict(page)).toContainText(`You circled nobody. DeepTrace found ${caught} of 12`);
  const kinds = await labels(page);
  expect(kinds.filter((kind) => kind === "Real")).toHaveLength(12);
  expect(kinds.filter((kind) => kind === "StyleGAN")).toHaveLength(6);
  expect(kinds.filter((kind) => kind === "Stable Diffusion")).toHaveLength(6);
  await expect(page.locator(".proof .face canvas")).toHaveCount(12);
  await expect(page.locator(".proof .corner")).toHaveCount(caught);
  for (const scheme of ["light", "dark"]) {
    await page.evaluate((theme) => { document.documentElement.dataset.theme = theme; }, scheme);
    await page.waitForTimeout(400);
    const { violations } = await new AxeBuilder({ page }).include(".hero").analyze();
    expect(violations.map((v) => `${scheme} ${v.id} ${v.nodes.map((n) => n.target).join(" ")}`)).toEqual([]);
  }

  const invented = kinds.map((kind, i) => (kind === "Real" ? 0 : i + 1)).filter(Boolean);
  const real = kinds.map((kind, i) => (kind === "Real" ? i + 1 : 0)).filter(Boolean);
  const again = async () => {
    await page.getByRole("button", { name: "Start again" }).click();
    await expect(count(page)).toHaveText("Nothing circled yet");
    await expect(page.locator(".proof .pencil-layer, .proof .corner, .proof .face canvas")).toHaveCount(0);
    expect((await labels(page)).join("")).toBe("");
  };
  for (const [guesses, words] of [
    [invented, "You found all 12 and circled no real people. A perfect score."],
    [[...invented, ...real], "You circled everyone: all 12 fakes, and all 12 real people too."],
    [[...invented.slice(0, 7), ...real.slice(0, 2)], "You found 7 of 12 and circled 2 real people."],
    [[invented[0], real[0]], "You found 1 of 12 and circled 1 real person."],
    [real.slice(0, 3), "You found none of the 12 and circled 3 real people."],
  ] as [number[], string][]) {
    await again();
    for (const number of guesses) await face(page, number).click();
    await expect(count(page)).toHaveText(`${guesses.length} circled`);
    await reveal(page);
    await expect(verdict(page)).toContainText(words);
    await expect(page.locator(".proof .pencil-layer")).toHaveCount(guesses.length);
  }
  expect(await page.locator("#follow").evaluate((part) => part.getBoundingClientRect().top + scrollY)).toBe(below);

  const first = face(page, invented[0]).locator("canvas");
  const painted = () => first.evaluate((canvas: HTMLCanvasElement) => canvas.getContext("2d")!.getImageData(canvas.width >> 1, canvas.height >> 1, 1, 1).data[3]);
  await page.mouse.move(2, 2);
  await expect.poll(painted).toBe(255);
  await face(page, invented[0]).hover();
  await expect.poll(painted).toBe(0);
  await page.mouse.move(2, 2);
  await expect.poll(painted).toBe(255);
});

test("the sheet works with the keyboard alone", async ({ page }) => {
  await page.goto("./");
  await ready(page);
  await page.getByRole("link", { name: "Read the docs" }).focus();
  await page.keyboard.press(test.info().project.name === "webkit" && process.platform === "darwin" ? "Alt+Tab" : "Tab");
  await expect(face(page, 1)).toBeFocused();
  await page.keyboard.press("ArrowRight");
  await expect(face(page, 2)).toBeFocused();
  await page.keyboard.press("ArrowDown");
  await expect(face(page, 10)).toBeFocused();
  await page.keyboard.press("Enter");
  await page.keyboard.press("End");
  await page.keyboard.press("Space");
  await expect(face(page, 24)).toHaveAttribute("aria-pressed", "true");
  await expect(count(page)).toHaveText("2 circled");
  await page.getByRole("button", { name: "Show me" }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("status").filter({ hasText: "DeepTrace found" })).toBeVisible({ timeout: 10_000 });
  await expect(page.getByRole("button", { name: "Start again" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Show me" })).toBeFocused();
});

test("with reduced motion the answers come at once and the steps stand still", async ({ browser, baseURL }) => {
  const context = await browser.newContext({ reducedMotion: "reduce", baseURL, viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  await page.goto("./");
  await ready(page);
  await face(page, 1).click();
  await page.getByRole("button", { name: "Show me" }).click();
  await expect(verdict(page)).toContainText("DeepTrace found", { timeout: 600 });
  await expect(page.locator("#follow .still").first()).toBeVisible();
  await expect(page.locator("#follow .still")).toHaveCount(4);
  await expect(page.locator("#follow canvas")).toBeHidden();
  await context.close();
});

test("on a touch screen a tap circles, without a loupe", async ({ browser, baseURL, browserName }) => {
  const context = await browser.newContext({ hasTouch: true, isMobile: browserName !== "firefox", viewport: { width: 390, height: 800 }, baseURL });
  const page = await context.newPage();
  await page.goto("./");
  await ready(page);
  await face(page, 2).tap();
  await expect(count(page)).toHaveText("1 circled");
  await expect(page.locator(".lens")).toBeHidden();
  await reveal(page);
  const broken = (await labels(page)).findIndex((kind) => kind !== "Real") + 1;
  const painted = () => face(page, broken).locator("canvas").evaluate((canvas: HTMLCanvasElement) => canvas.getContext("2d")!.getImageData(canvas.width >> 1, canvas.height >> 1, 1, 1).data[3]);
  await expect.poll(painted).toBe(255);
  await face(page, broken).tap();
  await expect.poll(painted).toBe(0);
  await page.locator("#ways").scrollIntoViewIfNeeded();
  await page.getByRole("button", { name: "Frequency", exact: true }).tap();
  await expect(page.locator("#ways-meaning")).toContainText("Repeating patterns");
  await context.close();
});

test("without JavaScript the headline, the links and the sheet are there", async ({ browser, baseURL }) => {
  const context = await browser.newContext({ javaScriptEnabled: false, baseURL });
  const page = await context.newPage();
  await page.goto("./");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByRole("link", { name: "Read the docs" })).toBeVisible();
  await expect(page.locator(".proof img")).toHaveCount(24);
  await expect(page.locator(".proof img").last()).toBeVisible();
  await expect(page.locator("#follow .still").first()).toBeVisible();
  await context.close();
});

for (const type of ["drop", "paste"] as const) test(`a photo from a ${type} over the sheet is examined, and the page goes to the tool`, async ({ page }) => {
  await page.goto("./");
  await page.waitForFunction(() => window.handover === null);
  await bring(page, type, ".proof");
  await expect(page.locator(".result")).toHaveCount(2, { timeout: 90_000 });
  await expect(page.getByRole("heading", { name: "Look closely at a photo" })).toBeInViewport();
});

test("clicks and a dropped photo that come before the page's code are carried out later", async ({ page }) => {
  await page.route(/_astro\/.*\.js/, async (route) => {
    await new Promise((done) => setTimeout(done, 1500));
    await route.continue();
  });
  await page.goto("./", { waitUntil: "commit" });
  await face(page, 1).click();
  await face(page, 2).click();
  await expect(page.locator("#game[data-waiting]")).toBeAttached();
  await bring(page, "drop", ".proof");
  await expect(count(page)).toHaveText("2 circled", { timeout: 20_000 });
  await expect(page.locator(".result")).toHaveCount(2, { timeout: 90_000 });
});

test("one face is followed down the page and back up", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("./");
  const at = async (step: number) => {
    await page.evaluate((i) => document.querySelectorAll("#follow li")[i].scrollIntoView({ behavior: "instant", block: "center" }), step);
    await expect(page.locator("#follow li").nth(step)).toHaveAttribute("data-now", "");
    await page.waitForTimeout(900);
    return page.locator("#follow canvas").evaluate((canvas: HTMLCanvasElement) => {
      const { data } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
      let colour = 0;
      for (let i = 0; i < data.length; i += 4) colour += Math.abs(data[i] - data[i + 2]);
      return Math.round(colour / (data.length / 4));
    });
  };
  const down = [await at(0), await at(1), await at(2), await at(3)];
  expect(down[2]).toBeLessThan(down[1] / 4);
  expect(down[3]).toBeGreaterThan(down[2]);
  await expect(page.locator("#follow .answer-word")).toHaveCSS("opacity", "1");
  await expect(page.locator("#follow .answer-word")).toHaveText("Likely fake");
  expect(Math.abs((await at(1)) - down[1])).toBeLessThanOrEqual(1);
  expect(Math.abs((await at(0)) - down[0])).toBeLessThanOrEqual(1);
  await expect(page.locator("#follow .outcome")).toHaveCSS("opacity", "0");
});

test("the strips open without moving the face, and hand their lens to the tool", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("./");
  await expect(page.locator("#ways:not([data-waiting])")).toBeAttached();
  const portrait = page.locator("#ways .portrait");
  await portrait.scrollIntoViewIfNeeded();
  const places = () => page.locator("#ways img").evaluateAll((images) => images.map((image) => { const { left, width } = image.getBoundingClientRect(); return [left, width]; }));
  const before = await places();
  const box = (await portrait.boundingBox())!;
  for (const [i, name, words] of [[0, "Pixels", "nothing smoothed over"], [1, "Noise", "fine grain"], [2, "Frequency", "bright dots"], [3, "JPEG error", "saved again"], [4, "Model", "signs of a fake"]] as const) {
    const from = await page.locator("#ways .strips").evaluate((strips: HTMLElement, at) => parseFloat(strips.style.getPropertyValue(`--at-${at}`)) / 100, i);
    await page.mouse.move(box.x + box.width * (from + 0.05), box.y + 100);
    await expect(page.getByRole("button", { name, exact: true })).toHaveAttribute("aria-expanded", "true");
    await expect(page.locator("#ways-meaning p:not([hidden])")).toContainText(words);
    expect(await places()).toEqual(before);
    await page.mouse.move(box.x - 30, box.y + 100);
    await page.waitForTimeout(450);
    await page.getByRole("button", { name: i === 4 ? "Pixels" : "Model", exact: true }).click();
    await page.mouse.move(2, 400);
  }
  await page.getByRole("button", { name: "Noise", exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Noise", exact: true })).toHaveAttribute("aria-expanded", "true");
  await page.getByRole("link", { name: "Try them on your own photo" }).click();
  await expect(page.getByRole("radio", { name: /Noise/ })).toBeChecked();
  await expect(page.getByRole("heading", { name: "Look closely at a photo" })).toBeInViewport();
});

test("the video starts from its button", async ({ page, browserName }) => {
  await page.goto("./");
  const button = page.getByRole("button", { name: "Play the video" });
  await button.scrollIntoViewIfNeeded();
  await button.click();
  await expect(button).toBeHidden();
  await expect(page.locator("#film video")).toHaveJSProperty("controls", true);
  if (browserName === "chromium") await expect.poll(() => page.locator("#film video").evaluate((video: HTMLVideoElement) => video.currentTime)).toBeGreaterThan(0);
});
