import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const fixtures = join(import.meta.dirname, "..", "..", "tests", "fixtures");
const pages = ["./", "break-it/", "results/", "how-it-works/", "docs/", "docs/api/", "404.html"];

for (const colorScheme of ["light", "dark"] as const) {
  test(`every page fits and is accessible, ${colorScheme}`, async ({ browser, baseURL }) => {
    for (const width of [360, 390, 768, 1024, 1440, 1920]) {
      const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme, baseURL });
      const page = await context.newPage();
      for (const path of pages) {
        await page.goto(path);
        if (path === "./") await expect(page.locator(".strip img").first()).toBeVisible();
        const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
        expect(overflow, `${path} at ${width}`).toBeLessThanOrEqual(0);
        if (width === 390 || width === 1440) {
          const { violations } = await new AxeBuilder({ page }).analyze();
          expect(violations.map((v) => `${path} ${width}: ${v.id} ${v.nodes.map((n) => n.target).join(" ")}`)).toEqual([]);
        }
      }
      await context.close();
    }
  });
}

test("a visitor adds a photo and gets a result for every face", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator(".strip img")).toHaveCount(4);
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await expect(page.locator(".face")).toHaveCount(2, { timeout: 90_000 });
  await expect(page.locator(".face h2").first()).toHaveText(/Likely real|Inconclusive|Likely fake/);
  await expect(page.locator(".marks g")).toHaveCount(2);
  // The marks must lie exactly on the photo, whatever the shape of the window
  for (const [width, height] of [[1280, 720], [1700, 500], [390, 800]]) {
    await page.setViewportSize({ width, height });
    const [photo, marks] = [await page.locator(".photo").boundingBox(), await page.locator(".marks").boundingBox()];
    for (const side of ["x", "y", "width", "height"] as const) expect(Math.abs(photo![side] - marks![side]), `${side} at ${width}`).toBeLessThan(1);
  }
  await page.getByText("File facts").click();
  await expect(page.locator(".hash")).toHaveText(/^[0-9a-f]{64}$/);
});

test("a photo without a face, a broken file and a HEIC file are explained", async ({ page }) => {
  await page.goto("./");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_noface.jpg"));
  await expect(page.getByRole("heading", { name: "No face found" })).toBeVisible({ timeout: 90_000 });
  await page.setInputFiles("input[type=file]", { name: "broken.jpg", mimeType: "image/jpeg", buffer: Buffer.from("not a picture") });
  await expect(page.getByRole("alert")).toContainText("could not be read as a picture");
  await page.setInputFiles("input[type=file]", { name: "photo.heic", mimeType: "image/heic", buffer: Buffer.from("x") });
  await expect(page.getByRole("alert")).toContainText("Export it as JPEG");
});

for (const length of ["stated", "missing"]) test(`a video becomes a contact sheet, and a frame can go under the loupe, length ${length}`, async ({ page }) => {
  const video = readFileSync(join(fixtures, "two_faces.webm"));
  if (length === "missing") {
    // Recordings made in a browser do not state their length. Turn that field into an empty one.
    const at = video.indexOf(Buffer.from([0x44, 0x89, 0x88]));
    expect(at).toBeGreaterThan(0);
    video.set([0xec, 0x89], at);
  }
  await page.goto("./");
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
  await expect(page.locator(".face")).toHaveCount(2);
  await expect(page.locator(".marks g")).toHaveCount(2);
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/film-frame.png`, fullPage: true });
  await page.getByRole("button", { name: "clip.webm", exact: true }).click();
  await expect(page.locator(".film")).toBeVisible();
});

test("two pictures can be compared, by wiping and by difference", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator(".strip img")).toHaveCount(4);
  await page.getByRole("button", { name: "Compare with another picture" }).click();
  await expect(page.locator(".stage")).toBeHidden();
  const line = page.getByRole("slider", { name: /Wipe line/ });
  await line.focus();
  await page.keyboard.press("End");
  await expect(page.locator(".pair")).toHaveAttribute("style", /--line: 100%/);
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => `${v.id} ${v.nodes.map((n) => n.target).join(" ")}`)).toEqual([]);
  await page.getByRole("radio", { name: "Difference" }).check();
  // The pictures share their landscape, so most of it is dark and the changed part is not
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
  await page.goto("./");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await page.getByRole("button", { name: "Save notes as PDF" }).click({ timeout: 90_000 });
  await expect(page.locator("html")).toHaveAttribute("data-printed", "yes");
  await page.emulateMedia({ media: "print" });
  const notes = page.locator(".examination-notes");
  await expect(notes).toBeVisible();
  await expect(page.locator(".intro")).toBeHidden();
  await expect(notes).toContainText("not forensic certification");
  await expect(notes.locator("section")).toHaveCount(2);
  expect((await notes.innerText()).match(/[0-9a-f]{64}/g)).toHaveLength(2);
  if (process.env.SHOTS) await page.pdf({ path: `${process.env.SHOTS}/notes.pdf`, format: "A4", printBackground: true });
  await page.evaluate(() => dispatchEvent(new Event("afterprint")));
  await expect(notes).toHaveCount(0);
});

test("a broken video is explained", async ({ page }) => {
  await page.goto("./");
  await page.setInputFiles("input[type=file]", { name: "broken.mp4", mimeType: "video/mp4", buffer: Buffer.from("not a video") });
  await expect(page.locator(".film-error")).toContainText("could not be opened");
});

for (const file of ["**/models/*.onnx", "**/runtime/*.tflite"]) test(`a failed download can be tried again, ${file}`, async ({ page }) => {
  await page.route(file, (route) => route.abort());
  await page.goto("./");
  await page.setInputFiles("input[type=file]", join(fixtures, "group_2face.jpg"));
  await expect(page.getByRole("heading", { name: "This could not be examined" })).toBeVisible({ timeout: 60_000 });
  await page.unroute(file);
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.locator(".face")).toHaveCount(2, { timeout: 90_000 });
});

test("the loupe works with the keyboard and needs no model", async ({ page }) => {
  const models: string[] = [];
  page.on("request", (r) => { if (/\/(models|runtime)\//.test(r.url())) models.push(r.url()); });
  await page.goto("./");
  await expect(page.locator(".strip img").first()).toBeVisible();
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
  await page.getByRole("button", { name: "Use a drawn face" }).click();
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
