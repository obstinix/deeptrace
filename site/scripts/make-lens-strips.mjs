import { chromium } from "@playwright/test";
import { mkdir, readFile } from "node:fs/promises";
import sharp from "sharp";

const address = process.argv[2] ?? "http://localhost:4321/deeptrace/";
const source = process.argv[3] ?? "public/samples/stylegan.jpg";
const folder = process.argv[4] ?? "public/lenses";
const SIDE = 960;
const WIDE = { left: 90, top: 288, width: 704, height: 504 };
const TALL = { left: 64, top: 64, width: 704, height: 832 };

const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage();
await page.goto(`${address}examine/`);
await page.waitForFunction(() => "deeptrace" in window);
const root = new URL(address).pathname;
await page.evaluate((from) => Promise.all(["lenses", "loupe", "exhibit"].map((name) => import(`${from}src/lib/${name}.ts`))), root).catch(() => page.waitForLoadState());
await page.waitForFunction(() => "deeptrace" in window);
const pictures = await page.evaluate(async ({ base64, root, side, regions }) => {
  const [{ LENSES, errorLevel, spectrum, SPECTRUM_SIZE }, { Loupe }, { heatCanvas, toCanvas }] = await Promise.all(["lenses", "loupe", "exhibit"].map((name) => import(`${root}src/lib/${name}.ts`)));
  const original = await toCanvas(new Blob([Uint8Array.from(atob(base64), (c) => c.charCodeAt(0))], { type: "image/jpeg" }));
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = side;
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  pen.imageSmoothingQuality = "high";
  pen.drawImage(original, 0, 0, side, side);
  const photo = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  const engine = await window.deeptrace();
  await engine.load();
  const analysis = await engine.analyse(photo);
  const view = document.createElement("canvas");
  view.width = canvas.width;
  view.height = canvas.height;
  const loupe = new Loupe(view);
  loupe.setPhoto(canvas);
  loupe.setErrors(await errorLevel(canvas));
  loupe.setHeat(heatCanvas(canvas, analysis));
  const out = {};
  for (const { id } of LENSES) {
    for (const [shape, { left, top, width, height }] of Object.entries(regions)) {
      const flat = document.createElement("canvas");
      flat.width = width;
      flat.height = height;
      const context = flat.getContext("2d");
      if (id === "frequency") {
        const step = 64;
        for (let y = 0; y < height; y += step) {
          for (let x = 0; x < width; x += step) {
            const tile = document.createElement("canvas");
            tile.width = tile.height = SPECTRUM_SIZE;
            tile.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(spectrum(pen, left + x + step / 2, top + y + step / 2)), SPECTRUM_SIZE, SPECTRUM_SIZE), 0, 0);
            context.drawImage(tile, x, y, step, step);
          }
        }
      } else {
        loupe.drawWhole(id);
        context.drawImage(view, -left, -top);
      }
      out[`${id}-${shape}`] = flat.toDataURL("image/png").split(",")[1];
    }
  }
  return { out, scores: analysis.faces.map((face) => face.pFake) };
}, { base64: (await readFile(source)).toString("base64"), root, side: SIDE, regions: { wide: WIDE, tall: TALL } });
await browser.close();

await mkdir(folder, { recursive: true });
for (const [name, data] of Object.entries(pictures.out)) {
  const { size } = await sharp(Buffer.from(data, "base64")).webp({ quality: name.startsWith("error") ? 62 : 82, effort: 6 }).toFile(`${folder}/${name}.webp`);
  console.log(`${name}.webp: ${Math.round(size / 1024)} KB`);
}
console.log(`Scores: ${pictures.scores.map((score) => score.toFixed(4)).join(", ")}`);
