import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { analyse } from "./helpers";

const folder = process.env.PARITY_DIR ?? join(import.meta.dirname, "..", "tests", "fixtures", "parity");

for (const wanted of process.env.CI ? ["wasm"] : ["wasm", "webgpu"]) test(`scores match PyTorch on ${wanted}`, async ({ page }) => {
  const { images } = JSON.parse(readFileSync(join(folder, "expected.json"), "utf-8")) as {
    images: Record<string, { box: number[]; logits: number[]; p_fake: number }[]>;
  };
  await page.goto(wanted === "wasm" ? "./?backend=wasm" : "./");
  const score: number[] = [];
  const margin: number[] = [];
  const failures: string[] = [];
  for (const [name, expected] of Object.entries(images)) {
    const { faces, backend } = await analyse(page, join(folder, name));
    if (wanted === "webgpu") test.skip(backend !== "webgpu", "no WebGPU here");
    expect(backend).toBe(wanted);
    if (faces.length !== expected.length) {
      failures.push(`${name}: ${faces.length} faces instead of ${expected.length}`);
      continue;
    }
    for (const want of expected) {
      const centre = (box: number[]) => (box[0] + box[2]) / 2 + (box[1] + box[3]) / 2;
      const got = faces.reduce((a, b) => (Math.abs(centre(a.box) - centre(want.box)) < Math.abs(centre(b.box) - centre(want.box)) ? a : b));
      score.push(Math.abs(got.pFake - want.p_fake));
      margin.push(Math.abs(got.logits[1] - got.logits[0] - (want.logits[1] - want.logits[0])));
    }
  }
  const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
  console.log(`${score.length} faces. p_fake difference: mean ${mean(score).toFixed(5)}, max ${Math.max(...score).toFixed(5)}. ` +
    `Logit margin difference: mean ${mean(margin).toFixed(4)}, max ${Math.max(...margin).toFixed(4)}`);
  expect(failures).toEqual([]);
  expect(mean(score)).toBeLessThan(0.01);
  expect(Math.max(...score)).toBeLessThan(0.03);
  expect(mean(margin)).toBeLessThan(0.15);
});
