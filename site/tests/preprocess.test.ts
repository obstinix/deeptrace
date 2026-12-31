import { expect, test } from "vitest";
import {
  alignMatrix, detectionWindows, keepInWindow, mergeFaces, pFake, pyRound, toInput, warp, type Face,
} from "../src/lib/preprocess";
import fixture from "./fixtures/preprocess.json";

const { width, height, rgb } = fixture.image;
const data = new Uint8ClampedArray(width * height * 4).fill(255);
for (let i = 0; i < width * height; i++) for (let c = 0; c < 3; c++) data[i * 4 + c] = rgb[i * 3 + c];

test.each(fixture.warps)("crop with eyes at $eyes is the same as in Python", ({ eyes, size, matrix, crop }) => {
  const m = alignMatrix(eyes as Face["eyes"], size);
  [matrix[0][0], matrix[1][0], matrix[0][2], matrix[1][2]].forEach((v, i) => expect(m[i]).toBeCloseTo(v, 9));
  expect(Array.from(warp({ data, width, height }, m, size))).toEqual(crop);
});

test.each(fixture.inputs)("model input of $size px is the same as in Python", ({ size, values }) => {
  const ours = toInput(Uint8Array.from(fixture.crop), size, 40);
  expect(ours.length).toBe(values.length);
  expect(Math.max(...values.map((v, i) => Math.abs(v - ours[i])))).toBeLessThan(5e-6);
});

test.each(fixture.windows)("search windows for $width x $height", ({ width, height, windows }) => {
  expect(detectionWindows(width, height)).toEqual(windows);
});

test("the same faces are kept", () => {
  const faces = fixture.boxes.map(([x1, y1, x2, y2, confidence]): Face => ({ x1, y1, x2, y2, confidence, eyes: [0, 0, 1, 0] }));
  const kept = mergeFaces(faces, 640, 480).map((f) => [f.x1, f.y1, f.x2, f.y2, f.confidence]);
  expect(kept).toEqual(fixture.kept);
});

test("faces cut by a tile are left to the next tile", () => {
  const face = (x1: number, confidence = 0.9): Face => ({ x1, y1: 300, x2: x1 + 100, y2: 400, confidence, eyes: [0, 0, 1, 0] });
  expect(keepInWindow(face(405), [400, 200, 1000, 800], 2000, 1000)).toBe(false);
  expect(keepInWindow(face(500), [400, 200, 1000, 800], 2000, 1000)).toBe(true);
  expect(keepInWindow(face(500, 0.7), [400, 200, 1000, 800], 2000, 1000)).toBe(false);
  expect(keepInWindow(face(1, 0.6), [0, 0, 2000, 1000], 2000, 1000)).toBe(true);
});

test("small helpers", () => {
  expect([0.5, 1.5, 2.5, 320.5, 2.4].map(pyRound)).toEqual([0, 2, 2, 320, 2]);
  expect(pFake([0, 0])).toBe(0.5);
  expect(pFake([1, 3], 2)).toBeCloseTo(1 / (1 + Math.exp(-1)), 12);
});
