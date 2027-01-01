// Ways a picture gets damaged on its way through the internet, applied to an aligned RGB crop.
// Everything is repeatable: the same strength always gives the same picture.
import { CROP_SIZE } from "./preprocess";

export type Crop = Uint8Array;
export interface Damage {
  id: string;
  name: string;
  /** From untouched to worst. */
  levels: number[];
  /** What a level means, in words. */
  label: (level: number) => string;
  apply: (crop: Crop, level: number) => Promise<Crop> | Crop;
}
const N = CROP_SIZE;

export function toImageData(crop: Crop): ImageData {
  const out = new ImageData(N, N);
  for (let i = 0; i < N * N; i++) {
    out.data[i * 4] = crop[i * 3];
    out.data[i * 4 + 1] = crop[i * 3 + 1];
    out.data[i * 4 + 2] = crop[i * 3 + 2];
    out.data[i * 4 + 3] = 255;
  }
  return out;
}
function fromImageData({ data }: ImageData): Crop {
  const out = new Uint8Array(N * N * 3);
  for (let i = 0; i < N * N; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = data[i * 4 + c];
  return out;
}
function canvas(size: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const element = document.createElement("canvas");
  element.width = element.height = size;
  return [element, element.getContext("2d", { willReadFrequently: true })!];
}
function drawn(crop: Crop): HTMLCanvasElement {
  const [element, context] = canvas(N);
  context.putImageData(toImageData(crop), 0, 0);
  return element;
}

async function jpeg(crop: Crop, quality: number): Promise<Crop> {
  const blob = await new Promise<Blob | null>((resolve) => drawn(crop).toBlob(resolve, "image/jpeg", quality / 100));
  if (!blob) throw new Error("This browser cannot save JPEG.");
  const image = await createImageBitmap(blob);
  const [, context] = canvas(N);
  context.drawImage(image, 0, 0);
  image.close();
  return fromImageData(context.getImageData(0, 0, N, N));
}

function shrink(crop: Crop, share: number): Crop {
  const size = Math.max(8, Math.round(N * share));
  const [small, smallContext] = canvas(size);
  smallContext.imageSmoothingQuality = "high";
  smallContext.drawImage(drawn(crop), 0, 0, size, size);
  const [, context] = canvas(N);
  context.drawImage(small, 0, 0, N, N);
  return fromImageData(context.getImageData(0, 0, N, N));
}

function tighten(crop: Crop, share: number): Crop {
  const size = N * share;
  const [, context] = canvas(N);
  context.drawImage(drawn(crop), (N - size) / 2, (N - size) / 2, size, size, 0, 0, N, N);
  return fromImageData(context.getImageData(0, 0, N, N));
}

export function blur(crop: Crop, sigma: number): Crop {
  const radius = Math.ceil(sigma * 3);
  const weights = Array.from({ length: 2 * radius + 1 }, (_, i) => Math.exp(-((i - radius) ** 2) / (2 * sigma * sigma)));
  const sum = weights.reduce((a, b) => a + b, 0);
  const pass = (from: ArrayLike<number>, step: number, across: number): Float32Array => {
    const to = new Float32Array(N * N * 3);
    for (let line = 0; line < N; line++) {
      for (let at = 0; at < N; at++) {
        for (let c = 0; c < 3; c++) {
          let value = 0;
          for (let k = -radius; k <= radius; k++) {
            const p = at + k < 0 ? -(at + k) : at + k >= N ? 2 * N - 2 - at - k : at + k;
            value += weights[k + radius] * from[(line * across + p * step) * 3 + c];
          }
          to[(line * across + at * step) * 3 + c] = value / sum;
        }
      }
    }
    return to;
  };
  return Uint8Array.from(pass(pass(crop, 1, N), N, 1), (v) => Math.round(v));
}

export function noise(crop: Crop, sigma: number): Crop {
  let state = 1234567;
  const random = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return Uint8Array.from(crop, (v) => {
    const g = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    return Math.max(0, Math.min(255, Math.round(v + g * sigma)));
  });
}

export const brightness = (crop: Crop, factor: number): Crop => Uint8Array.from(crop, (v) => Math.min(255, Math.round(v * factor)));

const percent = (x: number) => `${Math.round(x * 100)}%`;
export const DAMAGES: Damage[] = [
  { id: "jpeg", name: "JPEG compression", levels: [100, 90, 80, 70, 60, 50, 40, 30, 20, 10], label: (q) => (q === 100 ? "untouched" : `quality ${q}`), apply: (c, q) => (q === 100 ? c : jpeg(c, q)) },
  { id: "shrink", name: "Shrinking", levels: [1, 0.8, 0.65, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1], label: (s) => (s === 1 ? "untouched" : `to ${percent(s)} and back`), apply: (c, s) => (s === 1 ? c : shrink(c, s)) },
  { id: "blur", name: "Blur", levels: [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6], label: (s) => (s === 0 ? "untouched" : `${s} px`), apply: (c, s) => (s === 0 ? c : blur(c, s)) },
  { id: "noise", name: "Noise", levels: [0, 3, 6, 9, 12, 16, 20, 25, 30, 40], label: (s) => (s === 0 ? "untouched" : `strength ${s} of 255`), apply: (c, s) => (s === 0 ? c : noise(c, s)) },
  { id: "crop", name: "Tighter crop", levels: [1, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55], label: (s) => (s === 1 ? "untouched" : `middle ${percent(s)}`), apply: (c, s) => (s === 1 ? c : tighten(c, s)) },
  { id: "dark", name: "Darker", levels: [1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1], label: (f) => (f === 1 ? "untouched" : `${percent(f)} of the light`), apply: (c, f) => brightness(c, f) },
  { id: "bright", name: "Brighter", levels: [1, 1.1, 1.25, 1.4, 1.6, 1.8, 2, 2.4, 2.8, 3.2], label: (f) => (f === 1 ? "untouched" : `${percent(f)} of the light`), apply: (c, f) => brightness(c, f) },
];
