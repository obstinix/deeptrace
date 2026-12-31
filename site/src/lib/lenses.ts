// What the lenses of the loupe show. All of it is computed from the picture itself, before any model
// has loaded.
export type Lens = "pixels" | "noise" | "frequency" | "error" | "model";

export const LENSES: { id: Lens; name: string; meaning: string }[] = [
  { id: "pixels", name: "Pixels", meaning: "The picture enlarged, with nothing smoothed over. Blocks and halos come from saving and resizing." },
  { id: "noise", name: "Noise", meaning: "Only the fine grain. Areas that were retouched or pasted often have a different grain." },
  { id: "frequency", name: "Frequency", meaning: "Repeating patterns show up as bright dots. Enlarging can cause them, and so can some generators." },
  { id: "error", name: "JPEG error", meaning: "How much each area changes when saved again. An area that stands out may have been saved differently." },
  { id: "model", name: "Model", meaning: "Where the model saw signs of a fake (red) or of a real photo (dark). Needs a face and an examination." },
];

export const NOT_PROOF = "None of these is proof on its own.";

/** Difference between the picture and itself saved again as JPEG, amplified. */
export async function errorLevel(source: HTMLCanvasElement): Promise<HTMLCanvasElement> {
  const { width, height } = source;
  const blob = await new Promise<Blob | null>((resolve) => source.toBlob(resolve, "image/jpeg", 0.9));
  const out = document.createElement("canvas");
  out.width = width;
  out.height = height;
  const context = out.getContext("2d", { willReadFrequently: true })!;
  if (!blob) return out;
  const again = await createImageBitmap(blob);
  context.drawImage(again, 0, 0);
  again.close();
  const saved = context.getImageData(0, 0, width, height);
  const original = source.getContext("2d", { willReadFrequently: true })!.getImageData(0, 0, width, height).data;
  // Brighten so that the strongest one percent is white: pictures differ a lot in how much they change
  const counts = new Uint32Array(256);
  for (let i = 0; i < original.length; i += 4) for (let c = 0; c < 3; c++) counts[Math.abs(saved.data[i + c] - original[i + c])]++;
  let strongest = 255;
  for (let left = width * height * 3 * 0.01; strongest > 2 && (left -= counts[strongest]) > 0;) strongest--;
  for (let i = 0; i < original.length; i += 4) {
    for (let c = 0; c < 3; c++) saved.data[i + c] = Math.min(255, (Math.abs(saved.data[i + c] - original[i + c]) * 255) / strongest);
    saved.data[i + 3] = 255;
  }
  context.putImageData(saved, 0, 0);
  return out;
}

const N = 128;
const COS = Float32Array.from({ length: N / 2 }, (_, i) => Math.cos((-2 * Math.PI * i) / N));
const SIN = Float32Array.from({ length: N / 2 }, (_, i) => Math.sin((-2 * Math.PI * i) / N));

function fft(re: Float32Array, im: Float32Array, offset: number, stride: number): void {
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const a = offset + i * stride;
      const b = offset + j * stride;
      [re[a], re[b]] = [re[b], re[a]];
      [im[a], im[b]] = [im[b], im[a]];
    }
  }
  for (let size = 2; size <= N; size *= 2) {
    const half = size / 2;
    for (let start = 0; start < N; start += size) {
      for (let k = 0; k < half; k++) {
        const w = (k * N) / size;
        const a = offset + (start + k) * stride;
        const b = a + half * stride;
        const r = re[b] * COS[w] - im[b] * SIN[w];
        const i = re[b] * SIN[w] + im[b] * COS[w];
        re[b] = re[a] - r;
        im[b] = im[a] - i;
        re[a] += r;
        im[a] += i;
      }
    }
  }
}

/** Log spectrum of the 128 px square around a point, as grey RGBA pixels with zero in the middle. */
export function spectrum(context: CanvasRenderingContext2D, x: number, y: number): Uint8Array {
  const { width, height } = context.canvas;
  const left = Math.max(0, Math.min(width - N, Math.round(x - N / 2)));
  const top = Math.max(0, Math.min(height - N, Math.round(y - N / 2)));
  const { data } = context.getImageData(left, top, N, N);
  const re = new Float32Array(N * N);
  const im = new Float32Array(N * N);
  let mean = 0;
  for (let i = 0; i < N * N; i++) mean += re[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  mean /= N * N;
  for (let i = 0; i < N * N; i++) {
    const wx = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i % N)) / N);
    const wy = 0.5 - 0.5 * Math.cos((2 * Math.PI * Math.floor(i / N)) / N);
    re[i] = (re[i] - mean) * wx * wy;
  }
  for (let r = 0; r < N; r++) fft(re, im, r * N, 1);
  for (let c = 0; c < N; c++) fft(re, im, c, N);
  const out = new Uint8Array(N * N * 4);
  for (let v = 0; v < N; v++) {
    for (let u = 0; u < N; u++) {
      const i = ((v + N / 2) % N) * N + ((u + N / 2) % N);
      const level = Math.max(0, Math.min(255, (Math.log(1 + Math.hypot(re[i], im[i])) - 3) * 38));
      out.set([level, level, level, 255], (v * N + u) * 4);
    }
  }
  return out;
}
export const SPECTRUM_SIZE = N;
