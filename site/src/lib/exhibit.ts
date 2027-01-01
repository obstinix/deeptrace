import { decode } from "./engine";
import type { FileFacts } from "./filefacts";
import type { Analysis, FaceResult, Outcome } from "./protocol";

export interface Exhibit {
  id: number;
  name: string;
  note?: string;
  credit?: { text: string; url?: string };
  canvas?: HTMLCanvasElement;
  source?: { url: string; width: number; height: number };
  thumb: string;
  file?: Blob;
  sample: boolean;
  facts?: FileFacts;
  analysis?: Analysis;
  error?: string;
}

export interface Share { caught: number; wronglyFlagged: number }
export interface Reliability { trainedOn: Share | null; neverSeen: Share | null }

export const WORDS: Record<Outcome, string> = { likely_real: "No StyleGAN traces", inconclusive: "Inconclusive", likely_fake: "Likely fake" };
export const percent = (x: number): string => `${(x * 100).toFixed(x > 0.1 && x < 0.995 ? 0 : 1)}%`;

const MAX_SIDE = 4096;

export async function toCanvas(file: Blob): Promise<HTMLCanvasElement> {
  const image = await decode(file);
  const scale = Math.min(1, MAX_SIDE / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  image.close();
  return canvas;
}


export function thumbnail(canvas: HTMLCanvasElement): string {
  const small = document.createElement("canvas");
  small.width = 192;
  small.height = 128;
  const scale = Math.max(192 / canvas.width, 128 / canvas.height);
  small.getContext("2d")!.drawImage(canvas, (192 - canvas.width * scale) / 2, (128 - canvas.height * scale) / 2, canvas.width * scale, canvas.height * scale);
  return small.toDataURL("image/jpeg", 0.8);
}


export function pencilCircle(face: FaceResult["face"], seed: number, width: number, height: number): string {
  const spill = Math.min(width, height) * 0.02;
  const middle = { x: (face.x1 + face.x2) / 2, y: (face.y1 + face.y2) / 2 - (face.y2 - face.y1) * 0.08 };
  const reach = { x: (face.x2 - face.x1) * 0.72, y: (face.y2 - face.y1) * 0.86 };
  const [left, right] = [Math.max(-spill, middle.x - reach.x), Math.min(width + spill, middle.x + reach.x)];
  const [top, bottom] = [Math.max(-spill, middle.y - reach.y), Math.min(height + spill, middle.y + reach.y)];
  const [cx, cy, rx, ry] = [(left + right) / 2, (top + bottom) / 2, ((right - left) / 2) * 0.95, ((bottom - top) / 2) * 0.95];
  const wobble = (t: number) => 1 + 0.035 * Math.sin(t * 2.3 + seed) + 0.02 * Math.sin(t * 5.1 + seed * 2);
  const points = Array.from({ length: 47 }, (_, i) => {
    const t = -2.2 + (i / 46) * Math.PI * 3.7;
    const r = wobble(t) * (1 + i * 0.0014);
    return [cx + rx * r * Math.cos(t), cy + ry * r * Math.sin(t)];
  });
  return points.map(([x, y], i) => {
    if (i === 0) return `M${x.toFixed(1)} ${y.toFixed(1)}`;
    const [px, py] = points[i - 1];
    return `Q${px.toFixed(1)} ${py.toFixed(1)} ${((px + x) / 2).toFixed(1)} ${((py + y) / 2).toFixed(1)}`;
  }).join("");
}


export function heatCanvas(canvas: HTMLCanvasElement, analysis: Analysis): HTMLCanvasElement {
  const scale = Math.min(1, 1024 / Math.max(canvas.width, canvas.height));
  const out = document.createElement("canvas");
  out.width = Math.max(1, Math.round(canvas.width * scale));
  out.height = Math.max(1, Math.round(canvas.height * scale));
  const context = out.getContext("2d")!;
  for (const { face, cam } of analysis.faces) {
    const tile = document.createElement("canvas");
    const side = Math.sqrt(cam.length);
    tile.width = tile.height = side;
    const cells = new ImageData(side, side);
    const top = Math.max(...Array.from(cam, Math.abs), 1e-6);
    cam.forEach((v, i) => cells.data.set([Math.max(0, v / top) * 255, Math.max(0, -v / top) * 255, 0, 255], i * 4));
    tile.getContext("2d")!.putImageData(cells, 0, 0);
    const [lx, ly, rx, ry] = face.eyes;
    const unit = (scale * canvas.width) / analysis.width;
    const angle = Math.atan2(ry - ly, rx - lx);
    const size = (Math.hypot(rx - lx, ry - ly) / 0.3) * unit;
    context.save();
    context.translate(lx * unit, ly * unit);
    context.rotate(angle);
    context.imageSmoothingEnabled = true;
    context.drawImage(tile, -0.35 * size, -0.44 * size, size, size);
    context.restore();
  }
  return out;
}

