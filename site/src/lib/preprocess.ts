// The browser copy of src/deepfake_recognition/preprocess.py and the geometry in face_pipeline.py.
// Both read the same preprocess.json. tests/preprocess.test.ts checks this file against results
// that the Python code produced, so change both together.
import params from "../../../src/deepfake_recognition/preprocess.json";

export { params };
export const CROP_SIZE = params.crop.size;

/** RGBA pixels, as a canvas gives them. */
export interface Pixels {
  data: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
}

export interface Face {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  /** Eye on the left of an upright photo, then the one on the right. */
  eyes: [number, number, number, number];
}

/** [a, b, shiftX, shiftY]: x' = a x - b y + shiftX, y' = b x + a y + shiftY */
export type Similarity = [number, number, number, number];
export type Window = [number, number, number, number];

/** Python's round(): halves go to the even neighbour. */
export function pyRound(x: number): number {
  const floor = Math.floor(x);
  if (x - floor !== 0.5) return Math.round(x);
  return floor % 2 === 0 ? floor : floor + 1;
}

export function alignMatrix(eyes: Face["eyes"], size = CROP_SIZE): Similarity {
  const [lx, ly, rx, ry] = eyes;
  const dx = rx - lx;
  const dy = ry - ly;
  const det = dx * dx + dy * dy;
  if (det === 0) throw new Error("both eyes are at the same point");
  const span = (params.crop.eye_right_x - params.crop.eye_left_x) * size;
  const a = (span * dx) / det;
  const b = (-span * dy) / det;
  return [a, b, params.crop.eye_left_x * size - (a * lx - b * ly), params.crop.eye_y * size - (b * lx + a * ly)];
}

function reflect(index: number, n: number): number {
  if (n === 1) return 0;
  const period = 2 * (n - 1);
  const i = ((index % period) + period) % period;
  return i >= n ? period - i : i;
}

/** Sample an RGB crop of size x size pixels. */
export function warp(image: Pixels, [a, b, tx, ty]: Similarity, size = CROP_SIZE): Uint8Array {
  const det = a * a + b * b;
  const k = Math.max(1, Math.min(Math.floor(1 / Math.sqrt(det)), image.width, image.height));
  const width = Math.floor(image.width / k);
  const height = Math.floor(image.height / k);
  const { data } = image;
  const out = new Uint8Array(size * size * 3);

  // Averages of k x k blocks, worked out only where they are needed.
  const blocks = k > 1 ? new Map<number, [number, number, number]>() : null;
  const read = (x: number, y: number, c: number): number => {
    if (!blocks) return data[(y * image.width + x) * 4 + c];
    const key = y * width + x;
    let block = blocks.get(key);
    if (!block) {
      block = [0, 0, 0];
      for (let j = y * k; j < (y + 1) * k; j++) {
        for (let i = (j * image.width + x * k) * 4, end = i + k * 4; i < end; i += 4) {
          block[0] += data[i];
          block[1] += data[i + 1];
          block[2] += data[i + 2];
        }
      }
      for (let n = 0; n < 3; n++) block[n] /= k * k;
      blocks.set(key, block);
    }
    return block[c];
  };

  for (let v = 0, o = 0; v < size; v++) {
    for (let u = 0; u < size; u++) {
      const du = u + 0.5 - tx;
      const dv = v + 0.5 - ty;
      const x = (a * du + b * dv) / det / k - 0.5;
      const y = (-b * du + a * dv) / det / k - 0.5;
      const x0 = Math.floor(x);
      const y0 = Math.floor(y);
      const fx = x - x0;
      const fy = y - y0;
      const left = reflect(x0, width);
      const right = reflect(x0 + 1, width);
      const top = reflect(y0, height);
      const bottom = reflect(y0 + 1, height);
      for (let c = 0; c < 3; c++) {
        const upper = read(left, top, c) * (1 - fx) + read(right, top, c) * fx;
        const lower = read(left, bottom, c) * (1 - fx) + read(right, bottom, c) * fx;
        out[o++] = Math.floor(upper * (1 - fy) + lower * fy + 0.5);
      }
    }
  }
  return out;
}

function resizeTaps(source: number, target: number): { first: Int32Array; weights: Float64Array; count: number } {
  const scale = source / target;
  const support = Math.max(scale, 1);
  const rows: { first: number; weights: number[] }[] = [];
  for (let t = 0; t < target; t++) {
    const centre = (t + 0.5) * scale;
    const weights: number[] = [];
    let first = -1;
    for (let s = 0; s < source; s++) {
      const w = Math.max(0, 1 - Math.abs(s + 0.5 - centre) / support);
      if (w > 0) {
        if (first < 0) first = s;
        weights.push(w);
      }
    }
    const sum = weights.reduce((x, y) => x + y, 0);
    rows.push({ first, weights: weights.map((w) => w / sum) });
  }
  const count = Math.max(...rows.map((r) => r.weights.length));
  const first = Int32Array.from(rows, (r) => r.first);
  const weights = new Float64Array(target * count);
  rows.forEach((r, t) => weights.set(r.weights, t * count));
  return { first, weights, count };
}

/** Turn an RGB crop into normalised model input shaped (3, size, size). */
export function toInput(crop: Uint8Array, size: number, source = CROP_SIZE): Float32Array {
  const { first, weights, count } = resizeTaps(source, size);
  const { mean, std } = params.input;
  const rows = new Float64Array(size * source * 3);
  for (let t = 0; t < size; t++) {
    for (let n = 0; n < count; n++) {
      const w = weights[t * count + n];
      if (w === 0) continue;
      const from = (first[t] + n) * source * 3;
      const to = t * source * 3;
      for (let i = 0; i < source * 3; i++) rows[to + i] += w * crop[from + i];
    }
  }
  const out = new Float32Array(3 * size * size);
  for (let y = 0; y < size; y++) {
    for (let t = 0; t < size; t++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let n = 0; n < count; n++) {
          const w = weights[t * count + n];
          if (w !== 0) sum += w * rows[(y * source + first[t] + n) * 3 + c];
        }
        out[(c * size + y) * size + t] = (sum / 255 - mean[c]) / std[c];
      }
    }
  }
  return out;
}

function starts(length: number, tile: number, overlap: number): number[] {
  if (tile >= length) return [0];
  const count = Math.ceil((length - tile) / (tile * (1 - overlap))) + 1;
  return Array.from({ length: count }, (_, i) => pyRound((i * (length - tile)) / (count - 1)));
}

/** Regions to search: the whole photo, then overlapping tiles if it is large. */
export function detectionWindows(width: number, height: number): Window[] {
  const d = params.detector;
  const windows: Window[] = [[0, 0, width, height]];
  for (const fraction of d.tile_fractions) {
    const tile = pyRound(Math.max(width, height) * fraction);
    if (tile < d.min_tile_px) continue;
    for (const y of starts(height, tile, d.tile_overlap)) {
      for (const x of starts(width, tile, d.tile_overlap)) {
        windows.push([x, y, Math.min(x + tile, width), Math.min(y + tile, height)]);
      }
    }
  }
  return windows;
}

/** Drop weak faces in tiles, and faces that a tile cuts off (the next tile has them whole). */
export function keepInWindow(face: Face, [x1, y1, x2, y2]: Window, width: number, height: number): boolean {
  const d = params.detector;
  const isTile = x1 !== 0 || y1 !== 0 || x2 !== width || y2 !== height;
  if (isTile && face.confidence < d.tile_min_confidence) return false;
  const margin = d.tile_edge_margin * Math.max(x2 - x1, y2 - y1);
  return !(
    (x1 > 0 && face.x1 < x1 + margin) || (x2 < width && face.x2 > x2 - margin) ||
    (y1 > 0 && face.y1 < y1 + margin) || (y2 < height && face.y2 > y2 - margin)
  );
}

/** Clip to the photo, remove tiny faces and duplicates. Most confident first. */
export function mergeFaces(found: Face[], width: number, height: number): Face[] {
  const d = params.detector;
  const area = (f: Face) => (f.x2 - f.x1) * (f.y2 - f.y1);
  let rest = found
    .map((f) => ({ ...f, x1: Math.max(0, f.x1), y1: Math.max(0, f.y1), x2: Math.min(width, f.x2), y2: Math.min(height, f.y2) }))
    .filter((f) => Math.min(f.x2 - f.x1, f.y2 - f.y1) >= d.min_face_px)
    .sort((p, q) => q.confidence - p.confidence);
  const kept: Face[] = [];
  while (rest.length) {
    const best = rest[0];
    kept.push(best);
    rest = rest.slice(1).filter((f) => {
      const shared = Math.max(0, Math.min(best.x2, f.x2) - Math.max(best.x1, f.x1)) *
        Math.max(0, Math.min(best.y2, f.y2) - Math.max(best.y1, f.y1));
      const iou = shared / (area(best) + area(f) - shared + 1e-6);
      return iou < d.nms_iou && shared / (Math.min(area(best), area(f)) + 1e-6) < d.nms_contained;
    });
  }
  return kept;
}

/** softmax(logits)[fake]; real is 0 and fake is 1. */
export function pFake(logits: ArrayLike<number>, temperature = 1): number {
  return 1 / (1 + Math.exp((logits[0] - logits[1]) / temperature));
}
