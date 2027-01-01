import type { Pixels } from "./preprocess";

export const FINDER_SIZE = 128;
const ANCHORS = 896;
const VALUES = 16;
const OVERLAP = 0.3;
const STEPS = 32;

export interface Found {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  eyes: [number, number, number, number];
}

const CENTRES = (() => {
  const centres = new Float64Array(ANCHORS * 2);
  let i = 0;
  for (const [cells, each] of [[16, 2], [8, 6]]) {
    for (let y = 0; y < cells; y++) for (let x = 0; x < cells; x++) for (let n = 0; n < each; n++) {
      centres[i++] = (x + 0.5) / cells;
      centres[i++] = (y + 0.5) / cells;
    }
  }
  return centres;
})();

const frame = (width: number, height: number) => {
  const side = Math.max(width, height);
  return { side, left: width / 2 - side / 2, top: height / 2 - side / 2 };
};

export function finderInput({ data, width, height }: Pixels): Float32Array {
  const { side, left, top } = frame(width, height);
  const scale = side / FINDER_SIZE;
  const out = new Float32Array(FINDER_SIZE * FINDER_SIZE * 3);
  const read = (x: number, y: number, c: number) => (x < 0 || y < 0 || x >= width || y >= height ? 0 : data[(y * width + x) * 4 + c]);
  for (let v = 0, o = 0; v < FINDER_SIZE; v++) {
    const sy = Math.round((v * scale + top) * STEPS);
    const y = Math.floor(sy / STEPS);
    const fy = sy / STEPS - y;
    for (let u = 0; u < FINDER_SIZE; u++) {
      const sx = Math.round((u * scale + left) * STEPS);
      const x = Math.floor(sx / STEPS);
      const fx = sx / STEPS - x;
      for (let c = 0; c < 3; c++) {
        const upper = read(x, y, c) * (1 - fx) + read(x + 1, y, c) * fx;
        const lower = read(x, y + 1, c) * (1 - fx) + read(x + 1, y + 1, c) * fx;
        out[o++] = Math.round(upper * (1 - fy) + lower * fy) / 127.5 - 1;
      }
    }
  }
  return out;
}

interface Candidate { score: number; box: number[]; eyes: number[] }

function overlap(a: number[], b: number[]): number {
  const width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const shared = width * height;
  const total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared;
  return total > 0 ? shared / total : 0;
}

const blend = (group: Candidate[], pick: (c: Candidate) => number[]): number[] => {
  const total = group.reduce((sum, c) => sum + c.score, 0);
  return pick(group[0]).map((_, i) => group.reduce((sum, c) => sum + pick(c)[i] * c.score, 0) / total);
};

export function readFaces(regressors: Float32Array, classificators: Float32Array, width: number, height: number, minimum: number): Found[] {
  const candidates: Candidate[] = [];
  for (let i = 0; i < ANCHORS; i++) {
    const score = 1 / (1 + Math.exp(-Math.max(-100, Math.min(100, classificators[i]))));
    if (score < minimum) continue;
    const at = (n: number) => regressors[i * VALUES + n] / FINDER_SIZE;
    const [cx, cy] = [CENTRES[i * 2], CENTRES[i * 2 + 1]];
    const [x, y, w, h] = [at(0) + cx, at(1) + cy, at(2), at(3)];
    candidates.push({ score, box: [x - w / 2, y - h / 2, x + w / 2, y + h / 2], eyes: [at(4) + cx, at(5) + cy, at(6) + cx, at(7) + cy] });
  }
  candidates.sort((a, b) => b.score - a.score);
  const { side, left, top } = frame(width, height);
  const place = (values: number[]) => values.map((value, i) => value * side + (i % 2 ? top : left));
  const found: Found[] = [];
  for (let rest = candidates; rest.length;) {
    const [best] = rest;
    const group = rest.filter((c) => c === best || overlap(best.box, c.box) > OVERLAP);
    rest = rest.filter((c) => !group.includes(c));
    const [x1, y1, x2, y2] = place(blend(group, (c) => c.box));
    found.push({ x1, y1, x2, y2, confidence: best.score, eyes: place(blend(group, (c) => c.eyes)) as Found["eyes"] });
  }
  return found;
}
