import pipeline from "../data/pipeline.json";
import { params } from "./preprocess";
import { loop } from "./stroke";

const [x1, y1, x2, y2] = pipeline.box;
const [lx, ly, rx, ry] = pipeline.eyes;
const { eye_left_x, eye_right_x, eye_y } = params.crop;

const side = Math.hypot(rx - lx, ry - ly) / (eye_right_x - eye_left_x);
const angle = Math.atan2(ry - ly, rx - lx);
const [dx, dy] = [(0.5 - eye_left_x) * side, (0.5 - eye_y) * side];
export const view = { x: lx + dx * Math.cos(angle) - dy * Math.sin(angle), y: ly + dx * Math.sin(angle) + dy * Math.cos(angle), side, angle };

function stroke([ax, ay]: number[], [bx, by]: number[], seed: number): string {
  const length = Math.hypot(bx - ax, by - ay);
  const [ux, uy] = [(bx - ax) / length, (by - ay) / length];
  const steps = 14;
  return Array.from({ length: steps + 1 }, (_, i) => {
    const along = -14 + (i / steps) * (length + 30);
    const drift = 3.2 * Math.sin(i * 0.55 + seed) + (i / steps - 0.5) * 5 * Math.cos(seed * 3);
    return `${i ? "L" : "M"}${(ax + ux * along - uy * drift).toFixed(1)} ${(ay + uy * along + ux * drift).toFixed(1)}`;
  }).join("");
}

export const box = [
  stroke([x1, y1], [x2, y1], 1), stroke([x2, y1], [x2, y2], 2), stroke([x2, y2], [x1, y2], 3), stroke([x1, y2], [x1, y1], 4),
];
export const eyes = [[lx, ly], [rx, ry]].map(([x, y], i) => ({ x: x - 50, y: y - 32, path: loop(100, 64, i + 2, 0.95) }));
export const size = pipeline.width;
export const MAPS = { columns: 4, rows: 3, cell: 112, pitch: 118, perRow: 6 };
