import { report } from "./reports";

interface Picture { file: string; kind: "real" | "stylegan" | "diffusion"; website: { outcome: string } }
export interface Face { number: number; name: string; file: string; kind: Picture["kind"]; caught: boolean }

const pictures: Picture[] = report("check24.json").pictures;
const accused = (picture: Picture) => picture.kind === "real" && picture.website.outcome === "likely_fake";

function shuffled<T>(items: T[], next: () => number): T[] {
  const all = [...items];
  for (let i = all.length - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [all[i], all[j]] = [all[j], all[i]];
  }
  return all;
}

function seeded(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clumps(order: Picture[], columns: number): number {
  let total = 0;
  order.forEach((picture, i) => {
    const beside = (i + 1) % columns ? order[i + 1] : undefined;
    for (const other of [beside, order[i + columns]]) {
      if (!other) continue;
      if (other.kind === picture.kind) total += 2;
      if ((other.kind === "real") === (picture.kind === "real")) total += 1;
    }
  });
  const lines = [
    ...Array.from({ length: Math.ceil(order.length / columns) }, (_, row) => order.slice(row * columns, (row + 1) * columns)),
    ...Array.from({ length: columns }, (_, column) => order.filter((_, i) => i % columns === column)),
  ];
  for (const line of lines) total += Math.max(0, Math.abs(line.filter((p) => p.kind === "real").length - line.length / 2) - 1) * 6;
  return total;
}

const next = seeded(24);
const shown = pictures.filter((picture) => !accused(picture));
const order = Array.from({ length: 4000 }, () => shuffled(shown, next))
  .map((candidate) => ({ candidate, score: [8, 6, 4].reduce((sum, columns) => sum + clumps(candidate, columns), 0) }))
  .reduce((best, one) => (one.score < best.score ? one : best)).candidate;

export const faces: Face[] = order.map((picture, i) => ({
  number: i + 1,
  name: String(i + 1).padStart(2, "0"),
  file: picture.file.replace(/\.\w+$/, ".jpg"),
  kind: picture.kind,
  caught: picture.website.outcome === "likely_fake",
}));
export const invented = faces.filter((face) => face.kind !== "real").length;
export const people = faces.length - invented;
export const leftOut = pictures.length - shown.length;
export const key = faces.map((face, i) => ((["real", "stylegan", "diffusion"].indexOf(face.kind) * 2 + Number(face.caught) + i * 5) % 8).toString()).join("");
