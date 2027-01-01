// Messages between the page and the engine worker.
import type { Face } from "./preprocess";

export interface ModelFile {
  file: string;
  bytes: number;
  sha256: string;
}

export interface ModelInfo extends ModelFile {
  name: string;
  finder: ModelFile;
  input_size: number;
  temperature: number;
  thresholds: { real_below: number; fake_above: number } | null;
}

export type Outcome = "likely_real" | "inconclusive" | "likely_fake";

export interface FaceResult {
  face: Face;
  /** The aligned 320 px crop as RGB, exactly what the model saw before resizing. */
  crop: Uint8Array;
  logits: [number, number];
  pFake: number;
  outcome: Outcome | null;
  /** 7 x 7 map. Positive regions push the score towards fake. */
  cam: Float32Array;
}

export interface Analysis {
  width: number;
  height: number;
  faces: FaceResult[];
  /** Milliseconds actually spent in each step. */
  timings: { find: number; align: number; score: number };
}

export type Step = "find" | "align" | "score";

export type Request =
  | { type: "load"; id: number; base: string; wasmOnly: boolean }
  | { type: "analyse"; id: number; image: ImageBitmap }
  | { type: "score"; id: number; crop: Uint8Array };

export type Reply =
  | { type: "progress"; id: number; loaded: number; total: number }
  | { type: "step"; id: number; step: Step }
  | { type: "loaded"; id: number; model: ModelInfo; backend: "webgpu" | "wasm"; cached: boolean }
  | { type: "analysis"; id: number; analysis: Analysis }
  | { type: "scored"; id: number; pFake: number; outcome: Outcome | null }
  | { type: "error"; id: number; message: string };
