/// <reference lib="webworker" />
// Finds faces and scores them. Everything runs here, inside the visitor's browser. After the model
// has loaded, this file makes no network requests at all.
import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";
import type { InferenceSession, Tensor } from "onnxruntime-web";
import {
  CROP_SIZE, alignMatrix, detectionWindows, keepInWindow, mergeFaces, pFake, params, toInput, warp, type Face,
} from "../lib/preprocess";
import type { Analysis, FaceResult, ModelInfo, Outcome, Reply, Request } from "../lib/protocol";

declare const self: DedicatedWorkerGlobalScope;
const CACHE = "deeptrace-model";

interface Engine {
  model: ModelInfo;
  detector: FaceDetector;
  run: (input: Float32Array) => Promise<{ logits: Float32Array; cam: Float32Array }>;
}
let engine: Engine | undefined;

const send = (reply: Reply, transfer: Transferable[] = []) => self.postMessage(reply, transfer);

async function sha256(data: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** The model file, from the cache if this exact version is there. Checks the hash either way. */
async function fetchModel(url: string, model: ModelInfo, onProgress: (loaded: number) => void) {
  const key = `${url}?sha256=${model.sha256}`;
  const cache = await caches.open(CACHE).catch(() => undefined); // not available in some private modes
  const hit = await cache?.match(key);
  if (hit) {
    const data = await hit.arrayBuffer();
    if ((await sha256(data)) === model.sha256) return { data, cached: true };
    await cache?.delete(key);
  }
  const response = await download(url);
  if (!response.body) throw new Error("The model could not be downloaded.");
  const data = new Uint8Array(model.bytes);
  let loaded = 0;
  for (let reader = response.body.getReader(), part = await reader.read(); !part.done; part = await reader.read()) {
    if (loaded + part.value.length > data.length) throw new Error("The model file is larger than expected.");
    data.set(part.value, loaded);
    loaded += part.value.length;
    onProgress(loaded);
  }
  if ((await sha256(data.buffer)) !== model.sha256) throw new Error("The model file is damaged. Reload the page to try again.");
  for (const old of (await cache?.keys()) ?? []) await cache?.delete(old);
  await cache?.put(key, new Response(data)).catch(() => undefined); // no room: work without a cache
  return { data: data.buffer, cached: false };
}

async function startSession(data: ArrayBuffer, size: number, wasmOnly: boolean) {
  const adapter = !wasmOnly && await (navigator as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu?.requestAdapter().catch(() => null);
  const open = async (backend: "webgpu" | "wasm") => {
    const ort = backend === "webgpu" ? await import("onnxruntime-web/webgpu") : await import("onnxruntime-web/wasm");
    // GitHub Pages cannot send the headers that shared memory needs
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";
    const session: InferenceSession = await ort.InferenceSession.create(new Uint8Array(data), { executionProviders: [backend] });
    const run = async (input: Float32Array) => {
      const outputs = await session.run({ input: new ort.Tensor("float32", input, [1, 3, size, size]) as Tensor }, ["logits", "cam"]);
      return { logits: outputs.logits.data as Float32Array, cam: outputs.cam.data as Float32Array };
    };
    const warmUp = await run(new Float32Array(3 * size * size));
    if (!warmUp.logits.every(Number.isFinite)) throw new Error(`${backend} gives invalid numbers`);
    return { backend, run };
  };
  if (adapter) {
    try {
      return await open("webgpu");
    } catch (error) {
      console.warn("WebGPU did not work, using WebAssembly instead.", error);
    }
  }
  return open("wasm");
}

function startDetector(base: string): Promise<FaceDetector> {
  return FilesetResolver.forVisionTasks(`${base}runtime`, true).then((files) =>
    FaceDetector.createFromOptions(files, {
      baseOptions: { modelAssetPath: `${base}runtime/${params.detector.model}`, delegate: "CPU" },
      runningMode: "IMAGE",
      minDetectionConfidence: params.detector.min_confidence,
    }));
}

/** fetch, with words a visitor can use when the connection fails. */
async function download(url: string): Promise<Response> {
  const response = await fetch(url).catch(() => undefined);
  if (response?.ok) return response;
  throw new Error(response ? `The model could not be downloaded (HTTP ${response.status}).`
    : "The model could not be downloaded. Check your connection and try again.");
}

async function load(id: number, base: string, wasmOnly: boolean): Promise<void> {
  const response = await download(`${base}models/manifest.json`);
  const model = (await response.json()) as ModelInfo;
  const [detector, { data, cached }] = await Promise.all([
    startDetector(base),
    fetchModel(`${base}models/${model.file}`, model, (loaded) => send({ type: "progress", id, loaded, total: model.bytes })),
  ]);
  const { backend, run } = await startSession(data, model.input_size, wasmOnly);
  engine = { model, detector, run };
  send({ type: "loaded", id, model, backend, cached });
}

function outcome(score: number, { thresholds }: ModelInfo): Outcome | null {
  if (!thresholds) return null;
  if (score >= thresholds.fake_above) return "likely_fake";
  return score < thresholds.real_below ? "likely_real" : "inconclusive";
}

function findFaces(context: OffscreenCanvasRenderingContext2D, detector: FaceDetector, width: number, height: number): Face[] {
  const found: Face[] = [];
  for (const window of detectionWindows(width, height)) {
    const [x1, y1, x2, y2] = window;
    const view = context.getImageData(x1, y1, x2 - x1, y2 - y1);
    for (const { boundingBox: box, categories, keypoints } of detector.detect(view).detections) {
      if (!box || keypoints.length < 2) continue;
      const left = x1 + box.originX;
      const top = y1 + box.originY;
      const at = (i: number) => [x1 + keypoints[i].x * view.width, y1 + keypoints[i].y * view.height];
      const [[lx, ly], [rx, ry]] = [at(0), at(1)];
      const face: Face = {
        x1: left, y1: top, x2: left + box.width, y2: top + box.height, confidence: categories[0].score, eyes: [lx, ly, rx, ry],
      };
      if (keepInWindow(face, window, width, height)) found.push(face);
    }
  }
  return mergeFaces(found, width, height);
}

async function analyse(id: number, image: ImageBitmap): Promise<void> {
  if (!engine) throw new Error("The model has not been loaded.");
  const { model, detector, run } = engine;
  const { width, height } = image;
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser cannot read the picture.");
  const level = params.image.alpha_background;
  context.fillStyle = `rgb(${level} ${level} ${level})`;
  context.fillRect(0, 0, width, height);
  context.drawImage(image, 0, 0);
  image.close();

  const clock = [performance.now()];
  send({ type: "step", id, step: "find" });
  const faces = findFaces(context, detector, width, height);
  clock.push(performance.now());

  send({ type: "step", id, step: "align" });
  const pixels = faces.length ? context.getImageData(0, 0, width, height) : null;
  const crops = faces.map((face) => warp(pixels!, alignMatrix(face.eyes)));
  clock.push(performance.now());

  send({ type: "step", id, step: "score" });
  const results: FaceResult[] = [];
  for (const [i, crop] of crops.entries()) {
    const { logits, cam } = await run(toInput(crop, model.input_size));
    const score = pFake(logits, model.temperature);
    results.push({
      face: faces[i], crop, logits: [logits[0], logits[1]], pFake: score, outcome: outcome(score, model), cam: Float32Array.from(cam),
    });
  }
  clock.push(performance.now());
  const analysis: Analysis = {
    width, height, faces: results,
    timings: { find: clock[1] - clock[0], align: clock[2] - clock[1], score: clock[3] - clock[2] },
  };
  send({ type: "analysis", id, analysis }, results.flatMap((r) => [r.crop.buffer, r.cam.buffer]));
}

/** Score one aligned crop again, for example after damaging it. */
async function score(id: number, crop: Uint8Array): Promise<void> {
  if (!engine) throw new Error("The model has not been loaded.");
  if (crop.length !== CROP_SIZE * CROP_SIZE * 3) throw new Error("A crop must be 320 x 320 RGB.");
  const { logits } = await engine.run(toInput(crop, engine.model.input_size));
  const value = pFake(logits, engine.model.temperature);
  send({ type: "scored", id, pFake: value, outcome: outcome(value, engine.model) });
}

// One request at a time: the sessions are not made for overlapping runs.
let queue: Promise<void> = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<Request>) => {
  queue = queue.then(async () => {
    try {
      if (data.type === "load") await load(data.id, data.base, data.wasmOnly);
      else if (data.type === "analyse") await analyse(data.id, data.image);
      else await score(data.id, data.crop);
    } catch (error) {
      send({ type: "error", id: data.id, message: error instanceof Error ? error.message : String(error) });
    }
  });
};
