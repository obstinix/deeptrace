// The page's side of the engine worker.
import type { Analysis, ModelInfo, Outcome, Reply, Request, Step } from "./protocol";

export const MAX_PIXELS = 50_000_000;

export interface Loaded {
  model: ModelInfo;
  backend: "webgpu" | "wasm";
  cached: boolean;
}
interface Listeners {
  onProgress?: (loaded: number, total: number) => void;
  onStep?: (step: Step) => void;
}
interface Waiting extends Listeners {
  resolve: (value: never) => void;
  reject: (error: Error) => void;
}
type Unnumbered<T> = T extends { id: number } ? Omit<T, "id"> : never;

export class Engine {
  #worker!: Worker;
  #waiting = new Map<number, Waiting>();
  #next = 1;
  #loading?: Promise<Loaded>;

  constructor() {
    this.#start();
  }

  #start(): void {
    this.#worker = new Worker(new URL("../workers/engine.worker.ts", import.meta.url), { type: "module" });
    this.#worker.onmessage = ({ data }: MessageEvent<Reply>) => this.#receive(data);
    this.#worker.onerror = (event) => {
      for (const { reject } of this.#waiting.values()) reject(new Error(event.message || "The examination stopped unexpectedly."));
      this.#waiting.clear();
      this.#loading = undefined;
    };
  }

  #receive(reply: Reply): void {
    const waiting = this.#waiting.get(reply.id);
    if (!waiting) return;
    if (reply.type === "progress") return waiting.onProgress?.(reply.loaded, reply.total);
    if (reply.type === "step") return waiting.onStep?.(reply.step);
    this.#waiting.delete(reply.id);
    if (reply.type === "error") waiting.reject(new Error(reply.message));
    else waiting.resolve((reply.type === "analysis" ? reply.analysis : reply) as never);
  }

  #ask<T>(request: Unnumbered<Request>, listeners: Listeners = {}, transfer: Transferable[] = []): Promise<T> {
    const id = this.#next++;
    return new Promise<T>((resolve, reject) => {
      this.#waiting.set(id, { ...listeners, resolve: resolve as (value: never) => void, reject });
      this.#worker.postMessage({ ...request, id }, transfer);
    });
  }

  /** Downloads the model once. Later calls return the same promise, unless it failed. */
  load(listeners: Listeners = {}): Promise<Loaded> {
    if (typeof OffscreenCanvas === "undefined") {
      return Promise.reject(new Error("This browser is too old to examine photos. Safari 17 or a current Chrome, Edge or Firefox can."));
    }
    const base = new URL(import.meta.env.BASE_URL.replace(/\/?$/, "/"), location.href).href;
    // ?backend=wasm turns WebGPU off, for tests and for visitors whose graphics driver misbehaves
    const wasmOnly = new URLSearchParams(location.search).get("backend") === "wasm";
    this.#loading ??= this.#ask<Loaded>({ type: "load", base, wasmOnly }, listeners).catch((error) => {
      // Start again with a clean worker, so that nothing half loaded is left behind
      this.#loading = undefined;
      this.#worker.terminate();
      this.#start();
      throw error;
    });
    return this.#loading;
  }

  async analyse(source: Blob | ImageBitmap, listeners: Listeners = {}): Promise<Analysis> {
    await this.load(listeners);
    const image = source instanceof ImageBitmap ? source : await decode(source);
    return this.#ask<Analysis>({ type: "analyse", image }, listeners, [image]);
  }

  async score(crop: Uint8Array): Promise<{ pFake: number; outcome: Outcome | null }> {
    await this.load();
    return this.#ask({ type: "score", crop });
  }
}

/** Decode as the Python code does: upright, and without colour profile conversion. */
export async function decode(file: Blob): Promise<ImageBitmap> {
  let image: ImageBitmap;
  try {
    image = await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none", premultiplyAlpha: "none" });
  } catch {
    throw new Error("This file could not be read as a picture. JPEG, PNG and WebP work.");
  }
  if (image.width * image.height > MAX_PIXELS) {
    image.close();
    throw new Error("This picture is too large. The limit is 50 megapixels.");
  }
  return image;
}
