export const MAX_SECONDS = 60;
export const MAX_FRAMES = 60;
const MAX_SIDE = 1920;

export interface Still {
  time: number;
  canvas: HTMLCanvasElement;
}

function happens(video: HTMLVideoElement, event: string, seconds = 15): Promise<void> {
  return new Promise((resolve, reject) => {
    const finish = (error?: Error) => {
      clearTimeout(timer);
      video.removeEventListener(event, good);
      video.removeEventListener("error", bad);
      if (error) reject(error);
      else resolve();
    };
    const good = () => finish();
    const bad = () => finish(new Error("This video could not be opened. MP4 (H.264) and WebM work in most browsers."));
    const timer = setTimeout(() => finish(new Error("This video stopped responding while its frames were read.")), seconds * 1000);
    video.addEventListener(event, good);
    video.addEventListener("error", bad);
  });
}

async function seek(video: HTMLVideoElement, time: number): Promise<void> {
  const ready = happens(video, "seeked");
  video.currentTime = time;
  await ready;
}

const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function painted(context: CanvasRenderingContext2D): boolean {
  const { width, height } = context.canvas;
  const { data } = context.getImageData(0, height >> 1, width, 1);
  for (let i = 3; i < data.length; i += 4) if (data[i] > 0) return true;
  return false;
}

export function frameTimes(duration: number): number[] {
  const length = Math.min(duration, MAX_SECONDS);
  const count = Math.max(1, Math.min(MAX_FRAMES, Math.ceil(length * 2)));
  return Array.from({ length: count }, (_, i) => ((i + 0.5) * length) / count);
}

export class VideoReader {
  #video = document.createElement("video");
  #url: string;
  duration = 0;

  constructor(file: Blob) {
    this.#url = URL.createObjectURL(file);
    Object.assign(this.#video, { muted: true, playsInline: true, preload: "auto" });
    this.#video.setAttribute("aria-hidden", "true");
    this.#video.style.cssText = "position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none";
    document.body.append(this.#video);
  }

  async open(): Promise<void> {
    const ready = happens(this.#video, "loadeddata");
    this.#video.src = this.#url;
    await ready;
    if (!Number.isFinite(this.#video.duration)) await seek(this.#video, 1e7);
    this.duration = Number.isFinite(this.#video.duration) ? this.#video.duration : this.#video.currentTime;
    if (!this.#video.videoWidth || !(this.duration > 0)) throw new Error("This file has no picture track.");
  }

  async still(time: number): Promise<Still> {
    await seek(this.#video, time);
    const { videoWidth: w, videoHeight: h } = this.#video;
    const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    const context = canvas.getContext("2d", { willReadFrequently: true })!;
    for (let attempt = 0; attempt < 25; attempt++) {
      context.drawImage(this.#video, 0, 0, canvas.width, canvas.height);
      if (painted(context)) return { time, canvas };
      if (attempt === 5) await this.#video.play().then(() => this.#video.pause(), () => undefined);
      await pause(40);
    }
    throw new Error("This browser opened the video but does not hand out its frames. Try Chrome, Edge or Firefox.");
  }

  close(): void {
    this.#video.removeAttribute("src");
    this.#video.load();
    this.#video.remove();
    URL.revokeObjectURL(this.#url);
  }
}
