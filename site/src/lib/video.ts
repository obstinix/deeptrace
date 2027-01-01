// Takes still frames from a video on this device. Nothing is uploaded.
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

/** Two frames per second, at most 60, evenly spaced over the first 60 seconds. */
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
  }

  async open(): Promise<void> {
    const ready = happens(this.#video, "loadeddata");
    this.#video.src = this.#url;
    await ready;
    if (!Number.isFinite(this.#video.duration)) await seek(this.#video, 1e7); // browser recordings do not state their length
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
    canvas.getContext("2d", { willReadFrequently: true })!.drawImage(this.#video, 0, 0, canvas.width, canvas.height);
    return { time, canvas };
  }

  close(): void {
    this.#video.removeAttribute("src");
    this.#video.load();
    URL.revokeObjectURL(this.#url);
  }
}
