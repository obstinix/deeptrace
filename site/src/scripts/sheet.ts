import { LABELS, counted, machine, open, yours } from "../lib/verdict";
import { draw, lift } from "./pencil";
import { ready } from "./ready";

const calm = matchMedia("(prefers-reduced-motion: reduce)");
const SPACE = "http://www.w3.org/2000/svg";
const WAVE = 1200;
const BREAK = 420;
const ZOOM = 2.5;

interface Frame {
  item: HTMLElement;
  button: HTMLButtonElement;
  face: HTMLElement;
  image: HTMLImageElement;
  label: HTMLElement;
  small?: HTMLCanvasElement;
  large?: HTMLImageElement;
  sharp?: boolean;
  broken?: Broken;
  focus: number;
  want: number;
  at: number;
}
interface Broken { canvas: HTMLCanvasElement; levels: HTMLCanvasElement[]; columns: number; rows: number }

const limit = (value: number) => Math.max(0, Math.min(1, value));
const soft = (value: number) => value * value * (3 - 2 * value);

function covered(side: number, width: number, height: number) {
  const scale = Math.max(width, height) / side;
  const [w, h] = [width / scale, height / scale];
  return { x: (side - w) * 0.5, y: (side - h) * 0.42, w, h };
}

function whole(frame: Frame): HTMLCanvasElement | undefined {
  if (frame.small || !frame.image.complete || !frame.image.naturalWidth) return frame.small;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = Number(/-(\d+)\.webp$/.exec(frame.image.currentSrc)?.[1] ?? 168);
  canvas.getContext("2d")!.drawImage(frame.image, 0, 0, canvas.width, canvas.height);
  return (frame.small = canvas);
}

function shrink(source: CanvasImageSource, from: { x: number; y: number; w: number; h: number }, width: number, height: number): HTMLCanvasElement {
  let [w, h] = [Math.max(width, Math.round(from.w)), Math.max(height, Math.round(from.h))];
  const canvas = (cw: number, ch: number) => Object.assign(document.createElement("canvas"), { width: cw, height: ch });
  let step = canvas(w, h);
  step.getContext("2d")!.drawImage(source, from.x, from.y, from.w, from.h, 0, 0, w, h);
  while (w > width || h > height) {
    [w, h] = [Math.max(width, w >> 1), Math.max(height, h >> 1)];
    const half = canvas(w, h);
    half.getContext("2d")!.drawImage(step, 0, 0, w, h);
    step = half;
  }
  return step;
}

export function play(game: HTMLElement): void {
  const proof = game.querySelector<HTMLElement>(".proof")!;
  const lens = game.querySelector<HTMLCanvasElement>(".lens")!;
  const count = game.querySelector<HTMLElement>(".count")!;
  const verdict = game.querySelector<HTMLElement>(".verdict")!;
  const show = game.querySelector<HTMLButtonElement>(".show")!;
  const again = game.querySelector<HTMLButtonElement>(".again")!;
  const before = game.querySelector<HTMLElement>(".before")!;
  const after = game.querySelector<HTMLElement>(".after")!;
  const secrets = open(game.dataset.key!);
  const frames: Frame[] = Array.from(proof.querySelectorAll<HTMLElement>("li"), (item) => ({
    item, button: item.querySelector("button")!, face: item.querySelector<HTMLElement>(".face")!, image: item.querySelector("img")!, label: item.querySelector<HTMLElement>(".label")!, focus: 0, want: 0, at: 0,
  }));
  const circled = new Set<Frame>();
  let shown = false;
  let started = 0;
  let wave = 0;
  let last = 0;
  let held: Frame | undefined;

  for (const [i, frame] of frames.entries()) {
    if (frame.image.complete) continue;
    frame.image.addEventListener("load", () => {
      if (!calm.matches) frame.image.animate([{ opacity: 0.06 }, { opacity: 1 }], { duration: 640, easing: "cubic-bezier(0.3, 0.1, 0.4, 1)" });
      if (!shown || !secrets[i].kind) return;
      frame.broken = prepare(frame);
      paint(frame);
    }, { once: true });
  }

  const prepare = (frame: Frame): Broken | undefined => {
    const { face } = frame;
    const picture = whole(frame);
    if (!picture) return undefined;
    const [width, height] = [face.clientWidth, face.clientHeight];
    const ratio = Math.min(devicePixelRatio, 2);
    const canvas = frame.broken?.canvas ?? document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const columns = Math.max(8, Math.round(width / 15));
    const rows = Math.max(6, Math.round((columns * height) / width));
    const from = covered(picture.width, width, height);
    const levels = [4, 2, 1].map((n) => shrink(picture, from, columns * n, rows * n));
    if (!canvas.isConnected) face.append(canvas);
    return { canvas, levels, columns, rows };
  };

  const paint = (frame: Frame) => {
    const { broken, focus } = frame;
    if (!broken) return;
    const { canvas, levels, columns, rows } = broken;
    const context = canvas.getContext("2d")!;
    const cell = [canvas.width / columns, canvas.height / rows];
    context.clearRect(0, 0, canvas.width, canvas.height);
    const put = (level: number, x: number, y: number, alpha: number, smooth: boolean) => {
      const n = levels[level].width / columns;
      const [left, top] = [Math.floor(x * cell[0]), Math.floor(y * cell[1])];
      context.globalAlpha = alpha;
      context.imageSmoothingEnabled = smooth;
      context.drawImage(levels[level], x * n, y * n, n, n, left, top, Math.ceil((x + 1) * cell[0]) - left, Math.ceil((y + 1) * cell[1]) - top);
    };
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < columns; x++) {
        const across = (x / columns + (y / rows) * 0.5) / 1.5;
        const away = Math.hypot(x / columns - 0.5, y / rows - 0.45);
        const q = limit((wave - frame.at - across * 260) / BREAK) * (1 - limit(focus * 1.7 - away));
        if (q <= 0) continue;
        if (q < 0.35) put(0, x, y, q / 0.35, true);
        else if (q < 0.6) {
          put(0, x, y, 1, true);
          put(1, x, y, (q - 0.35) / 0.25, false);
        } else {
          put(1, x, y, 1, false);
          if (q > 0.72) put(2, x, y, Math.min(1, (q - 0.72) / 0.2), false);
        }
      }
    }
    context.globalAlpha = 1;
  };

  const settle = () => {
    for (const [i, frame] of frames.entries()) {
      const passed = wave > frame.at + 240;
      frame.label.classList.toggle("seen", passed);
      if (passed && secrets[i].caught && !frame.button.querySelector(".corner")) {
        const corner = document.createElementNS(SPACE, "svg");
        corner.setAttribute("class", "corner");
        corner.setAttribute("viewBox", "0 0 18 18");
        corner.setAttribute("aria-hidden", "true");
        corner.innerHTML = '<path d="M17 1v16H1z"></path>';
        frame.button.append(corner);
      }
    }
    if (wave < WAVE + BREAK || game.dataset.shown !== undefined) return;
    const all = secrets.map((secret, i) => ({ ...secret, circled: circled.has(frames[i]) }));
    const fakes = all.filter(({ kind }) => kind > 0);
    const caught = fakes.filter((face) => face.caught);
    const text = document.createElement("span");
    const first = document.createElement("strong");
    first.textContent = yours({ invented: fakes.length, people: all.length - fakes.length, found: fakes.filter((face) => face.circled).length, accused: all.filter((face) => !face.kind && face.circled).length });
    text.append(first, ` ${machine({ invented: fakes.length, caught: caught.length, learned: caught.filter(({ kind }) => kind === 1).length, leftOut: Number(game.dataset.leftOut) })}`);
    after.inert = false;
    game.dataset.shown = "";
    before.inert = true;
    verdict.replaceChildren(text);
    again.focus({ preventScroll: true });
  };

  let running = 0;
  const tick = (now: number) => {
    running = 0;
    if (!shown) return;
    const passed = calm.matches ? Infinity : now - last;
    last = now;
    wave = calm.matches ? WAVE + BREAK * 2 : Math.min(WAVE + BREAK * 2, now - started);
    let moving = wave < WAVE + BREAK * 2;
    for (const frame of frames) {
      if (!frame.broken) continue;
      const step = passed / 260;
      const gone = frame.want - frame.focus;
      frame.focus += Math.sign(gone) * Math.min(Math.abs(gone), step);
      if (frame.focus !== frame.want) moving = true;
      if (moving || gone) paint(frame);
    }
    settle();
    if (pointer.on) request();
    if (moving) run();
  };
  const run = () => {
    if (running) return;
    last = performance.now();
    running = requestAnimationFrame(tick);
  };

  const reveal = () => {
    if (shown) return;
    shown = true;
    const box = proof.getBoundingClientRect();
    for (const [i, frame] of frames.entries()) {
      const own = frame.face.getBoundingClientRect();
      const across = ((own.left - box.left) / box.width + ((own.top - box.top) / box.height) * 0.45) / 1.35;
      frame.at = across * WAVE;
      frame.label.textContent = LABELS[secrets[i].kind];
      frame.button.setAttribute("aria-label", `${frame.image.alt}: ${secrets[i].kind ? `made by ${LABELS[secrets[i].kind]}` : "a real person"}${secrets[i].caught ? ", caught by DeepTrace" : ""}`);
      if (secrets[i].kind) frame.broken = prepare(frame);
    }
    started = performance.now();
    wave = 0;
    show.disabled = true;
    look(held);
    run();
    if (calm.matches) tick(started);
  };

  const restart = () => {
    shown = false;
    cancelAnimationFrame(running);
    running = 0;
    wave = 0;
    for (const frame of frames) {
      if (circled.has(frame)) lift(frame.button);
      frame.button.setAttribute("aria-pressed", "false");
      frame.button.removeAttribute("aria-label");
      frame.button.querySelector(".corner")?.remove();
      frame.label.classList.remove("seen");
      frame.label.textContent = "";
      frame.focus = frame.want = 0;
      const canvas = frame.broken?.canvas;
      frame.broken = undefined;
      if (canvas) {
        if (calm.matches) canvas.remove();
        else canvas.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 250, easing: "ease-out" }).finished.then(() => canvas.remove(), () => canvas.remove());
      }
    }
    circled.clear();
    count.textContent = counted(0);
    delete game.dataset.shown;
    before.inert = false;
    after.inert = true;
    verdict.replaceChildren();
    show.disabled = false;
    show.focus({ preventScroll: true });
  };

  const look = (frame?: Frame) => {
    held = frame;
    if (!shown) return;
    for (const one of frames) {
      const want = one === frame ? 1 : 0;
      if (one.want === want) continue;
      one.want = want;
      run();
    }
    if (calm.matches) tick(performance.now());
  };

  const toggle = (frame: Frame) => {
    if (circled.delete(frame)) lift(frame.button);
    else {
      circled.add(frame);
      draw(frame.button);
    }
    frame.button.setAttribute("aria-pressed", String(circled.has(frame)));
    count.textContent = counted(circled.size);
  };

  const columns = () => getComputedStyle(frames[0].item.parentElement!).gridTemplateColumns.split(" ").length;
  const roam = (frame: Frame) => { for (const one of frames) one.button.tabIndex = one === frame ? 0 : -1; };
  roam(frames[0]);
  for (const [i, frame] of frames.entries()) {
    let tapped = false;
    frame.button.addEventListener("pointerdown", (event) => { tapped = event.pointerType === "touch"; });
    frame.button.addEventListener("click", () => {
      if (!shown) toggle(frame);
      else if (tapped) look(held === frame ? undefined : frame);
    });
    frame.button.addEventListener("focus", () => {
      roam(frame);
      if (frame.button.matches(":focus-visible")) look(frame);
    });
    frame.button.addEventListener("blur", () => { if (held === frame && !pointer.on) look(undefined); });
    frame.button.addEventListener("keydown", (event) => {
      const wide = columns();
      const to = { ArrowLeft: i - 1, ArrowRight: i + 1, ArrowUp: i - wide, ArrowDown: i + wide, Home: 0, End: frames.length - 1 }[event.key];
      if (to === undefined) return;
      event.preventDefault();
      frames[to]?.button.focus();
    });
  }
  show.addEventListener("click", reveal);
  again.addEventListener("click", restart);

  const pointer = { on: false, x: 0, y: 0, tx: 0, ty: 0, frame: 0 };
  const glass = lens.getContext("2d")!;
  const request = () => { pointer.frame ||= requestAnimationFrame(magnify); };
  const magnify = () => {
    pointer.frame = 0;
    if (!pointer.on) return;
    const ease = calm.matches ? 1 : 0.24;
    pointer.x += (pointer.tx - pointer.x) * ease;
    pointer.y += (pointer.ty - pointer.y) * ease;
    const size = lens.clientWidth;
    const pixels = Math.round(size * Math.min(devicePixelRatio, 2));
    if (lens.width !== pixels) lens.width = lens.height = pixels;
    lens.style.transform = `translate(${pointer.x - size / 2}px, ${pointer.y - size / 2}px)`;
    const scale = (pixels / size) * ZOOM;
    const reach = size / 2 / ZOOM;
    glass.setTransform(1, 0, 0, 1, 0, 0);
    glass.fillStyle = "#161817";
    glass.fillRect(0, 0, pixels, pixels);
    glass.setTransform(scale, 0, 0, scale, pixels / 2 - pointer.x * scale, pixels / 2 - pointer.y * scale);
    const origin = proof.getBoundingClientRect();
    for (const frame of frames) {
      const box = frame.face.getBoundingClientRect();
      const [left, top] = [box.left - origin.left, box.top - origin.top];
      if (left > pointer.x + reach || left + box.width < pointer.x - reach || top > pointer.y + reach || top + box.height < pointer.y - reach) continue;
      if (!frame.large) {
        const large = new Image();
        frame.large = large;
        large.src = frame.image.src.replace(/-\d+\.webp$/, ".jpg");
        void large.decode().then(() => { frame.sharp = true; request(); }, () => undefined);
      }
      const image = frame.sharp ? frame.large : whole(frame);
      if (!image) continue;
      const from = covered(image.width, box.width, box.height);
      glass.imageSmoothingEnabled = image !== frame.large || scale * (box.width / from.w) < 1;
      glass.drawImage(image, from.x, from.y, from.w, from.h, left, top, box.width, box.height);
      if (frame.broken && frame.want === 0) {
        glass.imageSmoothingEnabled = false;
        glass.drawImage(frame.broken.canvas, left, top, box.width, box.height);
      }
    }
    if (Math.abs(pointer.tx - pointer.x) + Math.abs(pointer.ty - pointer.y) > 0.2) request();
  };
  const dim = (x?: number, y?: number) => {
    const boxes = frames.map(({ face }) => face.getBoundingClientRect());
    frames.forEach(({ face }, i) => {
      const box = boxes[i];
      if (x === undefined || y === undefined) return void face.style.removeProperty("--near");
      const away = Math.hypot(Math.max(0, box.left - x, x - box.right), Math.max(0, box.top - y, y - box.bottom)) / box.width;
      face.style.setProperty("--near", (1 - 0.52 * soft(limit(away / 2.6))).toFixed(3));
    });
  };
  const list = proof.querySelector("ol")!;
  let waiting = 0;
  proof.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch") return;
    const box = proof.getBoundingClientRect();
    [pointer.tx, pointer.ty] = [event.clientX - box.left, event.clientY - box.top];
    if (!pointer.on) {
      pointer.on = true;
      [pointer.x, pointer.y] = [pointer.tx, pointer.ty];
      lens.hidden = false;
      requestAnimationFrame(() => lens.classList.toggle("on", pointer.on));
    }
    const under = frames.find(({ item }) => item.contains(event.target as Node));
    if (under !== held) look(under);
    waiting ||= requestAnimationFrame(() => { waiting = 0; if (pointer.on) dim(event.clientX, event.clientY); });
    request();
  });
  proof.addEventListener("pointerleave", (event) => {
    if (event.pointerType === "touch") return;
    pointer.on = false;
    lens.classList.remove("on");
    dim();
    look(undefined);
  });
  new ResizeObserver(() => {
    if (!shown) return;
    for (const frame of frames) {
      if (!frame.broken) continue;
      frame.broken = prepare(frame);
      paint(frame);
    }
  }).observe(list);

  const early = () => {
    const one = frames.find((frame) => !frame.small && frame.image.complete);
    if (!one || !whole(one)) return;
    setTimeout(early, 30);
  };
  addEventListener("load", () => setTimeout(early, 300));
  if (document.readyState === "complete") early();
  ready(game);
}
