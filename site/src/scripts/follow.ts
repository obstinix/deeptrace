import { MAPS, box, eyes, size, view } from "../lib/trace";

const wide = matchMedia("(min-width: 52rem) and (prefers-reduced-motion: no-preference)");
const limit = (value: number) => Math.max(0, Math.min(1, value));
const soft = (value: number) => value * value * (3 - 2 * value);
const part = (t: number, from: number, to: number) => soft(limit((t - from) / (to - from)));
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

interface Line { path: Path2D; length: number }

function line(d: string): Line {
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", d);
  return { path: new Path2D(d), length: path.getTotalLength() };
}

const picture = async (source: string) => {
  const image = new Image();
  image.src = source;
  await image.decode();
  return image;
};

export function follow(section: HTMLElement): void {
  const canvas = section.querySelector("canvas")!;
  const outcome = section.querySelector<HTMLElement>(".outcome")!;
  const needle = outcome.querySelector("b")!;
  const word = outcome.querySelector<HTMLElement>(".answer-word")!;
  const steps = Array.from(section.querySelectorAll<HTMLElement>("li"));
  const score = Number(outcome.dataset.score);
  const sides = box.map(line);
  const rings = eyes.map(({ x, y, path }) => ({ x, y, ...line(path) }));
  let pictures: HTMLImageElement[] | undefined;
  let now = -1;
  let frame = 0;
  let loading = false;

  const aim = () => {
    const middle = innerHeight * 0.52;
    const centres = steps.map((step) => { const { top, height } = step.getBoundingClientRect(); return top + height / 2; });
    if (middle <= centres[0]) return (middle - centres[0]) / (innerHeight * 0.66);
    const at = centres.findIndex((centre, i) => i > 0 && middle <= centre);
    return at < 0 ? steps.length - 1 : at - 1 + (middle - centres[at - 1]) / (centres[at] - centres[at - 1]);
  };

  const trace = (context: CanvasRenderingContext2D, { path, length }: Line, done: number) => {
    if (done <= 0) return;
    context.setLineDash([length * done, length * 2]);
    context.lineWidth = 11;
    context.strokeStyle = "rgb(22 24 23 / 0.5)";
    context.stroke(path);
    context.lineWidth = 6.5;
    context.strokeStyle = "#f5c400";
    context.stroke(path);
  };

  const draw = (t: number) => {
    if (!pictures) return;
    const [photo, crop, maps, heat] = pictures;
    const context = canvas.getContext("2d")!;
    const side = canvas.width;
    const turn = part(t, 0.38, 0.86);
    const arrive = part(t, 1.16, 1.9);
    const leave = part(t, 2.14, 2.5);
    const shown = { x: mix(size / 2, view.x, turn), y: mix(size / 2, view.y, turn), side: mix(size, view.side, turn), angle: view.angle * turn };
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.fillStyle = "#161817";
    context.fillRect(0, 0, side, side);

    context.save();
    context.translate(side / 2, side / 2);
    context.scale(side / shown.side, side / shown.side);
    context.rotate(-shown.angle);
    context.translate(-shown.x, -shown.y);
    context.drawImage(photo, 0, 0, size, size);

    const cut = part(t, 0.14, 0.38);
    if (cut > 0 && turn < 1) {
      context.save();
      context.beginPath();
      context.rect(-size, -size, size * 3, size * 3);
      context.translate(view.x, view.y);
      context.rotate(view.angle);
      context.rect(-view.side / 2, -view.side / 2, view.side, view.side);
      context.fillStyle = `rgb(22 24 23 / ${0.62 * cut})`;
      context.fill("evenodd");
      context.restore();
    }
    const pencil = 1 - part(t, 0.5, 0.86);
    if (pencil > 0) {
      context.globalAlpha = pencil;
      context.lineCap = context.lineJoin = "round";
      sides.forEach((one, i) => trace(context, one, part(t, -0.66 + i * 0.1, -0.5 + i * 0.1)));
      rings.forEach(({ x, y, ...one }, i) => {
        context.save();
        context.translate(x, y);
        trace(context, one, part(t, -0.24 + i * 0.09, -0.1 + i * 0.09));
        context.restore();
      });
    }
    context.restore();

    context.globalAlpha = part(t, 0.86, 1);
    if (context.globalAlpha > 0) context.drawImage(crop, 0, 0, side, side);
    if (leave > 0) {
      context.globalAlpha = 1;
      context.drawImage(heat, 0, 0, side, side);
    }

    const count = MAPS.columns * MAPS.rows;
    const [w, h] = [MAPS.cell / MAPS.columns, MAPS.cell / MAPS.rows];
    context.imageSmoothingEnabled = false;
    context.fillStyle = "#161817";
    for (let i = 0; i < count && arrive > 0 && leave < 1; i++) {
      const [column, row] = [i % MAPS.columns, Math.floor(i / MAPS.columns)];
      const order = (column + row * 1.3) / (MAPS.columns + MAPS.rows * 1.3 - 2.3);
      const inside = limit(arrive * 1.8 - order * 0.8) * (1 - limit(leave * 1.8 - order * 0.8));
      if (inside <= 0) continue;
      const [x, y] = [Math.round((column * side) / MAPS.columns), Math.round((row * side) / MAPS.rows)];
      const gap = Math.max(1, Math.round(side / 260));
      context.globalAlpha = inside;
      context.fillRect(x, y, Math.ceil(side / MAPS.columns), Math.ceil(side / MAPS.rows));
      context.drawImage(maps, (i % MAPS.perRow) * MAPS.pitch + column * w, Math.floor(i / MAPS.perRow) * MAPS.pitch + row * h, w, h,
        x, y, Math.round(((column + 1) * side) / MAPS.columns) - x - (column < MAPS.columns - 1 ? gap : 0), Math.round(((row + 1) * side) / MAPS.rows) - y - (row < MAPS.rows - 1 ? gap : 0));
    }
    context.globalAlpha = 1;

    outcome.style.opacity = String(part(t, 2.2, 2.45));
    needle.style.left = `${score * 100 * part(t, 2.4, 2.82)}%`;
    word.style.opacity = t > 2.8 ? "1" : "0";
  };

  const tick = () => {
    frame = 0;
    const target = aim();
    now += (target - now) * 0.2;
    if (Math.abs(target - now) < 0.002) now = target;
    const nearest = Math.max(0, Math.min(steps.length - 1, Math.round(target)));
    steps.forEach((step, i) => step.toggleAttribute("data-now", i === nearest));
    draw(now);
    if (now !== target) request();
  };
  const request = () => { frame ||= requestAnimationFrame(tick); };
  const fit = () => {
    const pixels = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
    if (!pixels) return;
    if (canvas.width !== pixels) canvas.width = canvas.height = pixels;
    request();
  };
  const load = () => {
    if (loading || !wide.matches) return;
    loading = true;
    const { photo, crop, maps, heat } = canvas.dataset;
    Promise.all([photo!, crop!, maps!, heat!].map(picture)).then((all) => { pictures = all; now = aim(); fit(); }, () => { loading = false; });
  };

  new ResizeObserver(fit).observe(canvas);
  new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    load();
    request();
  }, { rootMargin: "60% 0px" }).observe(section);
  wide.addEventListener("change", load);
  addEventListener("scroll", () => {
    const { top, bottom } = section.getBoundingClientRect();
    if (wide.matches && top < innerHeight && bottom > 0) request();
  }, { passive: true });
}
