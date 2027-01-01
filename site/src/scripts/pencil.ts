const SPACE = "http://www.w3.org/2000/svg";
const calm = matchMedia("(prefers-reduced-motion: reduce)");

function random(seed: number): () => number {
  let state = seed * 2654435761;
  return () => {
    state = Math.imul(state ^ (state >>> 15), 2246822519) + 0x9e3779b9;
    return ((state ^ (state >>> 13)) >>> 0) / 4294967296;
  };
}

function smooth(points: number[][]): string {
  return points.reduce((path, [x, y], i) => {
    if (i === 0) return `M${x.toFixed(1)} ${y.toFixed(1)}`;
    const [px, py] = points[i - 1];
    return `${path}Q${px.toFixed(1)} ${py.toFixed(1)} ${((px + x) / 2).toFixed(1)} ${((py + y) / 2).toFixed(1)}`;
  }, "");
}

export function loop(width: number, height: number, seed: number): string {
  const next = random(seed + 1);
  const start = -2.5 + next() * 0.9;
  const turn = Math.PI * 2 + 0.35 + next() * 0.45;
  const [a, b, c] = [next() * 6, next() * 6, 1 + next() * 2];
  const steps = 44;
  const power = 0.42;
  return smooth(Array.from({ length: steps + 1 }, (_, i) => {
    const t = start + (i / steps) * turn;
    const drift = 1 + (i / steps) * 0.02;
    const wobble = 1.6 * Math.sin(t * 2 + a) + c * Math.sin(t * 3 + b);
    const round = (value: number) => Math.sign(value) * Math.abs(value) ** power;
    return [
      width / 2 + (width / 2 + wobble) * round(Math.cos(t)) * drift,
      height / 2 + (height / 2 + wobble * 0.7) * round(Math.sin(t)) * drift,
    ];
  }));
}

export function underline(width: number, height: number, seed: number): string {
  const next = random(seed + 1);
  const [a, b] = [next() * 6, 1 + next() * 1.4];
  const steps = 16;
  return smooth(Array.from({ length: steps + 1 }, (_, i) => {
    const x = -2 + (i / steps) * (width + 5);
    return [x, height + 1 + b * Math.sin(i / 3 + a) - (i / steps) * 2];
  }));
}

const marks = new WeakMap<Element, SVGSVGElement>();
let count = 0;

export function draw(target: HTMLElement): void {
  if (marks.has(target)) return;
  const inset = Number(target.dataset.inset ?? 4);
  const [width, height] = [target.offsetWidth + inset * 2, target.offsetHeight + inset * 2];
  const svg = document.createElementNS(SPACE, "svg");
  svg.setAttribute("class", "pencil-layer");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(height));
  svg.style.left = svg.style.top = `${-inset}px`;
  const path = document.createElementNS(SPACE, "path");
  const seed = count++ % 7;
  path.setAttribute("d", target.dataset.pencil === "under" ? underline(width, height - inset * 2, seed) : loop(width, height, seed));
  svg.append(path);
  target.append(svg);
  marks.set(target, svg);
  if (calm.matches) return;
  const length = path.getTotalLength();
  path.style.strokeDasharray = `${length}`;
  path.animate([{ strokeDashoffset: length }, { strokeDashoffset: 0 }], { duration: 250, easing: "cubic-bezier(0.4, 0.1, 0.3, 1)" });
}

export function lift(target: HTMLElement): void {
  const svg = marks.get(target);
  if (!svg) return;
  marks.delete(target);
  svg.classList.add("lifted");
  setTimeout(() => svg.remove(), calm.matches ? 0 : 260);
}

const closest = (event: Event) => (event.target instanceof Element ? event.target.closest<HTMLElement>("[data-pencil]") : null);

export function listen(): void {
  document.addEventListener("pointerover", (event) => {
    const target = closest(event);
    if (target && event.pointerType !== "touch") draw(target);
  });
  document.addEventListener("pointerout", (event) => {
    const target = closest(event);
    if (target && !(event.relatedTarget instanceof Node && target.contains(event.relatedTarget)) && !target.matches(":focus-within")) lift(target);
  });
  document.addEventListener("focusin", (event) => {
    const target = closest(event);
    if (target && event.target instanceof Element && event.target.matches(":focus-visible")) draw(target);
  });
  document.addEventListener("focusout", (event) => {
    const target = closest(event);
    if (target && !target.matches(":hover")) lift(target);
  });
}
