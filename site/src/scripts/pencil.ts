import { loop, underline } from "../lib/stroke";

const SPACE = "http://www.w3.org/2000/svg";
const calm = matchMedia("(prefers-reduced-motion: reduce)");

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
  path.setAttribute("d", target.dataset.pencil === "under" ? underline(width, height - inset * 2, seed) : loop(width, height, seed, Number(target.dataset.round ?? 0.42)));
  svg.append(path);
  const strokes = [path];
  if (target.dataset.round) {
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("preserveAspectRatio", "none");
    svg.style.width = svg.style.height = `calc(100% + ${inset * 2}px)`;
    const shade = path.cloneNode() as SVGPathElement;
    shade.setAttribute("class", "shade");
    svg.prepend(shade);
    strokes.push(shade);
  }
  target.append(svg);
  marks.set(target, svg);
  if (calm.matches) return;
  const length = path.getTotalLength();
  for (const stroke of strokes) {
    stroke.style.strokeDasharray = `${length}`;
    stroke.animate([{ strokeDashoffset: length }, { strokeDashoffset: 0 }], { duration: target.dataset.round ? 320 : 250, easing: "cubic-bezier(0.4, 0.1, 0.3, 1)" });
  }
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
