import { ready } from "./ready";

export function strips(section: HTMLElement): void {
  const frame = section.querySelector<HTMLElement>(".strips")!;
  const portrait = section.querySelector<HTMLElement>(".portrait")!;
  const names = Array.from(section.querySelectorAll<HTMLButtonElement>(".names button"));
  const words = Array.from(section.querySelectorAll<HTMLElement>(".meaning p"));
  const stacked = matchMedia("(max-width: 52rem)");
  let opened = -1;
  let edges = names.map((_, i) => i * 20);

  const open = (which: number) => {
    if (which === opened || which < 0) return;
    opened = which;
    const thin = stacked.matches ? 12 : 11;
    edges = names.map((_, i) => i * thin + (i > which ? 100 - thin * names.length : 0));
    edges.forEach((edge, i) => frame.style.setProperty(`--at-${i}`, `${edge}%`));
    names.forEach((name, i) => name.setAttribute("aria-expanded", String(i === which)));
    for (const word of words) word.hidden = word.dataset.of !== names[which].dataset.lens;
  };
  const under = (event: PointerEvent | MouseEvent) => {
    const box = portrait.getBoundingClientRect();
    const at = stacked.matches ? (event.clientY - box.top) / box.height : (event.clientX - box.left) / box.width;
    return edges.findLastIndex((edge) => at * 100 >= edge);
  };

  portrait.addEventListener("pointermove", (event) => { if (event.pointerType !== "touch") open(under(event)); });
  portrait.addEventListener("click", (event) => open(under(event)));
  names.forEach((name, i) => {
    name.addEventListener("click", () => open(i));
    name.addEventListener("focus", () => { if (name.matches(":focus-visible")) open(i); });
    name.addEventListener("pointerenter", (event) => { if (event.pointerType !== "touch") open(i); });
  });
  stacked.addEventListener("change", () => {
    const which = opened;
    opened = -1;
    open(which);
  });
  section.querySelector(".own")!.addEventListener("click", () => {
    const lens = names[opened]?.dataset.lens;
    if (!lens) return;
    if (window.handover) window.handover.lens = lens as never;
    else dispatchEvent(new CustomEvent("choose-lens", { detail: lens }));
  });
  ready(section);
}
