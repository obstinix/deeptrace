export function edges(): void {
  for (const type of ["pointerover", "pointerout"] as const) document.addEventListener(type, (event) => {
    const button = event.target instanceof Element ? event.target.closest<HTMLElement>(".button.primary") : null;
    if (!button || event.pointerType === "touch" || (event.relatedTarget instanceof Node && button.contains(event.relatedTarget))) return;
    const { left, width } = button.getBoundingClientRect();
    button.style.setProperty("--side", event.clientX < left + width / 2 ? "0%" : "100%");
  });
}

export function film(box: HTMLElement): void {
  const video = box.querySelector("video")!;
  const button = box.querySelector("button")!;
  if (!matchMedia("(hover: hover)").matches) return;
  video.controls = false;
  video.tabIndex = -1;
  box.dataset.covered = "";
  const uncover = () => {
    delete box.dataset.covered;
    video.controls = true;
    video.removeAttribute("tabindex");
  };
  button.addEventListener("click", () => {
    uncover();
    video.focus();
    void video.play().catch(() => undefined);
  });
  video.addEventListener("click", () => { if (box.dataset.covered !== undefined) button.click(); });
}
