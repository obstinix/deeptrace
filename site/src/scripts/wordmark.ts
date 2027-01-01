const TEXT = "DeepTrace";
const calm = matchMedia("(prefers-reduced-motion: reduce)");

export function wordmark(canvas: HTMLCanvasElement): void {
  const context = canvas.getContext("2d");
  if (!context) return;
  const sharp = document.createElement("canvas");
  const coarse = document.createElement("canvas");
  const view = { x: 0, y: 0, tx: 0, ty: 0, size: 0, want: 0, focus: 0, frame: 0 };
  const touch = matchMedia("(hover: none)").matches;
  let radius = 0;

  const render = () => {
    view.frame = 0;
    const ease = calm.matches ? 1 : 0.2;
    view.x += (view.tx - view.x) * ease;
    view.y += (view.ty - view.y) * ease;
    view.size += (view.want - view.size) * ease;
    const { width, height } = canvas;
    context.clearRect(0, 0, width, height);
    context.globalAlpha = 1;
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.globalAlpha = 1 - view.focus;
    context.drawImage(coarse, 0, 0, width, height);
    context.globalAlpha = view.focus;
    if (view.focus > 0) context.drawImage(sharp, 0, 0);
    context.globalAlpha = 1;
    if (view.size > 0.01) {
      const reach = radius * view.size;
      context.save();
      context.beginPath();
      context.arc(view.x, view.y, reach, 0, Math.PI * 2);
      context.clip();
      context.fillStyle = getComputedStyle(canvas).getPropertyValue("--paper");
      context.fillRect(0, 0, width, height);
      context.drawImage(sharp, 0, 0);
      context.restore();
      context.beginPath();
      context.arc(view.x, view.y, reach, 0, Math.PI * 2);
      context.lineWidth = 1.5 * devicePixelRatio;
      context.strokeStyle = getComputedStyle(canvas).color;
      context.stroke();
    }
    const moving = Math.abs(view.tx - view.x) + Math.abs(view.ty - view.y) > 0.5 || Math.abs(view.want - view.size) > 0.005;
    if (moving) request();
  };
  const request = () => { view.frame ||= requestAnimationFrame(render); };

  const prepare = () => {
    const ratio = Math.min(devicePixelRatio, 2);
    const box = canvas.getBoundingClientRect();
    if (!box.width) return;
    canvas.width = sharp.width = Math.round(box.width * ratio);
    canvas.height = sharp.height = Math.round(box.height * ratio);
    radius = Math.min(canvas.height * 0.34, 150 * ratio);
    const ink = sharp.getContext("2d")!;
    const style = getComputedStyle(canvas);
    const font = (size: number) => `660 ${size}px ${style.fontFamily}`;
    ink.font = font(100);
    const measured = ink.measureText(TEXT);
    const size = Math.min((100 * canvas.width * 0.95) / (measured.actualBoundingBoxRight + measured.actualBoundingBoxLeft), canvas.height * 1.08);
    ink.font = font(size);
    ink.fillStyle = style.color;
    ink.textBaseline = "alphabetic";
    const exact = ink.measureText(TEXT);
    ink.fillText(TEXT, exact.actualBoundingBoxLeft + (canvas.width - exact.actualBoundingBoxRight - exact.actualBoundingBoxLeft) / 2,
      (canvas.height + exact.actualBoundingBoxAscent - exact.actualBoundingBoxDescent) / 2);
    const cells = Math.max(48, Math.round(box.width / 15));
    coarse.width = cells;
    coarse.height = Math.max(6, Math.round((cells * canvas.height) / canvas.width));
    const rough = coarse.getContext("2d")!;
    rough.imageSmoothingQuality = "high";
    let step = sharp;
    while (step.width > cells * 2) {
      const half = document.createElement("canvas");
      half.width = Math.max(cells, step.width >> 1);
      half.height = Math.max(coarse.height, step.height >> 1);
      half.getContext("2d")!.drawImage(step, 0, 0, half.width, half.height);
      step = half;
    }
    rough.clearRect(0, 0, coarse.width, coarse.height);
    rough.drawImage(step, 0, 0, coarse.width, coarse.height);
    request();
  };

  const follow = (event: PointerEvent) => {
    if (event.pointerType === "touch") return;
    const box = canvas.getBoundingClientRect();
    const scale = canvas.width / box.width;
    view.tx = (event.clientX - box.left) * scale;
    view.ty = (event.clientY - box.top) * scale;
    if (view.want === 0) [view.x, view.y] = [view.tx, view.ty];
    view.want = 1;
    request();
  };
  canvas.addEventListener("pointermove", follow);
  canvas.addEventListener("pointerleave", () => { view.want = 0; request(); });

  if (touch) {
    const sharpen = () => {
      const box = canvas.getBoundingClientRect();
      const shown = (innerHeight - box.top) / Math.max(1, box.height);
      const focus = calm.matches ? 1 : Math.max(0, Math.min(1, (shown - 0.25) / 0.7));
      if (Math.abs(focus - view.focus) > 0.01) {
        view.focus = focus;
        request();
      }
    };
    addEventListener("scroll", sharpen, { passive: true });
    sharpen();
  }
  new ResizeObserver(prepare).observe(canvas);
  new MutationObserver(prepare).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  void document.fonts.load(`660 100px "Schibsted Grotesk Variable"`).then(prepare);
}
