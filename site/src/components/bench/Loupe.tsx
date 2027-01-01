import { useCallback, useEffect, useRef, useState } from "react";
import { heatCanvas, pencilCircle, type Exhibit } from "../../lib/exhibit";
import { LENSES, errorLevel, type Lens } from "../../lib/lenses";
import { Loupe as Glass } from "../../lib/loupe";

const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const ZOOM: Partial<Record<Lens, number>> = { pixels: 5, noise: 2.5 };
const limit = (value: number) => Math.max(0, Math.min(1, value));

interface Props {
  exhibit?: Exhibit;
  lens: Lens;
  start?: { x: number; y: number };
  later?: boolean;
  onUnsupported: () => void;
}

export default function Loupe({ exhibit, lens, start, later = false, onUnsupported }: Props) {
  const photo = useRef<HTMLCanvasElement>(null);
  const glass = useRef<HTMLCanvasElement>(null);
  const engine = useRef<Glass>(undefined);
  const spot = useRef({ x: 0.64, y: 0.6, tx: 0.64, ty: 0.6, lift: 0, frame: 0 });
  const current = useRef<Lens>(lens);
  const [supported, setSupported] = useState(true);
  const faces = exhibit?.analysis?.faces ?? [];

  const draw = useCallback(() => {
    const s = spot.current;
    const [canvas, disc] = [photo.current, glass.current];
    s.frame = 0;
    if (!canvas || !disc || !engine.current) return;
    const ease = calm() ? 1 : 0.26;
    s.x += (s.tx - s.x) * ease;
    s.y += (s.ty - s.y) * ease;
    const box = canvas.getBoundingClientRect();
    const size = disc.clientWidth;
    const pixels = Math.round(size * Math.min(devicePixelRatio, 2));
    if (disc.width !== pixels) disc.width = disc.height = pixels;
    disc.style.transform = `translate(${s.x * box.width - size / 2}px, ${s.y * box.height - size / 2 - s.lift}px)`;
    const shown = canvas.width / box.width;
    const wide = current.current === "model" || current.current === "error" ? 1.25 * Math.max(1, shown / 1.5) : 1;
    const reach = ((size / 2) * Math.min(shown, 1.5) * wide) / (ZOOM[current.current] ?? 1.25);
    engine.current.draw(s.x * canvas.width, s.y * canvas.height, reach, current.current);
    s.frame = Math.abs(s.tx - s.x) + Math.abs(s.ty - s.y) > 0.0005 ? requestAnimationFrame(draw) : 0;
  }, []);
  const redraw = useCallback(() => { spot.current.frame ||= requestAnimationFrame(draw); }, [draw]);

  useEffect(() => { current.current = lens; redraw(); }, [lens, redraw]);

  useEffect(() => {
    const source = exhibit?.canvas;
    if (!source || !photo.current) return;
    const view = photo.current;
    view.width = source.width;
    view.height = source.height;
    view.getContext("2d")!.drawImage(source, 0, 0);
    if (start) Object.assign(spot.current, { tx: start.x, ty: start.y });
    if (!engine.current && glass.current) {
      try {
        engine.current = new Glass(glass.current);
      } catch {
        setSupported(false);
        onUnsupported();
      }
    }
    engine.current?.setPhoto(source);
    let gone = false;
    void errorLevel(source).then((errors) => {
      if (gone) return;
      engine.current?.setErrors(errors);
      redraw();
    }).catch(() => undefined);
    redraw();
    const observer = new ResizeObserver(redraw);
    observer.observe(view);
    return () => { gone = true; observer.disconnect(); };
  }, [exhibit?.id, exhibit?.canvas]);

  useEffect(() => {
    if (!exhibit?.analysis || !exhibit.canvas) return;
    engine.current?.setHeat(heatCanvas(exhibit.canvas, exhibit.analysis));
    redraw();
  }, [exhibit?.id, exhibit?.analysis]);

  const move = (x: number, y: number, lift = 0) => {
    Object.assign(spot.current, { tx: limit(x), ty: limit(y), lift });
    redraw();
  };
  const point = (event: React.PointerEvent) => {
    const box = photo.current!.getBoundingClientRect();
    const lift = event.pointerType === "touch" ? glass.current!.clientHeight * 0.75 : 0;
    move((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height, lift);
  };
  const nudge = (event: React.KeyboardEvent) => {
    const step = event.shiftKey ? 0.1 : 0.02;
    const by: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (!by[event.key]) return;
    event.preventDefault();
    move(spot.current.tx + by[event.key][0], spot.current.ty + by[event.key][1]);
  };

  const size = exhibit?.canvas ?? exhibit?.source;
  const ratio = size ? size.width / size.height : 1.5;
  return (
    <div className="print" style={{ "--ratio": ratio } as React.CSSProperties} tabIndex={0} role="application" aria-roledescription="loupe"
      aria-label={`${exhibit?.name ?? "Picture"}. Move the loupe with the arrow keys, change its lens with keys 1 to ${LENSES.length}.`}
      onPointerMove={point} onPointerDown={point} onKeyDown={nudge}>
      {exhibit?.source && !exhibit.canvas && <img className="waiting" src={exhibit.source.url} width={exhibit.source.width} height={exhibit.source.height} alt="" {...(later ? { loading: "lazy" } : { fetchPriority: "high" })} />}
      <canvas ref={photo} className="photo" style={{ aspectRatio: ratio }} />
      {exhibit?.analysis && (
        <svg className="marks" viewBox={`0 0 ${exhibit.analysis.width} ${exhibit.analysis.height}`} aria-hidden="true" key={exhibit.id}>
          {faces.map((f, i) => (
            <g key={i} style={{ "--turn": i } as React.CSSProperties}>
              <path d={pencilCircle(f.face, i + exhibit.id, exhibit.analysis!.width, exhibit.analysis!.height)} pathLength={1} className="under" />
              <path d={pencilCircle(f.face, i + exhibit.id, exhibit.analysis!.width, exhibit.analysis!.height)} pathLength={1} />
              {faces.length > 1 && <text x={f.face.x1} y={f.face.y1 - (f.face.y2 - f.face.y1) * 0.42} fontSize={exhibit.analysis!.width / 26}>{i + 1}</text>}
            </g>
          ))}
        </svg>
      )}
      <canvas ref={glass} className="glass" aria-hidden="true" hidden={!supported || !exhibit?.canvas} />
    </div>
  );
}
