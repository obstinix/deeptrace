import { useCallback, useEffect, useRef, useState } from "react";
import { Engine, decode } from "../lib/engine";
import { fileFacts, type FileFacts } from "../lib/filefacts";
import { LENSES, NOT_PROOF, errorLevel, type Lens } from "../lib/lenses";
import type { Analysis, FaceResult, ModelInfo, Outcome, Step } from "../lib/protocol";
import Compare from "./Compare";
import Film, { type Picked } from "./Film";
import Notes, { facePictures, type NotesData } from "./Notes";
import { Loupe } from "./loupe";
import "./table.css";

export interface Reliability {
  /** Shares between 0 and 1, straight from reports/summary.json. Null: not measured yet. */
  trainedOn: { caught: number; wronglyFlagged: number } | null;
  neverSeen: { caught: number; wronglyFlagged: number } | null;
}
interface Exhibit {
  id: number;
  name: string;
  note?: string;
  canvas: HTMLCanvasElement;
  thumb: string;
  file: Blob;
  sample: boolean;
  facts?: FileFacts;
  analysis?: Analysis;
  error?: string;
}

const SAMPLES = [
  { file: "pasted.jpg", name: "Pasted", note: "A piece of forest was copied into this picture. Try the JPEG error lens.", lens: "error" },
  { file: "upscaled.jpg", name: "Enlarged", note: "The right half was enlarged. Try the frequency lens on both sides.", lens: "frequency" },
  { file: "retouched.jpg", name: "Retouched", note: "One area was smoothed over. Try the noise lens on the hills.", lens: "noise" },
  { file: "chart.png", name: "Test chart", note: "Lines down to one pixel wide, to see what enlarging does.", lens: "pixels" },
] as const;
const WORDS: Record<Outcome, string> = { likely_real: "Likely real", inconclusive: "Inconclusive", likely_fake: "Likely fake" };
const STEPS: Record<Step, string> = { find: "Finding faces", align: "Lining them up", score: "Scoring" };
const MAX_SIDE = 4096;
const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
const percent = (x: number) => `${(x * 100).toFixed(x > 0.1 && x < 0.995 ? 0 : 1)}%`;
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

async function toCanvas(file: Blob): Promise<HTMLCanvasElement> {
  const image = await decode(file);
  const scale = Math.min(1, MAX_SIDE / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  image.close();
  return canvas;
}

function thumbnail(canvas: HTMLCanvasElement): string {
  const small = document.createElement("canvas");
  small.width = 192;
  small.height = 128;
  const scale = Math.max(192 / canvas.width, 128 / canvas.height);
  small.getContext("2d")!.drawImage(canvas, (192 - canvas.width * scale) / 2, (128 - canvas.height * scale) / 2, canvas.width * scale, canvas.height * scale);
  return small.toDataURL("image/jpeg", 0.8);
}

/** A circle drawn by hand: twice round, never quite the same, and not closed. */
function pencilCircle(face: FaceResult["face"], seed: number): string {
  const cx = (face.x1 + face.x2) / 2;
  const cy = (face.y1 + face.y2) / 2 - (face.y2 - face.y1) * 0.08;
  const rx = (face.x2 - face.x1) * 0.72;
  const ry = (face.y2 - face.y1) * 0.86;
  const wobble = (t: number) => 1 + 0.035 * Math.sin(t * 2.3 + seed) + 0.02 * Math.sin(t * 5.1 + seed * 2);
  const points = Array.from({ length: 47 }, (_, i) => {
    const t = -2.2 + (i / 46) * Math.PI * 3.7;
    const r = wobble(t) * (1 + i * 0.0014);
    return [cx + rx * r * Math.cos(t), cy + ry * r * Math.sin(t)];
  });
  return points.map(([x, y], i) => {
    if (i === 0) return `M${x.toFixed(1)} ${y.toFixed(1)}`;
    const [px, py] = points[i - 1];
    return `Q${px.toFixed(1)} ${py.toFixed(1)} ${((px + x) / 2).toFixed(1)} ${((py + y) / 2).toFixed(1)}`;
  }).join("");
}

/** The model's map for every face, laid over the whole picture. See the loupe shader for the channels. */
function heatCanvas({ canvas }: Exhibit, analysis: Analysis): HTMLCanvasElement {
  const scale = Math.min(1, 1024 / Math.max(canvas.width, canvas.height));
  const out = document.createElement("canvas");
  out.width = Math.max(1, Math.round(canvas.width * scale));
  out.height = Math.max(1, Math.round(canvas.height * scale));
  const context = out.getContext("2d")!;
  for (const { face, cam } of analysis.faces) {
    const tile = document.createElement("canvas");
    const side = Math.sqrt(cam.length);
    tile.width = tile.height = side;
    const cells = new ImageData(side, side);
    const top = Math.max(...Array.from(cam, Math.abs), 1e-6);
    cam.forEach((v, i) => cells.data.set([Math.max(0, v / top) * 255, Math.max(0, -v / top) * 255, 0, 255], i * 4));
    tile.getContext("2d")!.putImageData(cells, 0, 0);
    // The same rotation and scale as the crop, turned round
    const [lx, ly, rx, ry] = face.eyes;
    const unit = (scale * canvas.width) / analysis.width;
    const angle = Math.atan2(ry - ly, rx - lx);
    const size = (Math.hypot(rx - lx, ry - ly) / 0.3) * unit;
    context.save();
    context.translate(lx * unit, ly * unit);
    context.rotate(angle);
    context.imageSmoothingEnabled = true;
    context.drawImage(tile, -0.35 * size, -0.44 * size, size, size);
    context.restore();
  }
  return out;
}

export default function Table({ reliability }: { reliability: Reliability }) {
  const [exhibits, setExhibits] = useState<Exhibit[]>([]);
  const [film, setFilm] = useState<File>();
  const [onFilm, setOnFilm] = useState(false); // the contact sheet is showing, not a single picture
  const [current, setCurrent] = useState<number>();
  const [lens, setLens] = useState<Lens>("pixels");
  const [busy, setBusy] = useState<{ id: number; text: string; share?: number }>();
  const [message, setMessage] = useState("");
  const [dragging, setDragging] = useState(false);
  const [noLoupe, setNoLoupe] = useState(false);
  const [model, setModel] = useState<ModelInfo>();
  const [comparing, setComparing] = useState(false);
  const [notes, setNotes] = useState<NotesData>();
  const engine = useRef<Engine>(undefined);
  const nextId = useRef(1);
  const picker = useRef<HTMLInputElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const photo = useRef<HTMLCanvasElement>(null);
  const glass = useRef<HTMLCanvasElement>(null);
  const loupe = useRef<Loupe>(undefined);
  const spot = useRef({ x: 0.6, y: 0.66, tx: 0.6, ty: 0.66, lift: 0, frame: 0 });
  const lensNow = useRef<Lens>("pixels");
  const exhibit = exhibits.find((e) => e.id === current);

  const update = useCallback((id: number, change: Partial<Exhibit>) => {
    setExhibits((all) => all.map((e) => (e.id === id ? { ...e, ...change } : e)));
  }, []);

  const examine = useCallback(async (id: number, file: Blob) => {
    engine.current ??= new Engine();
    update(id, { error: undefined });
    setBusy({ id, text: "Loading the model" });
    try {
      const { model } = await engine.current.load({
        onProgress: (loaded, total) => setBusy({ id, text: `Loading the model, ${(loaded / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`, share: loaded / total }),
      });
      setModel(model);
      const analysis = await engine.current.analyse(file, { onStep: (step) => setBusy({ id, text: STEPS[step] }) });
      analysis.faces.sort((a, b) => a.face.x1 - b.face.x1); // numbered from left to right
      update(id, { analysis });
    } catch (error) {
      update(id, { error: navigator.onLine ? (error as Error).message : "You are offline, and the model has not been downloaded yet. Connect once and try again." });
    } finally {
      setBusy(undefined);
    }
  }, [update]);

  const put = useCallback(async (files: Iterable<File>) => {
    setMessage("");
    for (const file of files) {
      if (/hei[cf]/i.test(file.type + file.name)) {
        setMessage(`${file.name} is a HEIC photo, which most browsers cannot open. Export it as JPEG first.`);
        continue;
      }
      if (file.type.startsWith("video/")) {
        setFilm(file);
        setOnFilm(true);
        continue;
      }
      try {
        const canvas = await toCanvas(file);
        const id = nextId.current++;
        setExhibits((all) => [{ id, name: file.name || "Pasted picture", canvas, thumb: thumbnail(canvas), file, sample: false }, ...all]);
        setCurrent(id);
        setOnFilm(false);
        void fileFacts(file).then((facts) => update(id, { facts }));
        void examine(id, file);
      } catch (error) {
        setMessage(`${file.name}: ${(error as Error).message}`);
      }
    }
  }, [examine, update]);

  /** A frame of the video goes on the table with the result it already has. */
  const pick = useCallback(async ({ picture, analysis, name }: Picked) => {
    const canvas = await toCanvas(picture);
    const id = nextId.current++;
    setExhibits((all) => [{ id, name, canvas, thumb: thumbnail(canvas), file: picture, sample: false, analysis }, ...all]);
    setModel((await engine.current!.load()).model);
    setCurrent(id);
    setOnFilm(false);
  }, []);
  const getEngine = useCallback(() => (engine.current ??= new Engine()), []);

  // For the browser tests, and for anyone who likes the console: (await deeptrace()).analyse(file)
  useEffect(() => { Object.assign(window, { deeptrace: async () => getEngine() }); }, [getEngine]);

  // The film strip starts with the test exposures
  useEffect(() => {
    let gone = false;
    void Promise.all(SAMPLES.map(async (sample) => {
      const response = await fetch(`${base}samples/${sample.file}`);
      const file = await response.blob();
      const canvas = await toCanvas(file);
      return { id: nextId.current++, name: sample.name, note: sample.note, canvas, thumb: thumbnail(canvas), file, sample: true } satisfies Exhibit;
    })).then((samples) => {
      if (gone) return;
      setExhibits((all) => [...all, ...samples]);
      setCurrent((id) => id ?? samples[0].id);
    }).catch(() => setMessage("The sample pictures could not be loaded. You can still add your own."));
    return () => { gone = true; };
  }, []);

  useEffect(() => {
    const over = (event: DragEvent) => { event.preventDefault(); setDragging(true); };
    const leave = (event: DragEvent) => { if (!event.relatedTarget) setDragging(false); };
    const drop = (event: DragEvent) => {
      event.preventDefault();
      setDragging(false);
      if (event.dataTransfer?.files.length) void put(Array.from(event.dataTransfer.files));
    };
    const paste = (event: ClipboardEvent) => { if (event.clipboardData?.files.length) void put(Array.from(event.clipboardData.files)); };
    const key = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || (event.target as HTMLElement).matches("input, textarea, select")) return;
      const chosen = LENSES[Number(event.key) - 1];
      if (chosen) setLens(chosen.id);
    };
    addEventListener("dragover", over);
    addEventListener("dragleave", leave);
    addEventListener("drop", drop);
    addEventListener("paste", paste);
    addEventListener("keydown", key);
    return () => {
      removeEventListener("dragover", over);
      removeEventListener("dragleave", leave);
      removeEventListener("drop", drop);
      removeEventListener("paste", paste);
      removeEventListener("keydown", key);
    };
  }, [put]);

  // The loupe has a little weight: it follows, it does not stick to the pointer
  const draw = useCallback(() => {
    const s = spot.current;
    const canvas = photo.current;
    const lensCanvas = glass.current;
    s.frame = 0;
    if (!canvas || !lensCanvas || !loupe.current) return;
    const ease = calm() ? 1 : 0.24;
    s.x += (s.tx - s.x) * ease;
    s.y += (s.ty - s.y) * ease;
    const box = canvas.getBoundingClientRect();
    const size = lensCanvas.clientWidth;
    const pixels = Math.round(size * Math.min(devicePixelRatio, 2));
    if (lensCanvas.width !== pixels) lensCanvas.width = lensCanvas.height = pixels;
    lensCanvas.style.transform = `translate(${s.x * box.width - size / 2}px, ${s.y * box.height - size / 2 - s.lift}px)`;
    const shown = canvas.width / box.width; // picture pixels per screen pixel
    const zoom = lensNow.current === "pixels" ? 5 : lensNow.current === "noise" ? 2.5 : 1.25;
    loupe.current.draw(s.x * canvas.width, s.y * canvas.height, (size / 2) * Math.min(shown, 1.5) / zoom * (lensNow.current === "model" || lensNow.current === "error" ? 1.25 * Math.max(1, shown / 1.5) : 1), lensNow.current);
    s.frame = Math.abs(s.tx - s.x) + Math.abs(s.ty - s.y) > 0.0005 ? requestAnimationFrame(draw) : 0;
  }, []);
  const redraw = useCallback(() => { if (!spot.current.frame) spot.current.frame = requestAnimationFrame(draw); }, [draw]);

  useEffect(() => { lensNow.current = lens; redraw(); }, [lens, redraw]);

  useEffect(() => {
    if (!exhibit || !photo.current) return;
    const view = photo.current;
    view.width = exhibit.canvas.width;
    view.height = exhibit.canvas.height;
    view.getContext("2d")!.drawImage(exhibit.canvas, 0, 0);
    if (!loupe.current && glass.current) {
      try {
        loupe.current = new Loupe(glass.current);
      } catch {
        setNoLoupe(true);
      }
    }
    loupe.current?.setPhoto(exhibit.canvas);
    let gone = false;
    void errorLevel(exhibit.canvas).then((errors) => {
      if (gone) return;
      loupe.current?.setErrors(errors);
      redraw();
    });
    redraw();
    const observer = new ResizeObserver(redraw);
    observer.observe(view);
    return () => { gone = true; observer.disconnect(); };
  }, [exhibit?.id, redraw]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!exhibit?.analysis) return;
    loupe.current?.setHeat(heatCanvas(exhibit, exhibit.analysis));
    redraw();
  }, [exhibit?.id, exhibit?.analysis, redraw]); // eslint-disable-line react-hooks/exhaustive-deps

  const moveTo = (x: number, y: number, lift = 0) => {
    Object.assign(spot.current, { tx: Math.max(0, Math.min(1, x)), ty: Math.max(0, Math.min(1, y)), lift });
    redraw();
  };
  const point = (event: React.PointerEvent) => {
    const box = photo.current!.getBoundingClientRect();
    // A finger would cover the glass, so on touch it floats above
    const touch = event.pointerType === "touch";
    moveTo((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height, touch ? glass.current!.clientHeight * 0.75 : 0);
  };
  const nudge = (event: React.KeyboardEvent) => {
    const step = event.shiftKey ? 0.1 : 0.02;
    const by: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (!by[event.key]) return;
    event.preventDefault();
    moveTo(spot.current.tx + by[event.key][0], spot.current.ty + by[event.key][1]);
  };

  const writeNotes = () => {
    if (!exhibit?.analysis || !model) return;
    const { name, analysis, facts } = exhibit;
    const picture = document.createElement("canvas");
    const scale = Math.min(1, 1200 / Math.max(exhibit.canvas.width, exhibit.canvas.height));
    picture.width = Math.round(exhibit.canvas.width * scale);
    picture.height = Math.round(exhibit.canvas.height * scale);
    picture.getContext("2d")!.drawImage(exhibit.canvas, 0, 0, picture.width, picture.height);
    setNotes({ name, analysis, facts, model, picture: picture.toDataURL("image/jpeg", 0.88), faces: analysis.faces.map(facePictures), date: new Date().toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short" }) });
  };
  // Print once the notes and their pictures are on the page, then take them away again
  useEffect(() => {
    if (!notes) return;
    let gone = false;
    const pictures = Array.from(document.querySelectorAll<HTMLImageElement>(".examination-notes img"));
    void Promise.allSettled(pictures.map((image) => image.decode())).then(() => {
      if (gone) return;
      addEventListener("afterprint", () => setNotes(undefined), { once: true });
      print();
    });
    return () => { gone = true; };
  }, [notes]);

  const others = exhibits.filter((e) => e.id !== current);
  const alone = !onFilm && !comparing; // one picture with its loupe is showing
  const working = busy && busy.id === current ? busy : undefined;
  const lensInfo = LENSES.find((l) => l.id === lens)!;
  const faces = exhibit?.analysis?.faces ?? [];

  return (
    <div className={`bench${dragging ? " dragging" : ""}`}>
      <section className="intro">
        <h1>Put a photo on the table.</h1>
        <p>DeepTrace looks for signs that a face was made by AI, and shows you where.</p>
        <div className="actions">
          <button className="add" onClick={() => picker.current?.click()}>Choose a photo or video</button>
          <span>or drop one anywhere, or paste it</span>
        </div>
        <input ref={picker} type="file" accept="image/jpeg,image/png,image/webp,video/mp4,video/webm,video/quicktime" multiple hidden
          onChange={(event) => { void put(Array.from(event.target.files ?? [])); event.target.value = ""; }} />
        <p className="promise">Your files never leave this device.</p>
        <p className="message" role="alert">{message}</p>
      </section>

      <nav className="strip" aria-label="Pictures on the table">
        <ul>
          {film && (
            <li>
              <button className="reel" aria-pressed={onFilm} onClick={() => setOnFilm(true)}>
                <i aria-hidden="true" />
                <span className="edge-print">{film.name}</span>
              </button>
            </li>
          )}
          {exhibits.map((e, i) => (
            <li key={e.id}>
              <button aria-pressed={e.id === current && !onFilm} onClick={() => { setCurrent(e.id); setOnFilm(false); }}>
                <img src={e.thumb} alt="" width="192" height="128" />
                <span className="edge-print"><b>{i + 1}</b> {e.name}</span>
              </button>
            </li>
          ))}
        </ul>
      </nav>

      {film && <div className="film-place" hidden={!onFilm}><Film key={`${film.name} ${film.size} ${film.lastModified}`} file={film} engine={getEngine} onPick={(frame) => void pick(frame)} /></div>}

      {comparing && !onFilm && exhibit && others.length > 0 && (
        <div className="film-place"><Compare key={exhibit.id} first={exhibit} others={others} onClose={() => setComparing(false)} /></div>
      )}

      <section className="stage" aria-label="The picture" hidden={!alone}>
        <div ref={stage} className="print" style={exhibit && { "--ratio": exhibit.canvas.width / exhibit.canvas.height } as React.CSSProperties} tabIndex={0} role="application" aria-roledescription="loupe"
          aria-label={`${exhibit?.name ?? "Picture"}. Move the loupe with the arrow keys, change its lens with keys 1 to 5.`}
          onPointerMove={point} onPointerDown={point} onKeyDown={nudge}>
          <canvas ref={photo} className="photo" style={exhibit && { aspectRatio: `${exhibit.canvas.width} / ${exhibit.canvas.height}` }} />
          {exhibit?.analysis && (
            <svg className="marks" viewBox={`0 0 ${exhibit.analysis.width} ${exhibit.analysis.height}`} aria-hidden="true" key={exhibit.id}>
              {faces.map((f, i) => (
                <g key={i} style={{ "--turn": i } as React.CSSProperties}>
                  <path d={pencilCircle(f.face, i + exhibit.id)} pathLength={1} className="under" />
                  <path d={pencilCircle(f.face, i + exhibit.id)} pathLength={1} />
                  {faces.length > 1 && <text x={f.face.x1} y={f.face.y1 - (f.face.y2 - f.face.y1) * 0.42} fontSize={exhibit.analysis!.width / 26}>{i + 1}</text>}
                </g>
              ))}
            </svg>
          )}
          <canvas ref={glass} className="glass" aria-hidden="true" hidden={noLoupe} />
        </div>
        {exhibit?.note && <p className="note">{exhibit.note}</p>}
      </section>

      <aside className="notes" hidden={!alone}>
        <section aria-live="polite">
          {working && (
            <div className="working">
              <p>{working.text}</p>
              <progress value={working.share} aria-label={working.text} />
            </div>
          )}
          {exhibit?.error && !working && (
            <div>
              <h2>This could not be examined</h2>
              <p>{exhibit.error}</p>
              <button onClick={() => void examine(exhibit.id, exhibit.file)}>Try again</button>
            </div>
          )}
          {exhibit?.analysis && !working && (faces.length === 0
            ? <div><h2>No face found</h2><p>DeepTrace only looks at faces, so it has no opinion on this picture. The loupe still works.</p></div>
            : <ol className="faces">{faces.map((f, i) => <Result key={i} result={f} number={faces.length > 1 ? i + 1 : undefined} thresholds={model?.thresholds ?? null} />)}</ol>)}
          {faces.length > 0 && !working && <Trust reliability={reliability} timings={exhibit!.analysis!.timings} />}
          {exhibit?.sample && !working && !exhibit.analysis && (
            <p className="quiet">This is a test exposure without a face. Add a photo of a person to have it examined.</p>
          )}
        </section>

        <fieldset className="lenses">
          <legend>Lens</legend>
          {LENSES.map((l, i) => (
            <label key={l.id}>
              <input type="radio" name="lens" checked={lens === l.id} onChange={() => setLens(l.id)} disabled={l.id === "model" && faces.length === 0} />
              <span>{l.name}</span><kbd className="edge-print">{i + 1}</kbd>
            </label>
          ))}
          <p>{lensInfo.meaning} {NOT_PROOF}</p>
          {noLoupe && <p>The loupe needs WebGL2, which this browser does not offer. Examining photos still works.</p>}
        </fieldset>

        {exhibit && others.length > 0 && !working && (
          <div className="tools">
            {faces.length > 0 && <button onClick={writeNotes}>Save notes as PDF</button>}
            <button onClick={() => setComparing(true)}>Compare with another picture</button>
          </div>
        )}

        {exhibit?.facts && <Facts facts={exhibit.facts} canvas={exhibit.canvas} analysis={exhibit.analysis} />}
      </aside>
      {notes && <Notes data={notes} reliability={reliability} />}
    </div>
  );
}

function Result({ result, number, thresholds }: { result: FaceResult; number?: number; thresholds: { real_below: number; fake_above: number } | null }) {
  const { pFake, outcome } = result;
  const words = outcome ? WORDS[outcome] : "Scored";
  return (
    <li className={`face ${outcome ?? ""}`}>
      <h2>{number && <span className="number">Face {number}: </span>}{words}</h2>
      <div className="scale" role="img" aria-label={`Score ${percent(pFake)} on a scale from real to fake${thresholds ? `. Below ${percent(thresholds.real_below)} counts as likely real, from ${percent(thresholds.fake_above)} as likely fake` : ""}.`}>
        {thresholds && <i className="zone" style={{ left: `${thresholds.real_below * 100}%`, right: `${100 - thresholds.fake_above * 100}%` }} />}
        <b style={{ left: `${pFake * 100}%` }} />
      </div>
      <p className="ends"><span>real</span><span>Score {percent(pFake)}</span><span>fake</span></p>
    </li>
  );
}

function Trust({ reliability, timings }: { reliability: Reliability; timings: Analysis["timings"] }) {
  const { trainedOn, neverSeen } = reliability;
  return (
    <div className="trust">
      {trainedOn && <p>On test pictures like its training data, it caught {percent(trainedOn.caught)} of the fakes and wrongly flagged {percent(trainedOn.wronglyFlagged)} of the real photos.</p>}
      {neverSeen
        ? <p><strong>On other kinds of fakes, which it never saw, it caught {percent(neverSeen.caught)}</strong> and wrongly flagged {percent(neverSeen.wronglyFlagged)}. It was not trained on face swaps.</p>
        : <p>How well it does on other kinds of fakes has not been measured yet. It was not trained on face swaps.</p>}
      <p className="quiet">Finding faces took {timings.find.toFixed(0)} ms, lining up {timings.align.toFixed(0)} ms and scoring {timings.score.toFixed(0)} ms.</p>
    </div>
  );
}

function Facts({ facts, canvas, analysis }: { facts: FileFacts; canvas: HTMLCanvasElement; analysis?: Analysis }) {
  return (
    <details className="facts">
      <summary>File facts</summary>
      <dl>
        <dt>Format</dt><dd>{facts.kind}, {(facts.bytes / 1024).toFixed(0)} KB</dd>
        <dt>Size</dt><dd>{analysis?.width ?? canvas.width} × {analysis?.height ?? canvas.height} pixels</dd>
        {facts.exif.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
        <dt>Content Credentials</dt><dd>{facts.credentials ? "Present, but not checked here" : "None"}</dd>
        <dt>SHA-256</dt><dd className="edge-print hash">{facts.sha256}</dd>
      </dl>
      <p>{facts.exif.length ? "Camera details can be edited." : "There are no camera details."} Missing details prove nothing: most apps remove them.</p>
    </details>
  );
}
