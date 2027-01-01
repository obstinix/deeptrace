import { useCallback, useEffect, useRef, useState } from "react";
import { Engine } from "../../lib/engine";
import { thumbnail, toCanvas, type Exhibit, type Reliability } from "../../lib/exhibit";
import { facePictures } from "../../lib/facepictures";
import { fileFacts } from "../../lib/filefacts";
import { LENSES, NOT_PROOF, type Lens } from "../../lib/lenses";
import type { ModelInfo, Step } from "../../lib/protocol";
import Compare from "./Compare";
import Facts from "./Facts";
import Film, { type Picked } from "./Film";
import Loupe from "./Loupe";
import Notes, { type NotesData } from "./Notes";
import { Result, Trust } from "./Result";
import "./bench.css";

export interface Sample {
  file: string;
  name: string;
  note: string;
  lens?: Lens;
  spot?: { x: number; y: number };
  examine?: boolean;
  credit?: { text: string; url?: string };
  width: number;
  height: number;
}

const STEPS: Record<Step, string> = { find: "Finding faces", align: "Lining them up", score: "Scoring" };
const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
const first = (samples: Sample[]): Exhibit[] => samples.map((sample, i) => ({
  id: -1 - i, name: sample.name, note: sample.note, credit: sample.credit, sample: true, thumb: `${base}samples/thumbs/${sample.file.replace(/\.\w+$/, ".jpg")}`,
  source: { url: `${base}samples/${sample.file}`, width: sample.width, height: sample.height },
}));
const ACCEPT = "image/jpeg,image/png,image/webp";

interface Handover { files: File[]; lens?: Lens }
declare global { interface Window { handover?: Handover | null } }

export default function Bench({ reliability, samples, full = false, below = false, children }: { reliability: Reliability; samples: Sample[]; full?: boolean; below?: boolean; children?: React.ReactNode }) {
  const [exhibits, setExhibits] = useState<Exhibit[]>(() => first(samples));
  const [film, setFilm] = useState<File>();
  const [onFilm, setOnFilm] = useState(false);
  const [current, setCurrent] = useState<number | undefined>(-1);
  const [lens, setLens] = useState<Lens>(samples[0]?.lens ?? "pixels");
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
  const bench = useRef<HTMLDivElement>(null);
  const exhibit = exhibits.find((e) => e.id === current);
  const getEngine = useCallback(() => (engine.current ??= new Engine()), []);

  const update = useCallback((id: number, change: Partial<Exhibit>) => {
    setExhibits((all) => all.map((e) => (e.id === id ? { ...e, ...change } : e)));
  }, []);

  const examine = useCallback(async (id: number, file: Blob) => {
    update(id, { error: undefined });
    setBusy({ id, text: "Loading the model" });
    try {
      const loaded = await getEngine().load({
        onProgress: (done, total) => setBusy({ id, text: `Loading the model, ${(done / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`, share: done / total }),
      });
      setModel(loaded.model);
      const analysis = await getEngine().analyse(file, { onStep: (step) => setBusy({ id, text: STEPS[step] }) });
      analysis.faces.sort((a, b) => a.face.x1 - b.face.x1);
      update(id, { analysis });
    } catch (error) {
      update(id, { error: navigator.onLine ? (error as Error).message : "You are offline, and the model has not been downloaded yet. Connect once and try again." });
    } finally {
      setBusy(undefined);
    }
  }, [getEngine, update]);

  const fetchSample = useCallback(async (e: Exhibit): Promise<Exhibit> => {
    if (e.canvas || !e.source) return e;
    const response = await fetch(e.source.url);
    if (!response.ok) throw new Error(String(response.status));
    const file = await response.blob();
    const loaded = { file, canvas: await toCanvas(file) };
    update(e.id, loaded);
    return { ...e, ...loaded };
  }, [update]);
  const missing = useCallback(() => {
    setBusy(undefined);
    setMessage("The sample picture could not be loaded. You can still add your own.");
  }, []);

  const show = useCallback((e: Exhibit) => {
    const sample = samples[-1 - e.id];
    setCurrent(e.id);
    setOnFilm(false);
    setComparing(false);
    if (sample?.lens) setLens(sample.lens);
    if (sample?.examine && !e.analysis) setBusy({ id: e.id, text: "Opening the photo" });
    void fetchSample(e).then(({ id, file, analysis }) => { if (sample?.examine && !analysis && file) void examine(id, file); }, missing);
  }, [examine, fetchSample, missing, samples]);

  const put = useCallback(async (files: Iterable<File>) => {
    setMessage("");
    for (const file of files) {
      if (/hei[cf]/i.test(file.type + file.name)) {
        setMessage(`${file.name} is a HEIC photo, which most browsers cannot open. Export it as JPEG first.`);
        continue;
      }
      if (file.type.startsWith("video/")) {
        if (!full) {
          setMessage("Videos are examined on the Examine page.");
          continue;
        }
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
        setComparing(false);
        void fileFacts(file).then((facts) => update(id, { facts }));
        void examine(id, file);
      } catch (error) {
        setMessage(`${file.name}: ${(error as Error).message}`);
      }
    }
  }, [examine, full, update]);

  const pick = useCallback(async ({ picture, analysis, name }: Picked) => {
    const canvas = await toCanvas(picture);
    const id = nextId.current++;
    setExhibits((all) => [{ id, name, canvas, thumb: thumbnail(canvas), file: picture, sample: false, analysis }, ...all]);
    setModel((await getEngine().load()).model);
    setCurrent(id);
    setOnFilm(false);
  }, [getEngine]);

  useEffect(() => { Object.assign(window, { deeptrace: async () => getEngine() }); }, [getEngine]);

  useEffect(() => {
    const open = () => void fetchSample(exhibits[0]).catch(missing);
    if (!below) return open();
    const near = new IntersectionObserver((entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      near.disconnect();
      open();
    }, { rootMargin: "100% 0px" });
    near.observe(bench.current!);
    return () => near.disconnect();
  }, []);

  useEffect(() => {
    if (!below) return;
    const waiting = window.handover;
    window.handover = null;
    if (waiting?.lens) setLens(waiting.lens);
    if (waiting?.files.length) void put(waiting.files);
    const choose = (event: Event) => setLens((event as CustomEvent<Lens>).detail);
    addEventListener("choose-lens", choose);
    return () => removeEventListener("choose-lens", choose);
  }, []);

  useEffect(() => {
    const files = (data: DataTransfer | null) => Array.from(data?.files ?? []);
    const bring = (brought: File[]) => {
      if (brought.length && below) bench.current!.parentElement!.closest("#examine")?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      void put(brought);
    };
    const over = (event: DragEvent) => { event.preventDefault(); setDragging(true); };
    const leave = (event: DragEvent) => { if (!event.relatedTarget) setDragging(false); };
    const drop = (event: DragEvent) => {
      event.preventDefault();
      setDragging(false);
      bring(files(event.dataTransfer));
    };
    const paste = (event: ClipboardEvent) => bring(files(event.clipboardData));
    const key = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open]") || (event.target as HTMLElement).matches("input:not([type=radio]), textarea, select")) return;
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

  const writeNotes = () => {
    if (!exhibit?.analysis || !model || !exhibit.canvas) return;
    const { name, analysis, facts, canvas } = exhibit;
    const picture = document.createElement("canvas");
    const scale = Math.min(1, 1200 / Math.max(canvas.width, canvas.height));
    picture.width = Math.round(canvas.width * scale);
    picture.height = Math.round(canvas.height * scale);
    picture.getContext("2d")!.drawImage(canvas, 0, 0, picture.width, picture.height);
    setNotes({ name, analysis, facts, model, picture: picture.toDataURL("image/jpeg", 0.88), faces: analysis.faces.map(facePictures),
      date: new Date().toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short" }) });
  };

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
  const alone = !onFilm && !comparing;
  const working = busy && busy.id === current ? busy : undefined;
  const faces = exhibit?.analysis?.faces ?? [];
  const info = LENSES.find((l) => l.id === lens)!;
  const sample = current === undefined ? undefined : samples[-1 - current];
  const again = () => { if (exhibit) void fetchSample(exhibit).then(({ id, file }) => { if (file) void examine(id, file); }, missing); };
  const compare = () => void Promise.all(exhibits.map(fetchSample)).then(() => setComparing(true), missing);

  return (
    <div className={`bench${dragging ? " dragging" : ""}`} ref={bench}>
      <div className="opening">{children}</div>
      <div className="add">
        <button className="button primary" onClick={() => picker.current?.click()}>{full ? "Choose a photo or video" : "Choose a photo"}</button>
        <p className="small soft">or drop it anywhere, or paste it. It never leaves this device.</p>
        <input ref={picker} type="file" accept={full ? `${ACCEPT},video/mp4,video/webm,video/quicktime` : ACCEPT} multiple hidden
          onChange={(event) => { void put(Array.from(event.target.files ?? [])); event.target.value = ""; }} />
        <p className="problem" role="alert">{message}</p>
      </div>

      <section className="stage" aria-label="The picture" hidden={!alone}>
        <Loupe exhibit={exhibit} lens={lens} start={sample?.spot} later={below} onUnsupported={() => setNoLoupe(true)} />
        {(exhibit?.note || exhibit?.credit) && (
          <p className="note small">
            {exhibit.note}{" "}
            {exhibit.credit && <span className="soft">{exhibit.credit.url ? <a href={exhibit.credit.url}>{exhibit.credit.text}</a> : exhibit.credit.text}</span>}
          </p>
        )}
        <fieldset className="lenses">
          <legend>Lens</legend>
          <div>
            {LENSES.map((l, i) => (
              <label key={l.id}>
                <input type="radio" name="lens" checked={lens === l.id} onChange={() => setLens(l.id)} disabled={l.id === "model" && faces.length === 0} />
                <span>{l.name}</span><kbd>{i + 1}</kbd>
              </label>
            ))}
          </div>
          <p className="small soft">{info.meaning} {NOT_PROOF}</p>
          {noLoupe && <p className="small">The loupe needs WebGL2, which this browser does not offer.</p>}
        </fieldset>
      </section>

      {film && <div className="wide" hidden={!onFilm}><Film key={`${film.name} ${film.size} ${film.lastModified}`} file={film} engine={getEngine} onPick={(frame) => void pick(frame)} /></div>}
      {comparing && !onFilm && exhibit && ready(exhibit) && others.length > 0 && (
        <div className="wide"><Compare key={exhibit.id} first={exhibit} others={others.filter(ready)} onClose={() => setComparing(false)} /></div>
      )}

      <nav className="contact" aria-label="Pictures">
        <ul>
          {film && (
            <li>
              <button className={onFilm ? "chosen" : ""} aria-pressed={onFilm} onClick={() => { setOnFilm(true); setComparing(false); }}>
                <i className="reel" aria-hidden="true" /><span className="small">{film.name}</span>
              </button>
            </li>
          )}
          {exhibits.map((e) => {
            const chosen = e.id === current && !onFilm;
            return (
              <li key={e.id}>
                <button className={chosen ? "chosen" : ""} aria-pressed={chosen} onClick={() => show(e)}>
                  <img src={e.thumb} alt="" width="192" height="128" loading={below ? "lazy" : undefined} /><span className="small">{e.name}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      <aside className="reading" aria-label="Examination" hidden={!alone}>
        <section aria-live="polite">
          {working && <div className="working"><p>{working.text}</p><progress value={working.share} aria-label={working.text} /></div>}
          {exhibit?.error && !working && (
            <div className="plain">
              <h2>This could not be examined</h2>
              <p>{exhibit.error}</p>
              <button className="button" onClick={again}>Try again</button>
            </div>
          )}
          {exhibit?.analysis && !working && faces.length === 0 && (
            <div className="plain"><h2>No face found</h2><p>DeepTrace only looks at faces, so it has no opinion on this picture. The loupe still works.</p></div>
          )}
          {faces.length > 0 && !working && (
            <>
              <ol className="results">{faces.map((f, i) => <Result key={i} result={f} number={faces.length > 1 ? i + 1 : undefined} limits={model?.thresholds ?? null} />)}</ol>
              <Trust reliability={reliability} timings={exhibit!.analysis!.timings} />
            </>
          )}
          {exhibit?.sample && !working && !exhibit.analysis && !exhibit.error && (
            sample?.examine
              ? <div className="plain"><h2>Ready to examine</h2><p>The model is {downloadSize(model)} and is downloaded once.</p><button className="button" onClick={again}>Examine this photo</button></div>
              : <div className="plain"><h2>No face here</h2><p>This picture is for trying the loupe. Choose a photo of a person to have it examined.</p></div>
          )}
        </section>

        {full && exhibit && !working && (
          <div className="actions">
            {faces.length > 0 && <button className="button" onClick={writeNotes}>Save notes as PDF</button>}
            {others.length > 0 && <button className="button" onClick={compare}>Compare with another picture</button>}
          </div>
        )}
        {full && exhibit?.facts && exhibit.canvas && <Facts facts={exhibit.facts} canvas={exhibit.canvas} analysis={exhibit.analysis} />}
      </aside>
      {notes && <Notes data={notes} reliability={reliability} />}
    </div>
  );
}

const ready = (e: Exhibit): e is Exhibit & { canvas: HTMLCanvasElement } => Boolean(e.canvas);
const downloadSize = (model?: ModelInfo) => (model ? `${(model.bytes / 1e6).toFixed(1)} MB` : "8 MB");
