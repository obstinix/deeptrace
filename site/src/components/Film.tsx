import { useEffect, useRef, useState } from "react";
import type { Engine } from "../lib/engine";
import type { Analysis, Outcome } from "../lib/protocol";
import { MAX_SECONDS, VideoReader, frameTimes } from "../lib/video";
import "./film.css";

interface Frame {
  time: number;
  thumb: string;
  picture: Blob;
  analysis: Analysis;
  /** The most suspicious face. Undefined: no face in this frame. */
  score?: number;
  outcome?: Outcome | null;
}
export interface Picked { picture: Blob; analysis: Analysis; name: string }
interface Props {
  file: File;
  engine: () => Engine;
  onPick: (frame: Picked) => void;
}

const SHORT: Record<Outcome, string> = { likely_real: "Likely real", inconclusive: "Inconclusive", likely_fake: "Likely fake" };
const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(1).padStart(4, "0")}`;
const percent = (x: number) => `${Math.round(x * 100)}%`;
const frames = (n: number) => `${n} ${n === 1 ? "frame" : "frames"}`;

function thumbnail(canvas: HTMLCanvasElement): string {
  const small = document.createElement("canvas");
  small.width = 240;
  small.height = Math.max(1, Math.round((240 * canvas.height) / canvas.width));
  small.getContext("2d")!.drawImage(canvas, 0, 0, small.width, small.height);
  return small.toDataURL("image/jpeg", 0.75);
}

/** A video as a contact sheet: every sampled frame is examined as a photo of its own. */
export default function Film({ file, engine, onPick }: Props) {
  const [sheet, setSheet] = useState<Frame[]>([]);
  const [plan, setPlan] = useState<{ count: number; duration: number }>();
  const [status, setStatus] = useState("Opening the video");
  const [error, setError] = useState("");
  const [limits, setLimits] = useState<{ real_below: number; fake_above: number } | null>(null);
  const getEngine = useRef(engine);

  useEffect(() => {
    let gone = false;
    const reader = new VideoReader(file);
    const examine = async () => {
      await reader.open();
      const times = frameTimes(reader.duration);
      if (gone) return;
      setPlan({ count: times.length, duration: reader.duration });
      setStatus("Loading the model");
      const { model } = await getEngine.current().load();
      if (gone) return;
      setLimits(model.thresholds);
      for (const [i, time] of times.entries()) {
        setStatus(`Examining frame ${i + 1} of ${times.length}`);
        const { canvas } = await reader.still(time);
        const picture = await new Promise<Blob>((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("A frame could not be read."))), "image/jpeg", 0.95));
        const analysis = await getEngine.current().analyse(await createImageBitmap(canvas));
        if (gone) return;
        analysis.faces.sort((a, b) => a.face.x1 - b.face.x1);
        const worst = analysis.faces.reduce<(typeof analysis.faces)[number] | undefined>((a, b) => (a && a.pFake >= b.pFake ? a : b), undefined);
        setSheet((all) => [...all, { time, thumb: thumbnail(canvas), picture, analysis, score: worst?.pFake, outcome: worst?.outcome }]);
      }
      setStatus("");
    };
    examine().catch((reason: Error) => { if (!gone) { setError(reason.message); setStatus(""); } }).finally(() => reader.close());
    return () => { gone = true; };
  }, [file]);

  const scored = sheet.filter((f) => f.score !== undefined);
  const count = (outcome: Outcome) => scored.filter((f) => f.outcome === outcome).length;
  const pick = (f: Frame) => onPick({ picture: f.picture, analysis: f.analysis, name: `${clock(f.time)}, ${file.name}` });

  return (
    <section className="film" aria-label="The video">
      <header>
        <h2>{file.name}</h2>
        <div aria-live="polite">
          {error && <p className="film-error">{error}</p>}
          {status && <p className="status">{status}</p>}
          {!status && !error && (scored.length === 0
            ? <p className="status">No face was found in any frame, so DeepTrace has no opinion on this video.</p>
            : (
              <p className="status">
                {limits ? `Of ${frames(scored.length)} with a face: ${count("likely_fake")} likely fake, ${count("inconclusive")} inconclusive, ${count("likely_real")} likely real.`
                  : `${frames(scored.length)} with a face.`}
              </p>
            ))}
        </div>
        {status && plan && <progress value={sheet.length} max={plan.count} aria-label="Frames examined" />}
        <p className="film-note">
          Every frame is examined as a photo of its own, and its most suspicious face counts. This has not been tested on a collection of videos.
          {plan && plan.duration > MAX_SECONDS && ` Only the first ${MAX_SECONDS} seconds are examined, to keep this quick.`}
        </p>
      </header>

      {plan && scored.length > 0 && (<>
        <svg className="timeline" viewBox={`0 0 ${plan.count} 100`} preserveAspectRatio="none" role="img"
          aria-label={`Scores over time, from ${percent(Math.min(...scored.map((f) => f.score!)))} to ${percent(Math.max(...scored.map((f) => f.score!)))}.`}>
          {limits && <rect className="zone" x="0" width={plan.count} y={100 - limits.fake_above * 100} height={(limits.fake_above - limits.real_below) * 100} />}
          {sheet.map((f, i) => f.score !== undefined && <rect key={f.time} className="bar" x={i + 0.15} width="0.7" y={100 - Math.max(1.5, f.score * 100)} height={Math.max(1.5, f.score * 100)} />)}
        </svg>
        <p className="timeline-key"><span>Score of each frame: the taller, the more like a fake.{limits && " Yellow is inconclusive."}</span></p>
      </>)}

      <ol className="sheet">
        {sheet.map((f) => (
          <li key={f.time}>
            <button className={f.outcome ?? ""} onClick={() => pick(f)} title="Look at this frame with the loupe">
              <img src={f.thumb} alt="" />
              <span className="edge-print">{clock(f.time)}</span>
              <span>{f.score === undefined ? "No face" : `${f.outcome ? `${SHORT[f.outcome]}, ` : ""}${percent(f.score)}`}</span>
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}
