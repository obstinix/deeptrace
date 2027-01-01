import { useCallback, useEffect, useRef, useState } from "react";
import { DAMAGES, toImageData, type Crop, type Damage } from "../lib/damage";
import { Engine } from "../lib/engine";
import type { FaceResult, Outcome } from "../lib/protocol";
import "./break.css";

interface Limits { real_below: number; fake_above: number }
type Curves = Record<string, number[]>;
const WORDS: Record<Outcome, string> = { likely_real: "likely real", inconclusive: "inconclusive", likely_fake: "likely fake" };
const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
const percent = (x: number) => `${(x * 100).toFixed(1)}%`;

const verdict = (p: number, limits: Limits | null): Outcome | null =>
  !limits ? null : p >= limits.fake_above ? "likely_fake" : p < limits.real_below ? "likely_real" : "inconclusive";

/** Index of the first level where the outcome is no longer the one for the untouched picture. */
export function flipAt(scores: number[], limits: Limits | null): number {
  const first = verdict(scores[0], limits);
  return first ? scores.findIndex((p) => verdict(p, limits) !== first) : -1;
}

const W = 720;
const H = 322;
const x = (i: number, n: number) => 66 + (i / (n - 1)) * (W - 86);
const y = (p: number) => 14 + (1 - p) * (H - 66);

export default function Break() {
  const engine = useRef<Engine>(undefined);
  const picker = useRef<HTMLInputElement>(null);
  const view = useRef<HTMLCanvasElement>(null);
  const chart = useRef<SVGSVGElement>(null);
  const run = useRef(0);
  const [face, setFace] = useState<FaceResult>();
  const [limits, setLimits] = useState<Limits | null>(null);
  const [curves, setCurves] = useState<Curves>({});
  const [chosen, setChosen] = useState<Damage>(DAMAGES[0]);
  const [level, setLevel] = useState(0);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [worst, setWorst] = useState("");

  const sweep = useCallback(async (crop: Crop, damage: Damage, job: number): Promise<number[] | undefined> => {
    const scores: number[] = [];
    for (const value of damage.levels) {
      const { pFake } = await engine.current!.score(await damage.apply(crop, value));
      if (run.current !== job) return undefined; // another picture was chosen meanwhile
      scores.push(pFake);
      const soFar = [...scores];
      setCurves((all) => ({ ...all, [damage.id]: soFar }));
    }
    return scores;
  }, []);

  const open = useCallback(async (file: Blob) => {
    const job = ++run.current;
    setError("");
    setWorst("");
    setCurves({});
    setLevel(0);
    setFace(undefined);
    setStatus("Loading the model");
    engine.current ??= new Engine();
    try {
      const { model } = await engine.current.load({ onProgress: (loaded, total) => setStatus(`Loading the model, ${(loaded / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`) });
      setLimits(model.thresholds);
      setStatus("Finding the face");
      const { faces } = await engine.current.analyse(file);
      if (run.current !== job) return;
      if (!faces.length) throw new Error("No face was found in this picture, so there is no score to break.");
      const size = (f: FaceResult) => (f.face.x2 - f.face.x1) * (f.face.y2 - f.face.y1);
      const largest = faces.reduce((a, b) => (size(b) > size(a) ? b : a));
      setFace(largest);
      setChosen(DAMAGES[0]);
      setStatus("Measuring");
      await sweep(largest.crop, DAMAGES[0], job);
    } catch (problem) {
      if (run.current === job) setError((problem as Error).message);
    } finally {
      if (run.current === job) setStatus("");
    }
  }, [sweep]);

  const choose = async (damage: Damage) => {
    setChosen(damage);
    setLevel(0);
    if (!face || (curves[damage.id]?.length ?? 0) === damage.levels.length || status) return;
    const job = run.current;
    setStatus("Measuring");
    await sweep(face.crop, damage, job).catch((problem) => setError((problem as Error).message));
    if (run.current === job) setStatus("");
  };

  const findWorst = async () => {
    if (!face) return;
    const job = run.current;
    let best: { damage: Damage; at: number; to: Outcome } | undefined;
    try {
      for (const damage of DAMAGES) {
        setStatus(`Trying ${damage.name.toLowerCase()}`);
        const known = curves[damage.id];
        const scores = known?.length === damage.levels.length ? known : await sweep(face.crop, damage, job);
        if (!scores) return;
        const at = flipAt(scores, limits);
        if (at > 0 && (!best || at < best.at)) best = { damage, at, to: verdict(scores[at], limits)! };
      }
      if (best) {
        setChosen(best.damage);
        setLevel(best.at);
        setWorst(`The smallest change that flips the answer is ${best.damage.name.toLowerCase()}, ${best.damage.label(best.damage.levels[best.at])}. It turns the answer into "${WORDS[best.to]}".`);
      } else setWorst("Nothing on this page flips the answer for this face.");
    } catch (problem) {
      setError((problem as Error).message);
    } finally {
      if (run.current === job) setStatus("");
    }
  };

  // Show the damaged crop
  useEffect(() => {
    if (!face || !view.current) return;
    let gone = false;
    void Promise.resolve(chosen.apply(face.crop, chosen.levels[level])).then((crop) => {
      if (!gone) view.current?.getContext("2d")!.putImageData(toImageData(crop), 0, 0);
    });
    return () => { gone = true; };
  }, [face, chosen, level]);

  const save = (blob: Blob, name: string) => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  const saveCsv = () => {
    const rows = DAMAGES.flatMap((d) => (curves[d.id] ?? []).map((p, i) => [d.id, d.levels[i], p.toFixed(5), verdict(p, limits) ?? ""].join(",")));
    save(new Blob([["damage,level,score,outcome", ...rows].join("\n") + "\n"], { type: "text/csv" }), "deeptrace-break.csv");
  };
  const savePng = async () => {
    const copy = chart.current!.cloneNode(true) as SVGSVGElement;
    const from = chart.current!.querySelectorAll<SVGElement>("*");
    copy.querySelectorAll<SVGElement>("*").forEach((node, i) => {
      const style = getComputedStyle(from[i]);
      for (const key of ["fill", "stroke", "stroke-width", "stroke-dasharray", "stroke-linecap", "font", "opacity"]) node.style.setProperty(key, style.getPropertyValue(key));
    });
    copy.setAttribute("width", String(W * 2));
    copy.setAttribute("height", String(H * 2));
    const image = new Image();
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(copy))}`;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = W * 2;
    canvas.height = H * 2;
    const context = canvas.getContext("2d")!;
    context.fillStyle = getComputedStyle(document.documentElement).backgroundColor;
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0);
    canvas.toBlob((blob) => blob && save(blob, `deeptrace-${chosen.id}.png`));
  };

  const scores = curves[chosen.id] ?? [];
  const n = chosen.levels.length;
  const flip = scores.length === n ? flipAt(scores, limits) : -1;
  const now = scores[level];
  const outcome = now === undefined ? null : verdict(now, limits);

  return (
    <div className="break">
      <div className="start">
        <button className="add" onClick={() => picker.current?.click()}>Choose a photo</button>
        <button onClick={() => void fetch(`${base}how/photo.png`).then((r) => r.blob()).then(open)}>Use a drawn face</button>
        <input ref={picker} type="file" hidden accept="image/jpeg,image/png,image/webp" onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void open(file); }} />
        <p>Your photo never leaves this device.</p>
      </div>
      <p className="status" role="status">{status && `${status}…`}</p>
      {error && <p className="problem" role="alert">{error}</p>}

      {face && (
        <div className="lab">
          <figure>
            <canvas ref={view} width="320" height="320" role="img" aria-label={`The face with ${chosen.name.toLowerCase()}: ${chosen.label(chosen.levels[level])}`} />
            <figcaption aria-live="polite">
              <b>{now === undefined ? "…" : percent(now)}</b> {outcome && <span className={outcome}>{WORDS[outcome]}</span>}
            </figcaption>
          </figure>
          <div>
            <fieldset>
              <legend>What happens to the picture</legend>
              {DAMAGES.map((d) => (
                <label key={d.id}><input type="radio" name="damage" checked={d.id === chosen.id} onChange={() => void choose(d)} /><span>{d.name}</span></label>
              ))}
            </fieldset>
            <label className="strength">
              <span>{chosen.name}: <b>{chosen.label(chosen.levels[level])}</b></span>
              <input type="range" min="0" max={n - 1} value={level} onChange={(e) => setLevel(Number(e.target.value))} aria-valuetext={chosen.label(chosen.levels[level])} />
            </label>
            <svg ref={chart} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Score for each strength of ${chosen.name.toLowerCase()}. ${flip > 0 ? `The answer changes at ${chosen.label(chosen.levels[flip])}.` : "The answer does not change."}`}>
              {limits && <rect className="zone" x={x(0, n)} width={x(n - 1, n) - x(0, n)} y={y(limits.fake_above)} height={Math.max(1.5, y(limits.real_below) - y(limits.fake_above))} />}
              <path className="axis" d={`M${x(0, n)} ${y(1)}V${y(0)}H${x(n - 1, n)}`} />
              <text x="0" y={y(1) + 12}>fake</text><text x="0" y={y(0)}>real</text>
              <text x={x(0, n)} y={H - 6}>untouched</text><text x={x(n - 1, n)} y={H - 6} textAnchor="end">{chosen.label(chosen.levels[n - 1])}</text>
              <path className="curve" d={scores.map((p, i) => `${i ? "L" : "M"}${x(i, n).toFixed(1)} ${y(p).toFixed(1)}`).join("")} />
              {scores.map((p, i) => <circle key={i} className={i === level ? "here" : "dot"} cx={x(i, n)} cy={y(p)} r={i === level ? 9 : 4} />)}
              {flip > 0 && <path className="pencil" d={`M${x(flip, n) - 19} ${y(scores[flip]) + 5}q4 -25 24 -21q17 5 13 22q-7 17 -25 13q-16 -6 -11 -22`} />}
            </svg>
            <p className="verdict">{scores.length < n ? "" : flip > 0
              ? `The answer changes at ${chosen.label(chosen.levels[flip])}: from "${WORDS[verdict(scores[0], limits)!]}" to "${WORDS[verdict(scores[flip], limits)!]}".`
              : "The answer stays the same all the way."}</p>
            <div className="tools">
              <button onClick={() => void findWorst()} disabled={!!status}>Find the worst case</button>
              <button onClick={saveCsv} disabled={!!status}>Save as CSV</button>
              <button onClick={() => void savePng()} disabled={!!status}>Save the curve as PNG</button>
            </div>
            {worst && <p className="worst" role="status">{worst}</p>}
          </div>
        </div>
      )}
    </div>
  );
}
