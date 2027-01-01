import { useMemo } from "react";
import { WORDS, percent, type Reliability } from "../../lib/exhibit";
import { facePictures } from "../../lib/facepictures";
import type { Analysis, FaceResult } from "../../lib/protocol";

interface Limits { real_below: number; fake_above: number }

export function Scale({ score, limits }: { score: number; limits: Limits | null }) {
  const words = limits ? ` Under ${percent(limits.real_below)} counts as no traces, from ${percent(limits.fake_above)} as likely fake.` : "";
  return (
    <div className="scale" role="img" aria-label={`Score ${percent(score)}, from 0 for no traces to 100 for fake.${words}`}>
      {limits && <i style={{ left: `${limits.real_below * 100}%`, right: `${100 - limits.fake_above * 100}%` }} />}
      <b style={{ left: `${score * 100}%` }} />
    </div>
  );
}

export function Result({ result, number, limits }: { result: FaceResult; number?: number; limits: Limits | null }) {
  const { pFake, outcome } = result;
  const pictures = useMemo(() => facePictures(result), [result]);
  return (
    <li className={`result ${outcome ?? ""}`}>
      <h2><span data-pencil="under" data-inset="0">{number && <span className="face-number">Face {number}: </span>}{outcome ? WORDS[outcome] : "Scored"}</span></h2>
      <Scale score={pFake} limits={limits} />
      <p className="ends small soft figure"><span>No traces</span><span>Score {percent(pFake)}</span><span>Fake</span></p>
      <figure>
        <img src={pictures.crop} alt="The face, turned upright and cut out" width="320" height="320" />
        <img src={pictures.heat} alt="The same face as a heatmap" width="320" height="320" />
        <figcaption className="small soft">Left, what the model looked at. Right, what moved the score: red towards fake, dark away from it.</figcaption>
      </figure>
    </li>
  );
}

export function Trust({ reliability, timings }: { reliability: Reliability; timings: Analysis["timings"] }) {
  const { trainedOn, neverSeen } = reliability;
  return (
    <div className="trust small">
      {neverSeen && (
        <p><strong>This model knows one kind of fake.</strong> It learned from faces made by StyleGAN. In tests with face swaps, inpainting and text-to-image pictures it caught {percent(neverSeen.caught)} of them, so a low score does not mean that a picture is real.</p>
      )}
      {trainedOn && <p>On StyleGAN faces it caught {percent(trainedOn.caught)} and wrongly flagged {percent(trainedOn.wronglyFlagged)} of the real photos.</p>}
      <p className="soft figure">Finding faces took {timings.find.toFixed(0)} ms, lining them up {timings.align.toFixed(0)} ms, scoring {timings.score.toFixed(0)} ms.</p>
    </div>
  );
}
