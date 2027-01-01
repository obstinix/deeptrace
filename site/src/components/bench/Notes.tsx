import type { FileFacts } from "../../lib/filefacts";
import { WORDS, type Reliability } from "../../lib/exhibit";
import type { Analysis, ModelInfo } from "../../lib/protocol";

export interface NotesData {
  name: string;
  picture: string;
  analysis: Analysis;
  faces: { crop: string; heat: string }[];
  facts?: FileFacts;
  model: ModelInfo;
  date: string;
}
const percent = (x: number) => `${(x * 100).toFixed(1)}%`;

export default function Notes({ data, reliability }: { data: NotesData; reliability: Reliability }) {
  const { analysis, model, facts } = data;
  const limits = model.thresholds;
  return (
    <article className="examination-notes" aria-hidden="true">
      <h1>DeepTrace examination notes</h1>
      <p><strong>These notes are an estimate by a computer program. They are not forensic certification and not proof.</strong></p>
      <img className="picture" src={data.picture} alt="" />
      {analysis.faces.map((face, i) => (
        <section key={i}>
          <img src={data.faces[i].crop} alt="" />
          <img src={data.faces[i].heat} alt="" />
          <div>
            <h2>Face {i + 1}, from the left: {face.outcome ? WORDS[face.outcome] : "Scored"}</h2>
            <p>Score {percent(face.pFake)}. Red areas pushed it towards fake, dark areas away from it.</p>
          </div>
        </section>
      ))}
      <dl>
        <dt>File</dt><dd>{data.name}</dd>
        {facts && <><dt>File SHA-256</dt><dd>{facts.sha256}</dd></>}
        <dt>Picture</dt><dd>{analysis.width} × {analysis.height} pixels</dd>
        <dt>Examined</dt><dd>{data.date}</dd>
        <dt>Model</dt><dd>{model.name}, SHA-256 {model.sha256}</dd>
        {limits && <><dt>Limits</dt><dd>No StyleGAN traces below {percent(limits.real_below)}, likely fake from {percent(limits.fake_above)}, inconclusive between them</dd></>}
      </dl>
      <h2>How far to trust this</h2>
      <ul>
        {reliability.trainedOn && <li>On test pictures like its training data, the model caught {percent(reliability.trainedOn.caught)} of the fakes and wrongly flagged {percent(reliability.trainedOn.wronglyFlagged)} of the real photos.</li>}
        {reliability.neverSeen && <li>On kinds of fakes it never saw, it caught {percent(reliability.neverSeen.caught)} and wrongly flagged {percent(reliability.neverSeen.wronglyFlagged)}.</li>}
        <li>It learned from faces made by StyleGAN only. A low score does not mean that a picture is real.</li>
        <li>Saving, resizing, cropping or filtering a picture can change the result.</li>
        <li>It has not been checked separately for people of different ages, genders or skin colours.</li>
      </ul>
    </article>
  );
}
