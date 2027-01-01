import { CROP_SIZE } from "../lib/preprocess";
import type { FileFacts } from "../lib/filefacts";
import type { Analysis, FaceResult, ModelInfo, Outcome } from "../lib/protocol";
import "./notes.css";

export interface NotesData {
  name: string;
  picture: string;
  analysis: Analysis;
  faces: { crop: string; heat: string }[];
  facts?: FileFacts;
  model: ModelInfo;
  date: string;
}
const WORDS: Record<Outcome, string> = { likely_real: "Likely real", inconclusive: "Inconclusive", likely_fake: "Likely fake" };
const percent = (x: number) => `${(x * 100).toFixed(1)}%`;

/** The aligned face, and the same face with the model's map over it. */
export function facePictures({ crop, cam }: FaceResult): { crop: string; heat: string } {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = CROP_SIZE;
  const context = canvas.getContext("2d")!;
  const pixels = new ImageData(CROP_SIZE, CROP_SIZE);
  for (let i = 0; i < CROP_SIZE * CROP_SIZE; i++) pixels.data.set([crop[i * 3], crop[i * 3 + 1], crop[i * 3 + 2], 255], i * 4);
  context.putImageData(pixels, 0, 0);
  const plain = canvas.toDataURL("image/jpeg", 0.9);
  const side = Math.sqrt(cam.length);
  const top = Math.max(...Array.from(cam, Math.abs), 1e-6);
  const cells = new ImageData(side, side);
  cam.forEach((v, i) => cells.data.set(v > 0 ? [224, 42, 20, (v / top) * 190] : [10, 12, 30, (-v / top) * 190], i * 4));
  const small = document.createElement("canvas");
  small.width = small.height = side;
  small.getContext("2d")!.putImageData(cells, 0, 0);
  context.imageSmoothingEnabled = true;
  context.drawImage(small, 0, 0, CROP_SIZE, CROP_SIZE);
  return { crop: plain, heat: canvas.toDataURL("image/jpeg", 0.9) };
}

/** Only visible on paper. The visitor's browser turns it into a PDF. */
export default function Notes({ data, reliability }: { data: NotesData; reliability: { trainedOn: Share; neverSeen: Share } }) {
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
            <p>Score {percent(face.pFake)}. Red areas pushed it towards fake, dark areas towards real.</p>
          </div>
        </section>
      ))}
      <dl>
        <dt>File</dt><dd>{data.name}</dd>
        {facts && <><dt>File SHA-256</dt><dd>{facts.sha256}</dd></>}
        <dt>Picture</dt><dd>{analysis.width} × {analysis.height} pixels</dd>
        <dt>Examined</dt><dd>{data.date}</dd>
        <dt>Model</dt><dd>{model.name}, SHA-256 {model.sha256}</dd>
        {limits && <><dt>Limits</dt><dd>Likely real below {percent(limits.real_below)}, likely fake from {percent(limits.fake_above)}, inconclusive between them</dd></>}
      </dl>
      <h2>How far to trust this</h2>
      <ul>
        {reliability.trainedOn && <li>On test pictures like its training data, the model caught {percent(reliability.trainedOn.caught)} of the fakes and wrongly flagged {percent(reliability.trainedOn.wronglyFlagged)} of the real photos.</li>}
        {reliability.neverSeen && <li>On kinds of fakes it never saw, it caught {percent(reliability.neverSeen.caught)} and wrongly flagged {percent(reliability.neverSeen.wronglyFlagged)}.</li>}
        <li>It learned from faces made by StyleGAN. It was not trained on face swaps.</li>
        <li>Saving, resizing, cropping or filtering a picture can change the result.</li>
        <li>It has not been checked separately for people of different ages, genders or skin colours.</li>
      </ul>
    </article>
  );
}
type Share = { caught: number; wronglyFlagged: number } | null;
