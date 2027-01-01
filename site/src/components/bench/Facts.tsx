import type { FileFacts } from "../../lib/filefacts";
import type { Analysis } from "../../lib/protocol";

export default function Facts({ facts, canvas, analysis }: { facts: FileFacts; canvas: HTMLCanvasElement; analysis?: Analysis }) {
  return (
    <details className="facts">
      <summary>File facts</summary>
      <dl className="small">
        <dt>Format</dt><dd>{facts.kind}, {(facts.bytes / 1024).toFixed(0)} KB</dd>
        <dt>Size</dt><dd>{analysis?.width ?? canvas.width} × {analysis?.height ?? canvas.height} pixels</dd>
        {facts.exif.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
        <dt>Content Credentials</dt><dd>{facts.credentials ? "Present, but not checked here" : "None"}</dd>
        <dt>SHA-256</dt><dd><code className="hash">{facts.sha256}</code></dd>
      </dl>
      <p className="small soft">{facts.exif.length ? "Camera details can be edited." : "There are no camera details."} Missing details prove nothing: most apps remove them.</p>
    </details>
  );
}
