import { useEffect, useRef, useState } from "react";
import type { Analysis } from "../lib/protocol";
import "./compare.css";

export interface Comparable { id: number; name: string; canvas: HTMLCanvasElement; analysis?: Analysis }
const MAX_SIDE = 1400;
const STRONGER = 4;

/** Where b has to go to lie on a: [cos·s, sin·s, x, y] in a's pixels. Eyes on eyes if both have exactly one face. */
function placement(a: Comparable, b: Comparable): { matrix: [number, number, number, number]; eyes: boolean } {
  const [fa, fb] = [a, b].map(({ analysis, canvas }) => (analysis?.faces.length === 1 ? analysis.faces[0].face.eyes.map((v) => (v * canvas.width) / analysis.width) : undefined));
  if (fa && fb) {
    const [ax, ay] = [fa[2] - fa[0], fa[3] - fa[1]];
    const [bx, by] = [fb[2] - fb[0], fb[3] - fb[1]];
    const d = bx * bx + by * by;
    const c = (ax * bx + ay * by) / d;
    const s = (ay * bx - ax * by) / d;
    return { matrix: [c, s, fa[0] - (c * fb[0] - s * fb[1]), fa[1] - (s * fb[0] + c * fb[1])], eyes: true };
  }
  const scale = Math.min(a.canvas.width / b.canvas.width, a.canvas.height / b.canvas.height);
  return { matrix: [scale, 0, (a.canvas.width - b.canvas.width * scale) / 2, (a.canvas.height - b.canvas.height * scale) / 2], eyes: false };
}

/** Two pictures on top of each other, with a line to wipe between them or only what differs. */
export default function Compare({ first, others, onClose }: { first: Comparable; others: Comparable[]; onClose: () => void }) {
  const [otherId, setOtherId] = useState(others[0].id);
  const [view, setView] = useState<"wipe" | "difference">("wipe");
  const [line, setLine] = useState(50);
  const top = useRef<HTMLCanvasElement>(null);
  const under = useRef<HTMLCanvasElement>(null);
  const other = others.find((o) => o.id === otherId) ?? others[0];
  const { matrix, eyes } = placement(first, other);
  const scale = Math.min(1, MAX_SIDE / Math.max(first.canvas.width, first.canvas.height));

  useEffect(() => {
    const width = Math.max(1, Math.round(first.canvas.width * scale));
    const height = Math.max(1, Math.round(first.canvas.height * scale));
    const [a, b] = [top.current!, under.current!].map((canvas) => {
      canvas.width = width;
      canvas.height = height;
      return canvas.getContext("2d", { willReadFrequently: true })!;
    });
    a.drawImage(first.canvas, 0, 0, width, height);
    b.fillStyle = "#808080"; // where the other picture does not reach
    b.fillRect(0, 0, width, height);
    const [c, s, x, y] = matrix.map((v) => v * scale);
    b.setTransform(c, s, -s, c, x, y);
    b.imageSmoothingQuality = "high";
    b.drawImage(other.canvas, 0, 0);
    b.resetTransform();
    if (view === "difference") {
      const [pa, pb] = [a, b].map((context) => context.getImageData(0, 0, width, height));
      for (let i = 0; i < pa.data.length; i++) if (i % 4 !== 3) pa.data[i] = Math.abs(pa.data[i] - pb.data[i]) * STRONGER;
      a.putImageData(pa, 0, 0);
    }
  }, [first, other, view]); // eslint-disable-line react-hooks/exhaustive-deps

  const wiping = view === "wipe";
  return (
    <section className="compare" aria-label="Compare two pictures">
      <header>
        <h2>Compare two pictures</h2>
        <button onClick={onClose}>Back to the loupe</button>
      </header>
      <div className="compare-controls">
        <label>Compare <b>{first.name}</b> with
          <select value={other.id} onChange={(e) => setOtherId(Number(e.target.value))}>
            {others.map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
          </select>
        </label>
        <fieldset>
          <legend className="visually-hidden">View</legend>
          <label><input type="radio" name="view" checked={wiping} onChange={() => setView("wipe")} /> Wipe</label>
          <label><input type="radio" name="view" checked={!wiping} onChange={() => setView("difference")} /> Difference</label>
        </fieldset>
      </div>
      <div className="pair" style={{ "--line": `${line}%`, "--ratio": first.canvas.width / first.canvas.height } as React.CSSProperties}>
        <canvas ref={under} />
        <canvas ref={top} className={wiping ? "wiped" : ""} />
        {wiping && <>
          <i aria-hidden="true" />
          <input type="range" min="0" max="100" value={line} onChange={(e) => setLine(Number(e.target.value))} aria-label={`Wipe line. ${first.name} is on the left, ${other.name} on the right.`} />
        </>}
      </div>
      <p>
        {wiping ? `${first.name} is left of the line, ${other.name} is right of it.` : `Black means no difference. Differences are shown ${STRONGER} times stronger than they are.`}{" "}
        {eyes ? "The pictures are lined up on the eyes." : "The pictures are lined up by their edges. With exactly one face in each, they are lined up on the eyes."}
      </p>
    </section>
  );
}
