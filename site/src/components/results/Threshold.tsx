import { useState } from "react";

export interface Roc { false_positive_rate: number[]; true_positive_rate: number[]; threshold: number[] }
interface Test { name: string; roc: Roc }

const SIZE = 240;

function at(roc: Roc, limit: number): { caught: number; flagged: number } {
  const { threshold, true_positive_rate: caught, false_positive_rate: flagged } = roc;
  let i = 0;
  while (i + 1 < threshold.length && threshold[i + 1] >= limit) i++;
  const next = Math.min(i + 1, threshold.length - 1);
  const gap = threshold[i] - threshold[next];
  const part = Number.isFinite(gap) && gap > 0 ? Math.max(0, Math.min(1, (threshold[i] - limit) / gap)) : 0;
  const between = (values: number[]) => values[i] + (values[next] - values[i]) * part;
  return { caught: between(caught), flagged: between(flagged) };
}

export default function Threshold({ tests, start }: { tests: Test[]; start: number }) {
  const [limit, setLimit] = useState(start);
  return (
    <div className="threshold">
      <label>
        <span>Call it fake from a score of <b className="figure">{limit.toFixed(2)}</b></span>
        <input type="range" min="0.01" max="0.99" step="0.01" value={limit} onChange={(event) => setLimit(Number(event.target.value))} />
      </label>
      <div className="curves">
        {tests.map(({ name, roc }) => {
          const { caught, flagged } = at(roc, limit);
          const line = roc.false_positive_rate.map((x, i) => `${i ? "L" : "M"}${(x * SIZE).toFixed(1)} ${(SIZE - roc.true_positive_rate[i] * SIZE).toFixed(1)}`).join("");
          return (
            <figure key={name}>
              <svg viewBox={`-10 -10 ${SIZE + 20} ${SIZE + 20}`} aria-hidden="true">
                <path className="axis" d={`M0 0V${SIZE}H${SIZE}`} />
                <path className="chance" d={`M0 ${SIZE}L${SIZE} 0`} />
                <path className="curve" d={line} />
                <circle cx={flagged * SIZE} cy={SIZE - caught * SIZE} r="7" />
              </svg>
              <figcaption aria-live="polite">
                <h3>{name}</h3>
                <p className="figure">Of 100 fakes it catches {(caught * 100).toFixed(1)}. Of 100 real photos it wrongly flags {(flagged * 100).toFixed(1)}.</p>
              </figcaption>
            </figure>
          );
        })}
      </div>
    </div>
  );
}
