import { useState } from "react";
import { percent } from "../lib/percent";

interface Roc { false_positive_rate: number[]; true_positive_rate: number[]; threshold: number[] }

/** Move the limit and see what it costs, per 100 pictures of each kind. */
export default function Threshold({ roc, start, label }: { roc: Roc; start: number; label: string }) {
  const [limit, setLimit] = useState(start);
  // Points are ordered from strict to lenient: the last one whose threshold is still at or above the limit
  let i = 0;
  while (i + 1 < roc.threshold.length && roc.threshold[i + 1] >= limit) i++;
  const caught = roc.true_positive_rate[i];
  const flagged = roc.false_positive_rate[i];
  const size = 260;
  const line = roc.false_positive_rate.map((x, k) => `${k ? "L" : "M"}${(x * size).toFixed(1)} ${(size - roc.true_positive_rate[k] * size).toFixed(1)}`).join("");
  return (
    <div className="threshold">
      <svg viewBox={`-2 -2 ${size + 4} ${size + 4}`} role="img" aria-label={`ROC curve for ${label}. At this limit ${percent(caught)} of fakes are caught and ${percent(flagged)} of real photos wrongly flagged.`}>
        <path d={`M0 0V${size}H${size}`} className="axis" />
        <path d={`M0 ${size}L${size} 0`} className="chance" />
        <path d={line} className="curve" />
        <circle cx={flagged * size} cy={size - caught * size} r="7" />
      </svg>
      <div>
        <label>
          <span>Call it fake from a score of <b>{limit.toFixed(2)}</b></span>
          <input type="range" min="0.01" max="0.99" step="0.01" value={limit} onChange={(e) => setLimit(Number(e.target.value))} />
        </label>
        <p><b>{(100 - caught * 100).toFixed(1)}</b> of 100 fakes would be missed.</p>
        <p><b>{(flagged * 100).toFixed(1)}</b> of 100 real photos would be wrongly flagged.</p>
      </div>
    </div>
  );
}
