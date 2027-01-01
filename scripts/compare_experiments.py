from __future__ import annotations

import argparse
import json
from pathlib import Path

DESCRIPTION = """Compare experiments on VALIDATION: clean pictures and every kind of damage.

    python scripts/compare_experiments.py b0-1-baseline b0-2-noise

Prints both, marks differences larger than the 95% intervals, and records the comparison in
reports/experiments/log.json. A change is kept only if something improves beyond the intervals
and nothing gets worse beyond them.
"""

FOLDER = Path(__file__).resolve().parents[1] / "reports" / "experiments"


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--change", default="", help="what was changed, in words")
    args = parser.parse_args()
    results = {n: json.loads((FOLDER / n / "stress_gan140k.json").read_text(encoding="utf-8"))["conditions"] for n in (args.before, args.after)}
    better, worse, rows = [], [], {}
    print(f"{'condition':20s} {'TPR':>14s} {'FPR':>14s} {'balanced accuracy':>20s}")
    for name, old in results[args.before].items():
        new = results[args.after].get(name)
        if new is None:
            continue
        (old_low, old_high), (new_low, new_high) = (m["confidence_95"]["balanced_accuracy"] for m in (old, new))
        mark = "better" if new_low > old_high else "worse" if new_high < old_low else ""
        if mark:
            (better if mark == "better" else worse).append(name)
        rows[name] = {k: [old[k], new[k]] for k in ("balanced_accuracy", "recall", "false_positive_rate", "auc")}
        print(f"{name:20s} {old['recall']:.4f} {new['recall']:.4f}  {old['false_positive_rate']:.4f} {new['false_positive_rate']:.4f}  "
              f"{old['balanced_accuracy']:.4f} {new['balanced_accuracy']:.4f}  {mark}")
    kept = bool(better) and not worse
    print(f"better: {better}\nworse: {worse}\nkept: {kept}")
    path = FOLDER / "log.json"
    log = [e for e in json.loads(path.read_text(encoding="utf-8")) if (e["before"], e["after"]) != (args.before, args.after)] if path.exists() else []
    log.append({"before": args.before, "after": args.after, "change": args.change, "split": "val",
                "better_beyond_interval": better, "worse_beyond_interval": worse, "kept_by_rule": kept, "conditions": rows})
    path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
