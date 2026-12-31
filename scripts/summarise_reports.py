"""Collect every evaluation report into reports/summary.json and put the results table in the README.

    python scripts/summarise_reports.py          # write both
    python scripts/summarise_reports.py --check  # fail if either is out of date (used in CI)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3", "vit_b16": "ViT-B/16", "ensemble": "Ensemble"}
# report file, name in the summary, name for people
TESTS = (
    ("validation_gan140k", "validation", "StyleGAN faces, validation"),
    ("gan140k_standard", "test", "StyleGAN faces, test"),
    ("deepfakeface_unseen", "unseen", "DeepFakeFace, never trained on"),
)
SCOPE = "AI-generated faces only; not trained on face swaps"
KEYS = ("balanced_accuracy", "auc", "recall", "false_positive_rate", "equal_error_rate", "precision", "f1", "calibration_error")
START, END = "<!-- results:start -->", "<!-- results:end -->"


def build() -> dict:
    summary: dict = {"scope": SCOPE, "models": {}}
    for model, title in MODELS.items():
        results = {}
        for file, key, label in TESTS:
            path = ROOT / "reports" / model / f"{file}.json"
            if not path.exists():
                results[key] = None  # shown as "not measured yet"
                continue
            report = json.loads(path.read_text(encoding="utf-8"))
            level = report.get("video_level") or report["image_level"]
            results[key] = {
                "label": label, "report": path.relative_to(ROOT).as_posix(), "dataset": report["dataset"],
                "split": report["split"], "counts": level["counts"], "threshold": level["threshold"],
                "checkpoint_sha256": report["checkpoint_sha256"], **{k: level[k] for k in KEYS},
                "confidence_95": {k: level["confidence_95"][k] for k in KEYS if k in level["confidence_95"]},
                "called_fake_by_source": report.get("called_fake_by_source"),
            }
        if any(results.values()):
            summary["models"][model] = {"title": title, **results}
    return summary


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def table(summary: dict) -> str:
    lines = [f"Scope: {summary['scope']}.", "",
             "| Model | Test | Balanced accuracy (95% interval) | AUC | Fakes caught | Real photos wrongly flagged |",
             "|---|---|---|---|---|---|"]
    for model in summary["models"].values():
        for _, key, label in TESTS[1:]:
            r = model[key]
            if r is None:
                lines.append(f"| {model['title']} | {label} | not measured yet | | | |")
                continue
            low, high = r["confidence_95"]["balanced_accuracy"]
            lines.append(f"| {model['title']} | {label} | {percent(r['balanced_accuracy'])} ({percent(low)} to {percent(high)}) "
                         f"| {r['auc']:.4f} | {percent(r['recall'])} | {percent(r['false_positive_rate'])} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summary = build()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if START not in readme or END not in readme:
        sys.exit(f"README.md needs the markers {START} and {END}")
    before, rest = readme.split(START, 1)
    wanted = {
        ROOT / "README.md": f"{before}{START}\n{table(summary)}\n{END}{rest.split(END, 1)[1]}",
        ROOT / "reports" / "summary.json": json.dumps(summary, indent=2) + "\n",
    }
    stale = [p for p, text in wanted.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if args.check:
        if stale:
            sys.exit("out of date, run scripts/summarise_reports.py: " + ", ".join(p.name for p in stale))
        return
    for path in stale:
        path.write_text(wanted[path], encoding="utf-8")
        print(f"updated {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
