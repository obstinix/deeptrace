"""Collect every evaluation report into reports/summary.json, put the results table in the README,
and write TRAINING_LOG.md from the records of the training runs.

    python scripts/summarise_reports.py          # write all three
    python scripts/summarise_reports.py --check  # fail if one is out of date (used in CI)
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


def read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_section(title: str, text: str, training: dict, validation: dict | None) -> str:
    t, best = training["training"], training["best"]
    lines = [f"## {title}", "", *([text, ""] if text else []), "| | |", "|---|---|",
             f"| Model | {MODELS[training['architecture']]}, {training['parameters'] / 1e6:.1f} million parameters |",
             f"| Computer | {training['device']}, PyTorch {training['torch']} |",
             f"| Settings | {len(training['epochs'])} of {t['epochs']} epochs, batch {t['batch_size']} in {t['accumulate']} part(s), "
             f"learning rate {t['lr_backbone_first']:g} to {t['lr_backbone']:g} for the backbone and {t['lr_head']:g} for the last layer |",
             f"| Time | {training['training_minutes']:.0f} minutes of training |",
             f"| Best epoch | {best['epoch']}, validation AUC {best['auc']:.5f} |"]
    if validation:
        m = validation["image_level"]
        low, high = m["confidence_95"]["balanced_accuracy"]
        lines.append(f"| Validation | balanced accuracy {100 * m['balanced_accuracy']:.2f}% ({100 * low:.2f}% to {100 * high:.2f}%), "
                     f"{100 * m['recall']:.2f}% of fakes caught, {100 * m['false_positive_rate']:.2f}% of real photos wrongly flagged |")
    return "\n".join(lines) + "\n"


def training_log() -> str:
    reports = ROOT / "reports"
    parts = ["# Training log\n", "Written by `scripts/summarise_reports.py` from the files in `reports/`. Every model was trained on "
             "StyleGAN faces and real photos, and every choice was made on validation pictures. Results on the test sets are in the "
             "[README](README.md#results).\n\nEarlier entries were withdrawn: they described runs whose reports are missing, and "
             "results that were measured on synthetic test data.\n", "# Final models\n"]
    for model, title in MODELS.items():
        for path in sorted((reports / model).glob("training_*.json")):
            parts.append(run_section(title, "", read(path), read(reports / model / path.name.replace("training", "validation"))))
    ensemble = read(reports / "ensemble" / "selection_gan140k.json")
    if ensemble:
        d = ensemble["difference_in_balanced_accuracy"]
        names = {**MODELS, "mean": "the mean of all models", "logistic regression": "logistic regression over all models"}
        parts.append(f"## Combining the models\n\nThe best combination ({names[ensemble['best_combination']]}) differs from the best single model "
                     f"({names[ensemble['best_single']]}) by {100 * d['value']:+.2f} points of balanced accuracy on damaged validation pictures, "
                     f"95% interval {100 * d['confidence_95'][0]:+.2f} to {100 * d['confidence_95'][1]:+.2f}. "
                     f"{'It is used.' if ensemble['kept'] else 'That is not a clear gain, so it is not used.'}\n")
    parts.append("# Experiments\n\nOne change at a time. A change is kept only if something improves beyond the 95% intervals and nothing gets worse beyond them.\n")
    steps = {e["after"]: e for e in read(reports / "experiments" / "log.json") or []}
    for folder in sorted(p for p in (reports / "experiments").iterdir() if p.is_dir()):
        training = read(folder / "training.json")
        if training is None:
            continue
        text, step = "", steps.get(folder.name)
        if step:
            listed = {k: ", ".join(f"`{c}`" for c in step[f"{k}_beyond_interval"]) or "nothing" for k in ("better", "worse")}
            text = (f"Change against `{step['before']}`: {step['change']}. Clearly better: {listed['better']}. Clearly worse: {listed['worse']}. "
                    f"**{'Kept' if step['kept_by_rule'] else 'Not kept'}.**")
        elif folder.name == "shuffled-labels":
            text = "A check for cheating: the labels were shuffled, so the model must not learn anything. An AUC near 0.5 or below is the right result."
        parts.append(run_section(f"`{folder.name}`", text, training, read(folder / "validation_gan140k.json")))
    return "\n".join(parts)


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
        ROOT / "TRAINING_LOG.md": training_log(),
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
