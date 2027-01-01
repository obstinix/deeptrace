from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DESCRIPTION = """Collect every evaluation report into reports/summary.json and write the generated tables of the README.

    python scripts/summarise_reports.py          # write both
    python scripts/summarise_reports.py --check  # fail if one is out of date (used in CI)
"""

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = {"efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3", "vit_b16": "ViT-B/16", "ensemble": "Ensemble"}
TESTS = (
    ("validation_gan140k", "validation", "StyleGAN faces, validation"),
    ("gan140k_standard", "test", "StyleGAN faces, test"),
    ("deepfakeface_unseen", "unseen", "DeepFakeFace, never trained on"),
)
SCOPE = "AI-generated faces only; not trained on face swaps"
KEYS = ("balanced_accuracy", "auc", "recall", "false_positive_rate", "equal_error_rate", "precision", "f1", "calibration_error")
KINDS = {"insight": "Face swap (InsightFace)", "inpainting": "Inpainting (Stable Diffusion)", "text2img": "Text to image (Stable Diffusion)", "wiki": "Real photos (IMDB-WIKI)"}
DAMAGE = {
    "clean": "Untouched", "jpeg_90": "JPEG, quality 90", "jpeg_70": "JPEG, quality 70", "jpeg_50": "JPEG, quality 50", "jpeg_30": "JPEG, quality 30",
    "downscale_half": "Half size", "downscale_quarter": "Quarter size", "blur_sigma_1": "Blur, sigma 1", "blur_sigma_2": "Blur, sigma 2",
    "blur_sigma_3": "Blur, sigma 3", "noise_sigma_5": "Noise, sigma 5", "noise_sigma_15": "Noise, sigma 15", "darker_40pct": "40% darker",
    "brighter_40pct": "40% brighter", "greyscale": "Black and white", "border_hidden_8pct": "Edges hidden", "crop_85pct": "Cropped to 85%", "crop_70pct": "Cropped to 70%",
}


def read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def build() -> dict:
    summary: dict = {"scope": SCOPE, "models": {}}
    for model, title in MODELS.items():
        results = {}
        for file, key, label in TESTS:
            path = REPORTS / model / f"{file}.json"
            report = read(path)
            if report is None:
                results[key] = None
                continue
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


def percent(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def with_range(result: dict, key: str) -> str:
    low, high = result["confidence_95"][key]
    return f"{percent(result[key])} ({100 * low:.2f} to {100 * high:.2f})"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(f"| {' | '.join(row)} |" for row in (head, ["---"] * len(head), *rows))


def results(summary: dict, key: str) -> str:
    rows = []
    for model in summary["models"].values():
        r = model[key]
        rows.append([model["title"], *(["not measured yet"] * 4 if r is None else
                                       [with_range(r, "balanced_accuracy"), "over 0.9999" if r["auc"] > 0.99995 else f"{r['auc']:.4f}", with_range(r, "recall"), with_range(r, "false_positive_rate")])])
    return table(["Model", "Balanced accuracy", "AUC", "Fakes caught", "Real photos wrongly flagged"], rows)


def kinds(summary: dict) -> str:
    models = [m for m in summary["models"].values() if m["unseen"]]
    return table(["Called fake", "Pictures", *(m["title"] for m in models)], [
        [name, f"{models[0]['unseen']['called_fake_by_source'][kind]['images']:,}",
         *(percent(m["unseen"]["called_fake_by_source"][kind]["called_fake"]) for m in models)] for kind, name in KINDS.items()])


def damage() -> str:
    found = {title: report["conditions"] for model, title in MODELS.items() if (report := read(REPORTS / model / "stress_gan140k.json"))}
    return table(["Damage", *found], [[name, *(percent(c[key]["balanced_accuracy"]) for c in found.values())] for key, name in DAMAGE.items()])


def check24() -> str:
    totals = read(REPORTS / "check24.json")["totals"]
    return table(["Called fake", "12 real photos", "6 StyleGAN faces", "6 Stable Diffusion XL faces"],
                 [[MODELS[m], *(str(t[k]) for k in ("real", "stylegan", "diffusion"))] for m, t in totals.items()])


def data() -> str:
    gan, other = read(REPORTS / "data" / "gan140k.json"), read(REPORTS / "data" / "deepfakeface.json")
    kept, near = gan["kept"], gan["dropped_duplicates"]["near"]
    rows = [[f"140k, {split}", f"{kept[f'{key}/real']:,}", f"{kept[f'{key}/fake']:,}"] for split, key in (("training", "train"), ("validation", "val"), ("test", "test"))]
    outcome = other["outcome"]
    rows.append(["DeepFakeFace, test only", f"{outcome['wiki']['kept']:,}", f"{sum(outcome[k]['kept'] for k in ('insight', 'inpainting', 'text2img')):,}"])
    dropped = (f"From {gan['images_read']:,} pictures of the 140k set, {gan['dropped_duplicates']['total_images_dropped']:,} near copies were dropped: training pictures "
               f"that resemble a test picture ({near['train also in test']:,}) or a validation picture ({near['train also in val']:,}), and validation pictures that "
               f"resemble a test picture ({near['val also in test']:,}). Some count twice. In {sum(gan['no_face_found'].values())} pictures no face was found.")
    small = ", ".join(f"{outcome[k]['no face of at least 100 px']:,} {name}" for k, name in (("wiki", "real photos"), ("insight", "face swaps"), ("inpainting", "inpainted pictures"), ("text2img", "text-to-image pictures")))
    edge = sum(o["face too close to the edge"] for o in outcome.values())
    hints = read(REPORTS / "data" / "gan140k_giveaways.json")["auc"]
    giveaways = (f"A classifier that never saw the face reached an AUC of {hints['file details']:.2f} from file details, {hints['borders']:.2f} from the borders and "
                 f"{hints['colour']:.2f} from colours, where 0.5 is guessing. So there are weak hints besides the face, but nothing that explains the results.")
    return (table(["Set", "Real", "Fake"], rows) + f"\n\n{dropped}\n\n{giveaways}\n\nFrom DeepFakeFace, pictures were read until there were enough with a face of at least 100 pixels. "
            f"Skipped on the way: {small} without such a face, and {edge:,} pictures with a face too close to the edge.")


def training() -> str:
    rows = []
    for model, title in MODELS.items():
        t = read(REPORTS / model / "training_gan140k.json")
        if t:
            s = t["training"]
            rows.append([title, f"{t['parameters'] / 1e6:.1f} million", str(len(t["epochs"])), str(t["best"]["epoch"]), str(s["batch_size"]),
                         f"{s['lr_backbone']:g}, {s['lr_head']:g}", f"{t['training_minutes']:.0f} min"])
    text = [table(["Model", "Parameters", "Epochs", "Best epoch", "Batch", "Learning rate, backbone and last layer", "Time"], rows), ""]
    for step in read(REPORTS / "experiments" / "log.json") or []:
        better, worse = (", ".join(DAMAGE[c].lower() for c in step[f"{k}_beyond_interval"]) or "nothing" for k in ("better", "worse"))
        text.append(f"- `{step['after']}` against `{step['before']}`: clearly better on {better}; clearly worse on {worse}. {'Kept' if step['kept_by_rule'] else 'Not kept'}.")
    shuffled = read(REPORTS / "experiments" / "shuffled-labels" / "training.json")
    if shuffled:
        text.append(f"- Labels shuffled on purpose, to look for leaks: best validation AUC {shuffled['best']['auc']:.3f}. Anything well above 0.5 would mean that the answer leaks.")
    choice = read(REPORTS / "ensemble" / "selection_gan140k.json")
    if choice:
        d = choice["difference_in_balanced_accuracy"]
        text.append(f"- All models combined, against the best single one: {100 * d['value']:+.2f} points of balanced accuracy on damaged validation pictures "
                    f"({100 * d['confidence_95'][0]:+.2f} to {100 * d['confidence_95'][1]:+.2f}). {'Used' if choice['kept'] else 'No clear gain, so not used'}.")
    return "\n".join(text)


def fill(readme: str, parts: dict[str, str]) -> str:
    for name, text in parts.items():
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        if readme.count(start) != 1 or readme.count(end) != 1:
            sys.exit(f"README.md needs the markers {start} and {end}, once each")
        before, rest = readme.split(start)
        readme = f"{before}{start}\n{text}\n{end}{rest.split(end)[1]}"
    return readme


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summary = build()
    parts = {"test": results(summary, "test"), "unseen": results(summary, "unseen"), "kinds": kinds(summary), "validation": results(summary, "validation"),
             "damage": damage(), "check24": check24(), "data": data(), "training": training()}
    wanted = {
        ROOT / "README.md": fill((ROOT / "README.md").read_text(encoding="utf-8"), parts),
        REPORTS / "summary.json": json.dumps(summary, indent=2) + "\n",
    }
    stale = [p for p, text in wanted.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if args.check:
        if stale:
            sys.exit("out of date, run scripts/summarise_reports.py: " + ", ".join(p.name for p in stale))
        return
    for path in stale:
        path.write_text(wanted[path], encoding="utf-8", newline="\n")
        print(f"updated {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
