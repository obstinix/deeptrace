#!/usr/bin/env python3
"""Study a model's mistakes on the VALIDATION split.

    python training/analyse.py --checkpoint runs/efficientnet_b0-gan140k/best.pth --manifest data/manifests/gan140k.csv

Writes reports/<model>/validation_<dataset>.json, and contact sheets of the most confident
mistakes to data/errors/, which is not committed. It cannot read the test split.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from deepfake_recognition.checkpoint import load_model  # noqa: E402
from deepfake_recognition.data.manifest import ManifestDataset  # noqa: E402
from deepfake_recognition.evaluation import write_report  # noqa: E402
from deepfake_recognition.labels import FAKE, REAL, p_fake_from_logits  # noqa: E402
from evaluate import evaluate, predict_logits  # noqa: E402


def error_sheet(dataset: ManifestDataset, indices: np.ndarray, scores: np.ndarray, path: Path, size: int = 180) -> None:
    sheet = Image.new("RGB", (10 * size, max(1, -(-len(indices) // 10)) * (size + 14)))
    draw = ImageDraw.Draw(sheet)
    for n, i in enumerate(indices):
        x, y = n % 10 * size, n // 10 * (size + 14)
        sheet.paste(Image.fromarray(dataset.crop(int(i))).resize((size, size), Image.LANCZOS), (x, y))
        draw.text((x + 3, y + size + 1), f"{scores[i]:.4f}", fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=93)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--name", help="report name; default is the architecture")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    report = evaluate(args.checkpoint, args.manifest, "validation", "val", device)
    name = args.name or report["model"]
    model, meta = load_model(args.checkpoint, device)
    dataset = ManifestDataset(args.manifest, "val", meta["preprocess"]["input_size"])
    scores, labels = p_fake_from_logits(predict_logits(model, dataset, device)), dataset.targets()
    false_alarms = np.flatnonzero((labels == REAL) & (scores >= 0.5))
    missed = np.flatnonzero((labels == FAKE) & (scores < 0.5))
    false_alarms, missed = false_alarms[np.argsort(-scores[false_alarms])], missed[np.argsort(scores[missed])]
    for kind, indices in (("false_positives", false_alarms), ("false_negatives", missed)):
        error_sheet(dataset, indices[:50], scores, ROOT / "data" / "errors" / f"{name}_{kind}.jpg")
        np.savetxt(ROOT / "data" / "errors" / f"{name}_{kind}.txt",
                   [f"{scores[i]:.5f} {dataset.rows[i].path}" for i in indices], fmt="%s")
    write_report(ROOT / "reports" / name / f"validation_{dataset.dataset_id}.json", report)
    for key, value in report["image_level"].items():
        if key not in ("roc", "confidence_95", "bootstrap"):
            print(f"{key:22s} {value}  {report['image_level']['confidence_95'].get(key, '')}")


if __name__ == "__main__":
    main()
