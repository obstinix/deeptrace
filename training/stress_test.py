#!/usr/bin/env python3
"""How a model holds up when validation pictures are damaged the way the internet damages them.

    python training/stress_test.py --checkpoint runs/efficientnet_b0-gan140k/best.pth --manifest data/manifests/gan140k.csv

Damage is applied to the 320 px crop. Writes reports/<model>/stress_<dataset>.json.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from deepfake_recognition.checkpoint import file_sha256, load_model  # noqa: E402
from deepfake_recognition.data.manifest import CropLoader, ManifestDataset  # noqa: E402
from deepfake_recognition.evaluation import compute_metrics, git_state, write_report  # noqa: E402
from deepfake_recognition.labels import p_fake_from_logits  # noqa: E402
from evaluate import predict_logits  # noqa: E402

Damage = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def jpeg(quality: int) -> Damage:
    def apply(x, rng):
        _, data = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1]
    return apply


def downscale(factor: float) -> Damage:
    def apply(x, rng):
        h, w = x.shape[:2]
        small = cv2.resize(x, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return apply


def crop(share: float) -> Damage:
    """Keep the middle part and enlarge it, as a tighter framing would."""
    def apply(x, rng):
        h, w = x.shape[:2]
        ch, cw = round(h * share), round(w * share)
        top, left = (h - ch) // 2, (w - cw) // 2
        return cv2.resize(x[top:top + ch, left:left + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    return apply


def hide_border(share: float) -> Damage:
    def apply(x, rng):
        n = round(x.shape[0] * share)
        out = np.full_like(x, 128)
        out[n:-n, n:-n] = x[n:-n, n:-n]
        return out
    return apply


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


CONDITIONS: dict[str, Damage] = {
    "clean": lambda x, rng: x,
    **{f"jpeg_{q}": jpeg(q) for q in (90, 70, 50, 30)},
    "downscale_half": downscale(0.5),
    "downscale_quarter": downscale(0.25),
    "blur_sigma_1": lambda x, rng: cv2.GaussianBlur(x, (0, 0), 1.0),
    "blur_sigma_2": lambda x, rng: cv2.GaussianBlur(x, (0, 0), 2.0),
    "blur_sigma_3": lambda x, rng: cv2.GaussianBlur(x, (0, 0), 3.0),
    "noise_sigma_5": lambda x, rng: _clip(x + rng.normal(0, 5, x.shape)),
    "noise_sigma_15": lambda x, rng: _clip(x + rng.normal(0, 15, x.shape)),
    "darker_40pct": lambda x, rng: _clip(x * 0.6),
    "brighter_40pct": lambda x, rng: _clip(x * 1.4),
    # Not damage, but a check on what the model relies on
    "greyscale": lambda x, rng: cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB),
    "border_hidden_8pct": hide_border(0.08),
    "crop_85pct": crop(0.85),
    "crop_70pct": crop(0.70),
}


class DamagedLoader(CropLoader):
    damage: Damage

    def crop(self, epoch: int, index: int) -> np.ndarray:
        return np.ascontiguousarray(self.damage(self.dataset.crop(index), np.random.default_rng((7, index))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--name", help="report name; default is the architecture")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--resamples", type=int, default=300)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv2.setNumThreads(1)

    model, meta = load_model(args.checkpoint, device)
    dataset = ManifestDataset(args.manifest, "val", meta["preprocess"]["input_size"])
    results = {}
    for name, damage in CONDITIONS.items():
        loader = DamagedLoader(dataset, 64, 8)
        loader.damage = damage
        scores = p_fake_from_logits(predict_logits(model, dataset, device, loader=loader))
        results[name] = m = compute_metrics(dataset.targets(), scores, threshold=args.threshold, resamples=args.resamples)
        print(f"{name:18s} TPR {m['recall']:.4f}  FPR {m['false_positive_rate']:.4f}  "
              f"balanced {m['balanced_accuracy']:.4f}  AUC {m['auc']:.5f}", flush=True)
    write_report(ROOT / "reports" / (args.name or meta["architecture"]) / f"stress_{dataset.dataset_id}.json", {
        "model": meta["architecture"], "dataset": dataset.dataset_id, "split": "val",
        "checkpoint_sha256": file_sha256(args.checkpoint), "manifest_sha256": file_sha256(args.manifest),
        "git": git_state(ROOT), "conditions": results,
    })


if __name__ == "__main__":
    main()
