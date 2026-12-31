#!/usr/bin/env python3
"""Fit the temperature and the real / inconclusive / fake thresholds, on VALIDATION images only.

    python training/calibrate.py --checkpoint checkpoints/efficientnet_b0/best.pth --manifest data/manifests/gan140k.csv

Half of validation fits the temperature. The other half sets the thresholds, on pictures that were
damaged the way online pictures are (JPEG, downscaling, blur, noise), because clean ones are too easy.

The thresholds are the two scores closest to 0.5 that make "likely fake" and "likely real" right at
least --precision of the time, with real and fake counted as equally common. If 95% is reached
without any inconclusive zone, the target is raised (99%, 99.5%, 99.9%) until there is one.

Writes temperature.json and thresholds.json next to the checkpoint, and
reports/<model>/calibration_<dataset>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from deepfake_recognition.checkpoint import file_sha256, load_model  # noqa: E402
from deepfake_recognition.data.manifest import ManifestDataset  # noqa: E402
from deepfake_recognition.evaluation import compute_metrics, git_state, write_report  # noqa: E402
from deepfake_recognition.labels import FAKE, REAL, p_fake_from_logits  # noqa: E402
from deepfake_recognition.utils.calibration import TemperatureScaler  # noqa: E402
from evaluate import predict_logits  # noqa: E402
from stress_test import CONDITIONS, DamagedLoader  # noqa: E402

DEFAULT_MANIFEST = "data/manifests/gan140k.csv"
ONLINE = ("clean", "jpeg_70", "jpeg_50", "jpeg_30", "downscale_half", "downscale_quarter", "blur_sigma_1", "noise_sigma_5")
TARGETS = (0.95, 0.99, 0.995, 0.999)


def first_half(video_id: str) -> bool:
    """A fixed split of validation that keeps all frames of a video together."""
    return hashlib.sha1(video_id.encode()).digest()[0] % 2 == 0


class OnlineLoader(DamagedLoader):
    """Every picture gets one kind of damage, always the same one."""

    def crop(self, epoch: int, index: int) -> np.ndarray:
        rng = np.random.default_rng((11, index))
        damage = CONDITIONS[ONLINE[rng.integers(len(ONLINE))]]
        return np.ascontiguousarray(damage(self.dataset.crop(index), rng))


def outcome_thresholds(labels: np.ndarray, scores: np.ndarray, target: float) -> tuple[float, float]:
    """(real_below, fake_above): the pair closest to 0.5 whose decided cases reach the target precision."""
    fakes, reals = np.sort(scores[labels == FAKE]), np.sort(scores[labels == REAL])

    def share_from(values, t):  # share of values >= t
        return 1 - np.searchsorted(values, t, side="left") / len(values)

    grid = np.linspace(0.5, 1.0, 5001)[:-1]
    tp, fp = share_from(fakes, grid), share_from(reals, grid)
    good = tp / np.maximum(tp + fp, 1e-12) >= target
    fake_above = float(grid[good][0]) if good.any() else 1.0
    grid = np.linspace(0.5, 0.0, 5001)[:-1]
    tn, fn = 1 - share_from(reals, grid), 1 - share_from(fakes, grid)
    good = tn / np.maximum(tn + fn, 1e-12) >= target
    real_below = float(grid[good][0]) if good.any() else 0.0
    return round(real_below, 4), round(fake_above, 4)


def outcomes(labels: np.ndarray, scores: np.ndarray, real_below: float, fake_above: float) -> dict:
    fake, real = scores >= fake_above, scores < real_below
    def share(mask): return round(float(mask.mean()), 6)
    precision = {}
    for name, called, truth in (("likely_fake", fake, FAKE), ("likely_real", real, REAL)):
        right, wrong = called[labels == truth].mean(), called[labels != truth].mean()
        precision[name] = round(float(right / (right + wrong)), 6) if right + wrong else None
    return {
        "precision": precision,
        "real_images": {"likely_real": share(real[labels == REAL]), "likely_fake": share(fake[labels == REAL]),
                        "inconclusive": share(~(fake | real)[labels == REAL])},
        "fake_images": {"likely_real": share(real[labels == FAKE]), "likely_fake": share(fake[labels == FAKE]),
                        "inconclusive": share(~(fake | real)[labels == FAKE])},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--precision", type=float, default=TARGETS[0])
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, meta = load_model(args.checkpoint, device)
    dataset = ManifestDataset(args.manifest, "val", meta["preprocess"]["input_size"])
    labels = dataset.targets()
    first = np.array([first_half(r.video_id) for r in dataset.rows])
    clean = predict_logits(model, dataset, device)
    online = predict_logits(model, dataset, device, loader=OnlineLoader(dataset, 64, 8))

    scaler = TemperatureScaler().fit(clean[first], labels[first], verbose=False)
    t = scaler.temperature
    before, after = (compute_metrics(labels[~first], p_fake_from_logits(clean[~first] / k), resamples=0) for k in (1.0, t))
    scores = p_fake_from_logits(online[~first] / t)
    for target in [args.precision, *(x for x in TARGETS if x > args.precision)]:
        real_below, fake_above = outcome_thresholds(labels[~first], scores, target)
        if real_below < 0.5 or fake_above > 0.5:
            break

    identity = {"checkpoint_sha256": file_sha256(args.checkpoint)}
    folder = args.checkpoint.parent
    (folder / "temperature.json").write_text(json.dumps({"temperature": t, "fit_meta": {
        k: v for k, v in scaler._fit_meta.items() if not k.endswith("bins") and k != "fit_time_ms"}, **identity}, indent=2) + "\n")
    thresholds = {"real_below": real_below, "fake_above": fake_above, "precision_target": target, **identity}
    (folder / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    report = {
        "model": meta["architecture"], "dataset": dataset.dataset_id, "split": "val", **identity, "git": git_state(ROOT),
        "temperature": {"value": round(t, 6), "fitted_on_images": int(first.sum()),
                        "calibration_error_before": before["calibration_error"], "calibration_error_after": after["calibration_error"],
                        "measured_on_images": int((~first).sum())},
        "thresholds": {**thresholds, "chosen_on": "the other half of validation, damaged like online pictures: " + ", ".join(ONLINE)},
        "outcomes_on_damaged_pictures": outcomes(labels[~first], scores, real_below, fake_above),
        "outcomes_on_clean_pictures": outcomes(labels[~first], p_fake_from_logits(clean[~first] / t), real_below, fake_above),
    }
    write_report(ROOT / "reports" / meta["architecture"] / f"calibration_{dataset.dataset_id}.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
