"""
training/calibrate.py

Standalone calibration script for DeepTrace models.
Run after training — fits temperature T on the validation set.

Usage:
    # Calibrate all trained models
    python training/calibrate.py --all

    # Calibrate a specific architecture
    python training/calibrate.py --arch resnet18

    # Calibrate with a custom validation set
    python training/calibrate.py --arch vit_b16 --manifest data/manifests/celebdf.csv

Output per model:
    checkpoints/{arch}/temperature.json
    logs/{arch}/calibration_report.json
    logs/{arch}/reliability_diagram.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
# Make src importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from deepfake_recognition.checkpoint import load_model
from deepfake_recognition.data.manifest import ManifestDataset
from deepfake_recognition.utils.model_factory import SUPPORTED_ARCHITECTURES
from deepfake_recognition.utils.calibration import (
    TemperatureScaler,
)

from evaluate import predict_logits

DEFAULT_MANIFEST = "data/manifests/gan140k.csv"


# ---------------------------------------------------------------------------
# Logit extraction
# ---------------------------------------------------------------------------

def extract_logits(arch: str, manifest: str, ckpt: str, device: torch.device, split: str = "val"):
    """Raw logits (N, 2) and labels (N,) of one split, in manifest order."""
    model, meta = load_model(ckpt, device, architecture=arch)
    dataset = ManifestDataset(manifest, split, meta["preprocess"]["input_size"])
    print(f"[calibrate] {arch}: {len(dataset)} {split} samples")
    return predict_logits(model, dataset, str(device)), dataset.targets()


# ---------------------------------------------------------------------------
# Reliability diagram
# ---------------------------------------------------------------------------

def save_reliability_diagram(
    pre_bins:  list,
    post_bins: list,
    pre_ece:   float,
    post_ece:  float,
    arch:      str,
    path:      str,
) -> None:
    """
    Plot a reliability diagram showing calibration before and after.
    A perfectly calibrated model lies on the diagonal.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, bins, ece, label, color in [
        (axes[0], pre_bins,  pre_ece,  "Before (uncalibrated)", "#ff6b6b"),
        (axes[1], post_bins, post_ece, "After  (T-scaled)",     "#51cf66"),
    ]:
        if not bins:
            ax.text(0.5, 0.5, "No bin data", ha="center", va="center")
            continue

        midpoints  = [(b["bin_lo"] + b["bin_hi"]) / 2 for b in bins]
        accuracies = [b["mean_acc"]  for b in bins]
        confs      = [b["mean_conf"] for b in bins]
        widths     = [b["bin_hi"] - b["bin_lo"] for b in bins]

        # Confidence bars
        ax.bar(midpoints, accuracies, width=widths,
               alpha=0.7, color=color, label="Accuracy", align="center",
               edgecolor="white", linewidth=0.5)

        # Gap overlay (overconfidence = bar above diagonal)
        ax.bar(midpoints, confs, width=widths,
               alpha=0.2, color="grey", label="Confidence", align="center")

        # Perfect calibration diagonal
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{arch} — {label}\nECE = {ece:.4f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[calibrate] reliability diagram -> {path}")


# ---------------------------------------------------------------------------
# Single-arch calibration
# ---------------------------------------------------------------------------

def calibrate_arch(
    arch:    str,
    manifest: str,
    ckpt:    str,
    device:  torch.device,
) -> None:
    print(f"\n{'-'*60}")
    print(f"[calibrate] architecture: {arch}")
    print(f"[calibrate] checkpoint:   {ckpt}")
    print(f"[calibrate] manifest:     {manifest}")

    if not Path(ckpt).exists():
        print(f"[calibrate] SKIP — checkpoint not found: {ckpt}")
        return
    if not Path(manifest).exists():
        print(f"[calibrate] SKIP — manifest not found: {manifest}")
        return

    # Extract raw logits from validation set
    logits, labels = extract_logits(arch, manifest, ckpt, device)

    # Fit temperature
    scaler = TemperatureScaler()
    scaler.fit(logits, labels, verbose=True)

    # Save temperature file
    temp_path = Path(ckpt).parent / "temperature.json"
    scaler.save(str(temp_path))

    # Save calibration report
    log_dir   = Path("logs") / arch
    log_dir.mkdir(parents=True, exist_ok=True)

    report_path = log_dir / "calibration_report.json"
    report      = {
        "architecture": arch,
        "checkpoint":   ckpt,
        "temperature":  scaler.temperature,
        **scaler._fit_meta,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[calibrate] report -> {report_path}")

    # Save reliability diagram
    diagram_path = log_dir / "reliability_diagram.png"
    save_reliability_diagram(
        pre_bins  = scaler._fit_meta.get("pre_bins",  []),
        post_bins = scaler._fit_meta.get("post_bins", []),
        pre_ece   = scaler._fit_meta.get("pre_ece",   0.0),
        post_ece  = scaler._fit_meta.get("post_ece",  0.0),
        arch      = arch,
        path      = str(diagram_path),
    )

    print(f"\n[calibrate] [OK] {arch}")
    print(f"            T              = {scaler.temperature:.4f}")
    print(f"            ECE before     = {scaler._fit_meta.get('pre_ece',  0):.5f}")
    print(f"            ECE after      = {scaler._fit_meta.get('post_ece', 0):.5f}")
    print(f"            ECE reduction  = {scaler._fit_meta.get('ece_improvement', 0):+.5f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="DeepTrace temperature calibration")
    p.add_argument("--arch",    default=None,
                   help="Single architecture to calibrate")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST,
                   help="Dataset manifest; the val split is used")
    p.add_argument("--all",     action="store_true",
                   help="Calibrate all architectures in SUPPORTED_ARCHITECTURES")
    p.add_argument("--device",  default="cuda",
                   help="cpu | cuda (default: cuda)")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device if torch.cuda.is_available()
                          and args.device == "cuda" else "cpu")
    print(f"[calibrate] device: {device}")

    if args.all:
        for arch, ckpt in SUPPORTED_ARCHITECTURES.items():
            calibrate_arch(arch, args.manifest, ckpt, device)
        return

    if not args.arch:
        print("[calibrate] ERROR: provide --arch or --all")
        sys.exit(1)

    ckpt = SUPPORTED_ARCHITECTURES.get(args.arch.lower())
    if not ckpt:
        print(f"[calibrate] ERROR: unknown architecture '{args.arch}'")
        sys.exit(1)

    calibrate_arch(args.arch.lower(), args.manifest, ckpt, device)


if __name__ == "__main__":
    main()
