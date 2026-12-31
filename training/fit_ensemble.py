"""
training/fit_ensemble.py

Fit the DeepTrace ensemble meta-classifier on the validation set.

For each trained model, extract its calibrated P(fake) on every image in
the validation split. Then fit a logistic regression that takes the three
per-model probabilities as input and predicts the ground truth label.

This learns per-architecture weights that are empirically optimal for
the specific models and training data, rather than hand-tuned defaults.

Usage:
    python training/fit_ensemble.py
    python training/fit_ensemble.py --strategy weighted_average
    python training/fit_ensemble.py --strategy learned --save

Output:
    checkpoints/ensemble/weights.json
    logs/ensemble/fit_report.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from deepfake_recognition.labels import p_fake_from_logits
from deepfake_recognition.utils.model_factory import SUPPORTED_ARCHITECTURES
from deepfake_recognition.utils.calibration import TemperatureScaler
from deepfake_recognition.utils.ensemble import EnsembleScorer

from calibrate import DEFAULT_MANIFEST, extract_logits


# ---------------------------------------------------------------------------
# Probability extraction
# ---------------------------------------------------------------------------

def extract_member_probs(
    arch: str, manifest: str, ckpt_path: str, temp_path: str, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated p_fake and labels of the validation split. Both shaped (N,)."""
    logits, labels = extract_logits(arch, manifest, ckpt_path, device)
    if Path(temp_path).exists():
        logits = logits / TemperatureScaler.load(temp_path).temperature
    return p_fake_from_logits(logits), labels


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def auc_roc(probs: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, probs))


def accuracy(probs: np.ndarray, labels: np.ndarray,
             threshold: float = 0.5) -> float:
    preds = (probs >= threshold).astype(int)
    return float((preds == labels).mean())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="DeepTrace ensemble")
    p.add_argument("--strategy", default="learned",
                   choices=["weighted_average", "learned"],
                   help="Ensemble strategy to fit (default: learned)")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST,
                   help="Dataset manifest; the val split is used")
    p.add_argument("--device",   default="cuda")
    p.add_argument("--save",     action="store_true", default=True)
    return p.parse_args()


def main():
    args    = parse_args()
    device  = torch.device(
        "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    )
    print(f"[ensemble] device: {device}")
    print(f"[ensemble] strategy: {args.strategy}")

    if not Path(args.manifest).exists():
        sys.exit(f"[ensemble] ERROR: manifest not found: {args.manifest}")
    print(f"[ensemble] manifest: {args.manifest}")

    # Extract per-model calibrated probabilities
    member_cols   = []   # each element: (N,) float array of P(fake)
    feature_order = []
    labels_ref    = None

    for arch, ckpt in SUPPORTED_ARCHITECTURES.items():
        temp_path = str(Path(ckpt).parent / "temperature.json")
        if not Path(ckpt).exists():
            print(f"[ensemble] SKIP {arch} — checkpoint not found: {ckpt}")
            continue

        print(f"\n[ensemble] extracting probs: {arch} ...")
        probs, labels = extract_member_probs(
            arch, args.manifest, ckpt, temp_path, device
        )

        if labels_ref is None:
            labels_ref = labels
        else:
            assert np.array_equal(labels_ref, labels), \
                f"Label mismatch between {feature_order[0]} and {arch}"

        member_cols.append(probs)
        feature_order.append(arch)

        ind_auc = auc_roc(probs, labels)
        ind_acc = accuracy(probs, labels)
        print(f"  {arch}: AUC={ind_auc:.4f}  Acc={ind_acc:.4f}")

    if len(member_cols) < 2:
        print("[ensemble] ERROR: need at least 2 loaded models to fit ensemble")
        sys.exit(1)

    # Stack into matrix: (N, n_models)
    X      = np.stack(member_cols, axis=1)   # (N, n_models)
    labels = labels_ref

    print(f"\n[ensemble] matrix shape: {X.shape}  |  "
          f"fake fraction: {labels.mean():.3f}")

    scorer = EnsembleScorer(
        strategy="weighted_average",   # init with defaults; fit() overrides
        weights_path="checkpoints/ensemble/weights.json",
    )

    if args.strategy == "weighted_average":
        # Derive weights from individual AUC scores
        aucs    = [auc_roc(X[:, i], labels) for i in range(X.shape[1])]
        raw_w   = {arch: max(0.0, auc - 0.5) for arch, auc in zip(feature_order, aucs)}
        scorer.fit_weighted(raw_w, save=args.save)
        print(f"\n[ensemble] derived weights: {scorer.active_weights}")

    elif args.strategy == "learned":
        scorer.fit_learned(X, labels, feature_order, save=args.save)

    # Evaluate ensemble on the same val set
    ens_probs = np.array([
        scorer.score({arch: float(X[i, j])
                      for j, arch in enumerate(feature_order)})["ensemble_fake_prob"]
        for i in range(len(labels))
    ])

    ens_auc    = auc_roc(ens_probs, labels)
    ens_acc    = accuracy(ens_probs, labels)

    print(f"\n[ensemble] ensemble AUC: {ens_auc:.4f}")
    print(f"[ensemble] ensemble Acc: {ens_acc:.4f}")

    # Improvement over best individual model
    best_ind_auc = max(auc_roc(X[:, i], labels) for i in range(X.shape[1]))
    print(f"[ensemble] best individual AUC: {best_ind_auc:.4f}")
    print(f"[ensemble] improvement: {ens_auc - best_ind_auc:+.4f}")

    # Save fit report
    log_dir = Path("logs/ensemble")
    log_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "strategy":          args.strategy,
        "feature_order":     feature_order,
        "n_val_samples":     int(len(labels)),
        "ensemble_auc":      round(ens_auc, 6),
        "ensemble_acc":      round(ens_acc, 6),
        "best_individual_auc": round(best_ind_auc, 6),
        "auc_improvement":   round(ens_auc - best_ind_auc, 6),
        "individual_metrics": {
            arch: {
                "auc": round(auc_roc(X[:, i], labels), 6),
                "acc": round(accuracy(X[:, i], labels), 6),
            }
            for i, arch in enumerate(feature_order)
        },
    }
    if args.strategy == "weighted_average":
        report["weights"] = scorer.active_weights

    report_path = log_dir / "fit_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[ensemble] fit report -> {report_path}")
    print(f"\n[ensemble] Ensemble fitted ({args.strategy}) - "
          f"AUC {ens_auc:.4f}  Acc {ens_acc:.4f}")


if __name__ == "__main__":
    main()
