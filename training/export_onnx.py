#!/usr/bin/env python3
"""Export EfficientNet-B0 for the browser and choose the smallest version that is accurate enough.

    python training/export_onnx.py --checkpoint checkpoints/efficientnet_b0/best.pth --manifest data/manifests/gan140k.csv

Outputs of the graph, for input shaped (N, 3, 224, 224) from the shared preprocessing:
    logits     (N, 2)     real, fake
    cam        (N, 7, 7)  how much each region pushes the score towards fake. Its mean plus the
                          bias difference is exactly logits[fake] - logits[real]
    embedding  (N, 1280)  features before the last layer

The choice between fp32, fp16 and int8 is made on VALIDATION images, never on the test set.
Writes models/onnx/<model>-<version>.onnx and reports/<model>/onnx.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.checkpoint import file_sha256, load_model
from deepfake_recognition.data.manifest import CropLoader, ManifestDataset
from deepfake_recognition.evaluation import compute_metrics, git_state, write_report
from deepfake_recognition.labels import FAKE, REAL, p_fake_from_logits
from deepfake_recognition.preprocess import to_input_batch

FINDER = "blaze_face_short_range.onnx"
MAX_DROP = 0.005  # balanced accuracy


class ExportModel(nn.Module):
    """The classifier with its heatmap computed in the graph, so no gradients are needed."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        features = self.model.forward_features(x)
        embedding = features.mean(dim=(2, 3))
        logits = self.model.classifier(embedding)
        weights = self.model.classifier.weight[FAKE] - self.model.classifier.weight[REAL]
        cam = (features * weights[None, :, None, None]).sum(dim=1)
        return logits, cam, embedding


def export_fp32(model: nn.Module, path: Path, size: int) -> None:
    import onnx

    path.parent.mkdir(parents=True, exist_ok=True)
    names = ["logits", "cam", "embedding"]
    torch.onnx.export(
        ExportModel(model).eval(), (torch.zeros(1, 3, size, size),), str(path), input_names=["input"], output_names=names,
        dynamic_axes={n: {0: "batch"} for n in ("input", *names)}, opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(path))


def session(path: Path, threads: int = 6):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def make_fp16(source: Path, target: Path) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    # Inputs and outputs stay float32, so callers do not need to care
    onnx.save(convert_float_to_float16(onnx.load(str(source)), keep_io_types=True), str(target))


def make_int8(source: Path, target: Path, calibration: list[np.ndarray]) -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter(calibration)

        def get_next(self):
            batch = next(self.batches, None)
            return None if batch is None else {"input": batch}

    prepared = target.with_suffix(".prepared.onnx")
    quant_pre_process(str(source), str(prepared))
    quantize_static(str(prepared), str(target), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    prepared.unlink()


def pick(dataset: ManifestDataset, count: int, seed: int) -> list[int]:
    """The same number of real and fake images."""
    rng, targets = np.random.default_rng(seed), dataset.targets()
    return sorted(int(i) for t in (REAL, FAKE) for i in rng.choice(np.flatnonzero(targets == t), count // 2, replace=False))


def ship(source: Path, version: dict, checkpoint: Path, name: str, size: int) -> None:
    """Copy the file into the site, with the temperature and thresholds of this exact checkpoint."""
    sha256 = file_sha256(checkpoint)
    settings = {}
    for file in ("temperature", "thresholds"):
        settings[file] = json.loads((checkpoint.parent / f"{file}.json").read_text(encoding="utf-8"))
        if settings[file]["checkpoint_sha256"] != sha256:
            sys.exit(f"{file}.json belongs to another checkpoint. Run training/calibrate.py first.")
    folder = ROOT / "site" / "public" / "models"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{name}-{version['sha256'][:8]}.onnx"
    for old in folder.glob(f"{name}-*.onnx"):
        old.unlink()
    shutil.copyfile(source, target)
    finder = folder / FINDER
    (folder / "manifest.json").write_text(json.dumps({
        "name": name, "file": target.name, "bytes": version["bytes"], "sha256": version["sha256"], "input_size": size,
        "checkpoint_sha256": sha256, "temperature": settings["temperature"]["temperature"],
        "thresholds": {k: settings["thresholds"][k] for k in ("real_below", "fake_above")},
        "finder": {"file": finder.name, "bytes": finder.stat().st_size, "sha256": file_sha256(finder)},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"shipped {target.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=int, default=4000, help="validation images to compare the versions on")
    parser.add_argument("--ship", action="store_true", help="put the chosen version into the website")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "onnx")
    args = parser.parse_args()

    model, meta = load_model(args.checkpoint, "cpu")
    name, size = meta["architecture"], meta["preprocess"]["input_size"]
    if name != "efficientnet_b0":
        sys.exit("only EfficientNet-B0 has the single linear layer that the heatmap needs")
    paths = {v: args.out / f"{name}-{v}.onnx" for v in ("fp32", "fp16", "int8")}
    export_fp32(model, paths["fp32"], size)
    make_fp16(paths["fp32"], paths["fp16"])
    train = ManifestDataset(args.manifest, "train", size)
    make_int8(paths["fp32"], paths["int8"], [
        to_input_batch(crops, size).numpy() for crops, _ in CropLoader(train, 16).batches(pick(train, 320, 1))])

    validation = ManifestDataset(args.manifest, "val", size)
    chosen = pick(validation, args.images, 0)
    labels = validation.targets()[chosen]
    logits: dict[str, list[np.ndarray]] = {v: [] for v in ("pytorch", *paths)}
    sessions = {v: session(p) for v, p in paths.items()}
    with torch.no_grad():
        for crops, _ in CropLoader(validation, 32).batches(chosen):
            x = to_input_batch(crops, size)
            logits["pytorch"].append(model(x).numpy())
            for version, s in sessions.items():
                logits[version].append(s.run(["logits"], {"input": x.numpy()})[0])
    scores = {v: p_fake_from_logits(np.concatenate(parts)) for v, parts in logits.items()}
    base = compute_metrics(labels, scores["pytorch"], resamples=0)["balanced_accuracy"]
    versions = {}
    for version, path in paths.items():
        m, difference = compute_metrics(labels, scores[version], resamples=0), np.abs(scores[version] - scores["pytorch"])
        versions[version] = {
            "bytes": path.stat().st_size, "sha256": file_sha256(path),
            "balanced_accuracy": m["balanced_accuracy"], "auc": m["auc"],
            "balanced_accuracy_drop": round(base - m["balanced_accuracy"], 6),
            "p_fake_difference_mean": round(float(difference.mean()), 6), "p_fake_difference_max": round(float(difference.max()), 6),
        }
        print(version, versions[version], flush=True)
    good = [v for v in versions if versions[v]["balanced_accuracy_drop"] <= MAX_DROP]
    shipped = min(good, key=lambda v: versions[v]["bytes"])
    print("shipped:", shipped)
    write_report(ROOT / "reports" / name / "onnx.json", {
        "model": name, "checkpoint_sha256": file_sha256(args.checkpoint), "git": git_state(ROOT),
        "compared_on": {"dataset": validation.dataset_id, "split": "val", "images": len(chosen)},
        "pytorch_balanced_accuracy": base, "allowed_drop": MAX_DROP, "versions": versions, "shipped": shipped,
    })
    if args.ship:
        ship(paths[shipped], versions[shipped], args.checkpoint, name, size)


if __name__ == "__main__":
    main()
