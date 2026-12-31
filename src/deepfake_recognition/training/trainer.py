"""The training loop.

Three rules make a resumed run identical to one that was never stopped:
  - which images an epoch uses, and how each is augmented, depends only on (seed, epoch, image);
  - the learning rate is a function of the step number, so there is no scheduler to restore;
  - everything else that changes is written to last.pth after every epoch.

The best epoch is chosen on validation AUC of the averaged (EMA) weights, per video
when the dataset has videos. The test split is never read here.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from deepfake_recognition.checkpoint import file_sha256, save_checkpoint
from deepfake_recognition.data.augment import merged
from deepfake_recognition.data.manifest import CropLoader, ManifestDataset
from deepfake_recognition.evaluation import compute_metrics, video_scores
from deepfake_recognition.labels import p_fake_from_logits
from deepfake_recognition.preprocess import to_input_batch
from deepfake_recognition.utils import model_factory

DEFAULTS: dict[str, Any] = {
    "epochs": 15,
    "samples_per_epoch": None,  # None: as many as the training split has
    "batch_size": 64,  # images per optimiser step
    "accumulate": 1,  # parts each batch is split into to save memory
    "lr_head": 1e-4,
    "lr_backbone": 5e-5,  # last backbone stage
    "lr_backbone_first": 2e-5,  # first backbone stage; the ones between are spaced evenly in log scale
    "weight_decay": 0.02,
    "warmup_epochs": 1.0,
    "label_smoothing": 0.05,
    "ema_decay": 0.999,
    "clip_norm": 1.0,
    "patience": 6,
    "seed": 0,
}
LOG_EVERY = 100


def draw_epoch(weights: np.ndarray, count: int, seed: int, epoch: int) -> list[int]:
    """The images of one epoch, balanced by class and by source inside each class."""
    generator = torch.Generator().manual_seed(seed * 100_003 + epoch)
    return torch.multinomial(torch.from_numpy(weights), count, replacement=True, generator=generator).tolist()


def _is_head(name: str) -> bool:
    return bool(re.match(r"(backbone\.)?(classifier|head|fc)\.", name))


def _stage(name: str) -> int | None:
    """Depth of a backbone parameter: 0 for the stem, n + 1 for blocks.n, None for what follows the blocks."""
    block = re.search(r"(?:^|\.)blocks\.(\d+)\.", name)
    if block:
        return int(block.group(1)) + 1
    if re.search(r"(?:^|\.)(conv_stem|bn1|patch_embed|cls_token|pos_embed|norm_pre)", name):
        return 0
    return None


def parameter_groups(model: nn.Module, settings: dict[str, Any]) -> list[dict[str, Any]]:
    """One learning rate per depth, and no weight decay on biases and normalisation layers."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    last = max((_stage(n) or 0 for n, _ in named), default=0) + 1
    low, high = math.log(settings["lr_backbone_first"]), math.log(settings["lr_backbone"])
    groups: dict[tuple[float, float], dict[str, Any]] = {}
    for name, parameter in named:
        if _is_head(name):
            lr = settings["lr_head"]
        else:
            stage = _stage(name)
            lr = math.exp(low + (high - low) * (last if stage is None else stage) / last)
        decay = 0.0 if parameter.ndim <= 1 or name.endswith(("cls_token", "pos_embed")) else settings["weight_decay"]
        group = groups.setdefault((lr, decay), {"params": [], "names": [], "lr": lr, "base_lr": lr, "weight_decay": decay})
        group["params"].append(parameter)
        group["names"].append(name)
    return list(groups.values())


def lr_factor(step: int, warmup: int, total: int, floor: float = 0.01) -> float:
    """Linear warm-up, then a cosine down to floor. step counts from 0."""
    if step < warmup:
        return (step + 1) / (warmup + 1)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, step: int, decay: float) -> None:
    """Move the averaged weights and buffers towards the model. Early on the average is short."""
    keep = min(decay, (1 + step) / (10 + step))
    pairs = list(zip(ema.state_dict().values(), model.state_dict().values()))
    floating = [(a, v) for a, v in pairs if a.dtype.is_floating_point]
    torch._foreach_lerp_([a for a, _ in floating], [v for _, v in floating], 1 - keep)
    for average, value in pairs:
        if not average.dtype.is_floating_point:
            average.copy_(value)


def gpu_temperature() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return float(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Trainer:
    """Trains one model. Everything it writes goes to run_dir: last.pth, best.pth, history.json."""

    def __init__(self, config: dict[str, Any], run_dir: Path, device: str | None = None, threads: int | None = None):
        unknown = set(config) - {"model", "data", "training", "augmentation"} or set(config["training"]) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        self.settings = {**DEFAULTS, **config["training"]}
        self.augmentation = merged(config.get("augmentation"))
        self.architecture = config["model"]["architecture"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.run_dir = Path(run_dir)
        self.manifest = Path(config["data"]["manifest"])
        # What must not change between stopping and resuming
        self.identity = {
            "architecture": self.architecture,
            "dropout": config["model"].get("dropout", 0.2),
            "training": self.settings,
            "augmentation": self.augmentation,
            "manifest_sha256": file_sha256(self.manifest),
        }

        import cv2
        cv2.setNumThreads(1)  # the loader already runs one batch per thread

        self.input_size = model_factory.IMAGE_SIZES[self.architecture]
        self.train = ManifestDataset(self.manifest, "train", self.input_size)
        self.validation = ManifestDataset(self.manifest, "val", self.input_size)
        s = self.settings
        self.images_per_epoch = s["samples_per_epoch"] or len(self.train)
        self.steps_per_epoch = self.images_per_epoch // s["batch_size"]
        if not self.steps_per_epoch:
            raise ValueError("an epoch has fewer images than one batch")
        threads = config["data"].get("threads", 8) if threads is None else threads
        self.train_loader = CropLoader(self.train, s["batch_size"], threads, True, self.augmentation, s["seed"])
        self.val_loader = CropLoader(self.validation, 128, threads)

        torch.manual_seed(s["seed"])
        model = model_factory.build_model(self.architecture, dropout=self.identity["dropout"], pretrained=True)
        self.layout = torch.contiguous_format if "vit" in self.architecture else torch.channels_last
        self.model = model.to(self.device, memory_format=self.layout)
        self.ema = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(parameter_groups(self.model, s))
        self.loss = nn.CrossEntropyLoss(label_smoothing=s["label_smoothing"])
        self.total_steps = s["epochs"] * self.steps_per_epoch
        self.warmup_steps = round(s["warmup_epochs"] * self.steps_per_epoch)
        self.accumulate = s["accumulate"]
        self.epoch = self.step = 0
        self.best = {"auc": -1.0, "epoch": 0}
        self.history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ state

    def save(self) -> None:
        state = {
            "identity": self.identity, "epoch": self.epoch, "step": self.step, "accumulate": self.accumulate,
            "best": self.best, "history": self.history,
            "model": self.model.state_dict(), "ema": self.ema.state_dict(), "optimizer": self.optimizer.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }
        partial = self.run_dir / "last.pth.partial"
        torch.save(state, partial)
        os.replace(partial, self.run_dir / "last.pth")
        (self.run_dir / "history.json").write_text(json.dumps(self.summary(), indent=2) + "\n", encoding="utf-8")

    def resume(self) -> None:
        state = torch.load(self.run_dir / "last.pth", map_location="cpu", weights_only=True)
        changed = [k for k, v in self.identity.items() if state["identity"].get(k) != v]
        if changed:
            raise ValueError(f"cannot resume: {', '.join(changed)} changed since this run started")
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        for key in ("epoch", "step", "accumulate", "best", "history"):
            setattr(self, key, state[key])

    def summary(self) -> dict[str, Any]:
        """The record of the run that gets published."""
        return {
            "dataset": self.manifest.stem, **self.identity,
            "parameters": model_factory.count_parameters(self.model),
            "device": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "steps_per_epoch": self.steps_per_epoch,
            "best": self.best,
            "training_minutes": round(sum(h["seconds"] for h in self.history) / 60, 1),
            "epochs": self.history,
        }

    # --------------------------------------------------------------- training

    def _autocast(self):
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda")

    def _prepare(self, crops: torch.Tensor) -> torch.Tensor:
        """Shared preprocessing, done on the training device."""
        if self.device.type == "cuda":
            crops = crops.pin_memory()
        images = to_input_batch(crops.to(self.device, non_blocking=True), self.input_size)
        return images.contiguous(memory_format=self.layout)

    def _backward(self, images: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((), device=self.device)
        for part, labels in zip(images.chunk(self.accumulate), targets.chunk(self.accumulate)):
            with self._autocast():
                loss = self.loss(self.model(part).float(), labels) * (len(part) / len(images))
            loss.backward()
            total += loss.detach()
        return total

    def train_step(self, images: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """One optimiser step. If memory runs out, repeat it in smaller parts and keep that setting."""
        for group in self.optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(self.step, self.warmup_steps, self.total_steps)
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            try:
                loss = self._backward(images, targets)
                break
            except torch.cuda.OutOfMemoryError:
                if self.accumulate * 2 > len(images):
                    raise
            # Outside the except block, so the failed attempt's tensors are already free
            torch.cuda.empty_cache()
            self.accumulate *= 2
            print(f"[train] out of memory: splitting each batch into {self.accumulate} parts", flush=True)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.settings["clip_norm"], error_if_nonfinite=True)
        self.optimizer.step()
        self.step += 1
        update_ema(self.ema, self.model, self.step, self.settings["ema_decay"])
        return loss

    def train_epoch(self) -> dict[str, Any]:
        self.model.train()
        epoch = self.epoch + 1
        drawn = draw_epoch(self.train.sample_weights(), self.images_per_epoch, self.settings["seed"], epoch)
        total, curve, temperatures = torch.zeros((), device=self.device), [], [gpu_temperature()]
        started = time.time()
        for n, (crops, targets) in enumerate(self.train_loader.batches(drawn, epoch), 1):
            total += self.train_step(self._prepare(crops), targets.to(self.device))
            if n % LOG_EVERY == 0 or n == self.steps_per_epoch:
                lr = max(g["lr"] for g in self.optimizer.param_groups)
                curve.append([self.step, lr])
                temperatures.append(gpu_temperature())
                print(f"[train] epoch {epoch} step {n}/{self.steps_per_epoch} loss {total.item() / n:.4f} "
                      f"lr {lr:.2e} {n * len(crops) / (time.time() - started):.0f} img/s "
                      f"{temperatures[-1]} C", flush=True)
        seconds = time.time() - started
        known = [t for t in temperatures if t is not None]
        return {
            "train_loss": total.item() / self.steps_per_epoch,
            "images_per_second": round(self.steps_per_epoch * self.settings["batch_size"] / seconds, 1),
            "max_temperature_c": max(known) if known else None,
            "lr_curve": curve,
        }

    @torch.no_grad()
    def validate(self) -> dict[str, Any]:
        logits = []
        for crops, _ in self.val_loader.batches(range(len(self.validation))):
            with self._autocast():
                logits.append(self.ema(self._prepare(crops)).float().cpu().numpy())
        labels, scores = self.validation.targets(), np.concatenate(logits)
        videos = np.array([r.video_id for r in self.validation.rows])
        if len(np.unique(videos)) < len(videos):
            labels, p_fake = video_scores(scores, labels, videos)
        else:
            p_fake = p_fake_from_logits(scores)
        metrics = compute_metrics(labels, p_fake, resamples=0)
        return {f"val_{k}": metrics[k] for k in ("auc", "balanced_accuracy", "accuracy", "recall", "calibration_error")}

    def fit(self, stop_after: int | None = None) -> None:
        """Train until the last epoch, early stopping, or stop_after epochs in total."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        epochs, patience = self.settings["epochs"], self.settings["patience"]
        done_before = self.epoch
        print(f"[train] {self.architecture} on {self.manifest.stem}: {self.images_per_epoch} images per epoch, "
              f"{len(self.validation)} for validation, {self.device}, from epoch {self.epoch + 1}", flush=True)
        while self.epoch < min(epochs, stop_after or epochs) and self.epoch - self.best["epoch"] < patience:
            started = time.time()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            record = {"epoch": self.epoch + 1, **self.train_epoch(), **self.validate()}
            self.epoch += 1
            record["accumulate"] = self.accumulate
            record["gpu_memory_gb"] = (round(torch.cuda.max_memory_allocated(self.device) / 1e9, 2)
                                       if self.device.type == "cuda" else None)
            record["seconds"] = round(time.time() - started, 1)
            self.history.append(record)
            better = record["val_auc"] > self.best["auc"]
            if better:
                self.best = {"auc": record["val_auc"], "epoch": self.epoch}
                save_checkpoint(self.run_dir / "best.pth", self.ema, self.architecture, epoch=self.epoch,
                                dataset=self.manifest.stem, validation={k: v for k, v in record.items() if k.startswith("val_")},
                                run=self.identity)
            self.save()
            print(f"[epoch {self.epoch}/{epochs}] loss {record['train_loss']:.4f} val AUC {record['val_auc']:.5f} "
                  f"balanced accuracy {record['val_balanced_accuracy']:.4f} {record['seconds']:.0f} s "
                  f"{record['gpu_memory_gb']} GB{'  best' if better else ''}", flush=True)
            # The first epoch of a process includes a minute or two of GPU warm-up, so skip it
            if self.epoch == done_before + 2:
                print(f"[estimate] about {record['seconds'] * (epochs - self.epoch) / 60:.0f} minutes left "
                      f"if all {epochs} epochs run", flush=True)
        print(f"[done] best validation AUC {self.best['auc']:.5f} at epoch {self.best['epoch']}", flush=True)
