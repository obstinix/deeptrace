"""
training/train.py
Train one model on a manifest. Test results come from training/evaluate.py, never from here.
"""
import argparse
import json
import time
import sys
from pathlib import Path

# Add src to path to resolve local modules
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from deepfake_recognition.checkpoint import save_checkpoint
from deepfake_recognition.data import ManifestDataset, get_train_transforms
from deepfake_recognition.utils.model_factory import (
    IMAGE_SIZES,
    build_model as factory_build,
    count_parameters,
)


# ──────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="DeepTrace ResNet-18 training")
    p.add_argument("--config", default="training/configs/resnet18.yaml")
    p.add_argument("--manifest", default=None, help="Override the dataset manifest")
    p.add_argument(
        "--arch",
        default=None,
        help="Override architecture (resnet18 | efficientnet_b0). Default: read from config.",
    )
    p.add_argument("--resume", action="store_true", help="Resume training from last.pth")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────
# Config loader
# ──────────────────────────────────────────────────────────────
def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


# ──────────────────────────────────────────────────────────────
# Data: the split and the labels come from the manifest
# ──────────────────────────────────────────────────────────────
def build_loaders(cfg, arch):
    manifest = cfg["data"]["manifest"]
    train_ds = ManifestDataset(manifest, "train", IMAGE_SIZES[arch], augment=get_train_transforms())
    val_ds   = ManifestDataset(manifest, "val", IMAGE_SIZES[arch])
    sampler  = WeightedRandomSampler(torch.from_numpy(train_ds.sample_weights()), len(train_ds), replacement=True)

    nw = cfg["data"]["num_workers"]
    kwargs = {"persistent_workers": True, "prefetch_factor": 4} if nw > 0 else {}
    kwargs.update(batch_size=cfg["training"]["batch_size"], num_workers=nw, pin_memory=True)
    print(f"[data] {manifest}: train={len(train_ds)} | val={len(val_ds)}")
    return DataLoader(train_ds, sampler=sampler, **kwargs), DataLoader(val_ds, shuffle=False, **kwargs)


# ──────────────────────────────────────────────────────────────
# Scheduler: linear warmup -> cosine decay
# ──────────────────────────────────────────────────────────────
def build_scheduler(optimizer, cfg):
    warmup = cfg["training"].get("warmup_epochs", 3)
    total  = cfg["training"]["epochs"]
    warmup_sched = LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=total - warmup, eta_min=1e-6)
    return SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                        milestones=[warmup])


# ──────────────────────────────────────────────────────────────
# One epoch
# ──────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, scaler, device,
              train=True, grad_accum_steps=1, grad_clip=None):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad if train else torch.no_grad
    use_autocast = (device.type == "cuda" and scaler is not None)

    if train and optimizer:
        optimizer.zero_grad()

    with ctx():
        for step, (imgs, labels, _) in enumerate(loader):
            imgs, labels = imgs.to(device), labels.to(device)
            with autocast(enabled=use_autocast):
                logits = model(imgs)
                loss   = criterion(logits, labels)
                if train:
                    loss = loss / grad_accum_steps
            if train:
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                # Step only every N batches, or at the end of the epoch
                if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                    if grad_clip and scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), grad_clip
                        )
                    if scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        if grad_clip:
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), grad_clip
                            )
                        optimizer.step()
                    optimizer.zero_grad()

            loss_item = loss.item()
            if train:
                loss_item = loss_item * grad_accum_steps
            total_loss += loss_item * imgs.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += imgs.size(0)

    return total_loss / total, correct / total


# ──────────────────────────────────────────────────────────────
# Plot helpers
# ──────────────────────────────────────────────────────────────
def save_loss_curves(history, arch):
    out_dir = Path("training/logs") / arch
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "loss_curves.png"
    
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    vl_loss = [h["val_loss"] for h in history]
    tr_acc = [h["train_acc"] for h in history]
    vl_acc = [h["val_acc"] for h in history]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    ax1.plot(epochs, tr_loss, label="Train Loss", marker='o')
    ax1.plot(epochs, vl_loss, label="Val Loss", marker='o')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves")
    ax1.legend()
    
    ax2.plot(epochs, tr_acc, label="Train Acc", marker='o')
    ax2.plot(epochs, vl_acc, label="Val Acc", marker='o')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curves")
    ax2.legend()
    
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[eval] loss curves -> {path}")


def check_overfitting_warning(history):
    if len(history) < 5:
        return
    last_5 = history[-5:]
    val_losses = [h["val_loss"] for h in last_5]
    train_losses = [h["train_loss"] for h in last_5]
    
    val_loss_increased = val_losses[-1] > val_losses[0]
    train_loss_decreased = (train_losses[0] - train_losses[-1]) > 0.01
    
    if val_loss_increased and train_loss_decreased:
        print("\n" + "!" * 60)
        print("WARNING: OVERFITTING DETECTED!")
        print(f"Over the last 5 epochs, validation loss increased from {val_losses[0]:.4f} to {val_losses[-1]:.4f}")
        print(f"while training loss decreased from {train_losses[0]:.4f} to {train_losses[-1]:.4f}.")
        print("Consider stopping training or applying stronger regularization.")
        print("!" * 60 + "\n")


# ──────────────────────────────────────────────────────────────
# Config normalization and progressive unfreezing helpers
# ──────────────────────────────────────────────────────────────
def scale_scheduler_lr(scheduler, factor):
    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [lr * factor for lr in scheduler.base_lrs]
    
    # Handle composite/wrapped schedulers like SequentialLR
    if hasattr(scheduler, "_schedulers"):
        for sub_sched in scheduler._schedulers:
            scale_scheduler_lr(sub_sched, factor)


def normalize_config(cfg, arch):
    # Model architecture
    if "model" in cfg:
        if "architecture" not in cfg["model"] and "name" in cfg["model"]:
            cfg["model"]["architecture"] = cfg["model"]["name"]
    
    if "data" in cfg:
        # num_workers
        if "num_workers" not in cfg["data"]:
            cfg["data"]["num_workers"] = 0
            
    # Training parameters
    if "training" in cfg:
        # Batch size
        if "batch_size" not in cfg["training"] and "batch_size" in cfg["data"]:
            cfg["training"]["batch_size"] = cfg["data"]["batch_size"]
            
        # Learning rate
        if "learning_rate" not in cfg["training"] and "lr" in cfg["training"]:
            cfg["training"]["learning_rate"] = cfg["training"]["lr"]

    # Logging parameters
    if "logging" not in cfg:
        cfg["logging"] = {}
    if "log_dir" not in cfg["logging"]:
        cfg["logging"]["log_dir"] = f"logs/{arch}"


def set_backbone_frozen(model, arch, freeze=True):
    if not freeze:
        if hasattr(model, "unfreeze"):
            model.unfreeze()
            print("[train] Backbone unfreezing successful (using model.unfreeze())")
            return
    else:
        if hasattr(model, "_freeze"):
            model._freeze()
            print("[train] Backbone freezing successful (using model._freeze())")
            return
            
    # Fallback/General method:
    arch = arch.lower()
    head_names = []
    if "resnet" in arch:
        head_names = ["head", "fc"]
    elif "efficientnet" in arch:
        head_names = ["head", "classifier"]
    elif "vit" in arch:
        head_names = ["head"]
        
    for name, param in model.named_parameters():
        is_head = any(hn in name for hn in head_names)
        if not is_head:
            param.requires_grad = not freeze
    print(f"[train] Backbone {'frozen' if freeze else 'unfrozen'} via parameter names search.")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    cfg    = load_config(args.config)
    
    # Determine architecture — CLI flag overrides config
    arch = args.arch
    if not arch and "model" in cfg:
        arch = cfg["model"].get("architecture") or cfg["model"].get("name")
    if not arch:
        arch = "resnet18"  # fallback default
    
    # Normalise config key structure
    normalize_config(cfg, arch)
    
    cfg["model"]["architecture"] = arch   # normalise for logging
    if args.manifest:
        cfg["data"]["manifest"] = args.manifest

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[init] device={device}")

    Path(cfg["logging"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["logging"]["log_dir"]).mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(cfg, arch)

    model = factory_build(
        arch, dropout=cfg["model"].get("dropout", 0.5), pretrained=cfg["model"].get("pretrained", True),
    )
    model = model.to(device)

    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(enable=True)

    print(f"[model] {arch} | params: {count_parameters(model):,}")
    label_smoothing = cfg["training"].get("label_smoothing", 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = AdamW(model.parameters(),
                      lr=cfg["training"]["learning_rate"],
                      weight_decay=cfg["training"]["weight_decay"])
    scheduler = build_scheduler(optimizer, cfg)
    
    # GradScaler is only supported/needed for CUDA
    use_amp = cfg["training"].get("mixed_precision") and device.type == "cuda"
    scaler    = GradScaler() if use_amp else None

    accum = cfg["training"].get("gradient_accumulation_steps", 1)
    clip  = cfg["training"].get("gradient_clip", None)

    best_val_acc   = 0.0
    patience_left  = cfg["training"].get("early_stopping_patience", 8)
    history        = []
    ckpt_path      = Path(cfg["logging"]["checkpoint_dir"]) / "best.pth"
    last_path      = Path(cfg["logging"]["checkpoint_dir"]) / "last.pth"
    start_epoch    = 1

    freeze_epochs = cfg["model"].get("freeze_backbone_epochs", 0)
    backbone_unfrozen_done = False

    if freeze_epochs > 0:
        print(f"[init] Configuring progressive unfreezing: backbone frozen for first {freeze_epochs} epochs")
        set_backbone_frozen(model, arch, freeze=True)

    if args.resume and last_path.exists():
        print(f"[resume] Loading checkpoint state from {last_path}...")
        checkpoint = torch.load(last_path, map_location=device)
        start_epoch = checkpoint["epoch"] + 1
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        best_val_acc = checkpoint["best_val_acc"]
        patience_left = checkpoint["patience_left"]
        history = checkpoint.get("history", [])
        
        # Resume progressive unfreezing state
        if start_epoch > freeze_epochs > 0:
            print("[resume] Resumed epoch is after freeze window. Unfreezing backbone and lowering base LRs.")
            set_backbone_frozen(model, arch, freeze=False)
            backbone_unfrozen_done = True
            scale_scheduler_lr(scheduler, 0.1)
            
        print(f"[resume] Resuming from epoch {start_epoch} | best_val_acc: {best_val_acc:.4f} | patience_left: {patience_left}")

    print(f"\n{'Epoch':>5} {'TrainLoss':>10} {'TrainAcc':>9} "
          f"{'ValLoss':>8} {'ValAcc':>7} {'LR':>10}")
    print("-" * 58)

    for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
        if freeze_epochs > 0:
            if epoch <= freeze_epochs:
                print(f"[train] Epoch {epoch}: Backbone is FROZEN (training head only)")
                set_backbone_frozen(model, arch, freeze=True)
            elif not backbone_unfrozen_done:
                print(f"[train] Epoch {epoch}: Unfreezing backbone and lowering learning rate by 10x")
                set_backbone_frozen(model, arch, freeze=False)
                backbone_unfrozen_done = True
                for param_group in optimizer.param_groups:
                    param_group['lr'] = param_group['lr'] * 0.1
                scale_scheduler_lr(scheduler, 0.1)

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer,
                                    scaler, device, train=True, grad_accum_steps=accum, grad_clip=clip)
        vl_loss, vl_acc = run_epoch(model, val_loader, criterion, None,
                                    None, device, train=False, grad_accum_steps=1, grad_clip=None)
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        print(f"{epoch:>5}  {tr_loss:>9.4f}  {tr_acc:>8.4f}  "
              f"{vl_loss:>7.4f}  {vl_acc:>6.4f}  {lr:>10.2e}  "
              f"({elapsed:.0f}s)")

        history.append({
            "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": vl_loss, "val_acc": vl_acc, "lr": lr,
        })

        if vl_acc > best_val_acc:
            best_val_acc  = vl_acc
            patience_left = cfg["training"]["early_stopping_patience"]
            save_checkpoint(ckpt_path, model, arch, epoch=epoch, val_accuracy=vl_acc,
                            manifest=Path(cfg["data"]["manifest"]).stem)
            print(f"           * new best ({best_val_acc:.4f}) -> saved to {ckpt_path}")
        else:
            patience_left -= 1

        # Save last checkpoint for resume
        scaler_state = scaler.state_dict() if scaler is not None else None
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler_state,
            "best_val_acc": best_val_acc,
            "patience_left": patience_left,
            "history": history,
        }, last_path)

        if patience_left <= 0:
            print(f"[train] early stopping at epoch {epoch}")
            break

    # Save training history
    hist_path = Path(cfg["logging"]["log_dir"]) / "training_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[train] history -> {hist_path}")

    save_loss_curves(history, arch)
    check_overfitting_warning(history)
    print(f"\n[train] done. best validation accuracy {best_val_acc:.4f}")
    print(f"[train] next: python training/evaluate.py --checkpoint {ckpt_path} "
          f"--manifest {cfg['data']['manifest']} --protocol standard")


if __name__ == "__main__":
    main()
