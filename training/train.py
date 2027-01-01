#!/usr/bin/env python3
"""Train one model on a manifest.

    python training/train.py --config training/configs/efficientnet_b0.yaml
    python training/train.py --config training/configs/efficientnet_b0.yaml --resume

Everything goes to runs/<model>-<dataset>/, which is not committed. When the run is finished,
--publish copies the best checkpoint to checkpoints/<model>/best.pth and the training record to
reports/<model>/training_<dataset>.json. Test results come from training/evaluate.py, never from here.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.checkpoint import read_checkpoint
from deepfake_recognition.training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="use another manifest than the config names")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--threads", type=int, help="data loading threads")
    parser.add_argument("--stop-after", type=int, metavar="EPOCH", help="stop early; the schedule does not change")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue from last.pth")
    mode.add_argument("--publish", action="store_true", help="publish a finished run instead of training")
    parser.add_argument("--half", action="store_true", help="with --publish: store 16-bit weights, for models too large for the repository")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.manifest:
        config["data"]["manifest"] = str(args.manifest)
    architecture, dataset = config["model"]["architecture"], Path(config["data"]["manifest"]).stem
    run_dir = args.run_dir or ROOT / "runs" / f"{architecture}-{dataset}"

    if args.publish:
        target = ROOT / "checkpoints" / architecture / "best.pth"
        record = ROOT / "reports" / architecture / f"training_{dataset}.json"
        for source, destination in ((run_dir / "best.pth", target), (run_dir / "history.json", record)):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            print(f"wrote {destination}")
        if args.half:
            # Calibrate and test the published file afterwards, not the original
            data = read_checkpoint(target)
            data["model_state_dict"] = {k: v.half() if v.is_floating_point() else v for k, v in data["model_state_dict"].items()}
            torch.save(data, target)
            print(f"stored as 16-bit: {target.stat().st_size / 1e6:.0f} MB")
        return

    if (run_dir / "last.pth").exists() and not args.resume:
        sys.exit(f"{run_dir} already holds a run. Add --resume to continue it, or choose another --run-dir.")
    torch.backends.cudnn.benchmark = True
    trainer = Trainer(config, run_dir, threads=args.threads)
    if args.resume:
        trainer.resume()
    trainer.fit(args.stop_after)


if __name__ == "__main__":
    main()
