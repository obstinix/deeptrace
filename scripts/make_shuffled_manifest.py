from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.data.manifest import read_manifest, write_manifest

DESCRIPTION = """A copy of a manifest whose TRAINING labels are shuffled. Validation keeps the true labels.

    python scripts/make_shuffled_manifest.py --manifest data/manifests/gan140k.csv

A model trained on it has nothing true to learn, so its validation AUC must stay near 0.5. Anything
higher would mean that information about validation reaches training by some other way.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for r in read_manifest(args.manifest) if r.split != "test"]
    train = [i for i, r in enumerate(rows) if r.split == "train"]
    labels = np.random.default_rng(0).permutation([rows[i].label for i in train])
    for i, label in zip(train, labels):
        rows[i] = replace(rows[i], label=str(label), source="shuffled")
    out = args.manifest.parent.parent / "smoke" / f"{args.manifest.stem}_shuffled.csv"
    write_manifest(out, rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
