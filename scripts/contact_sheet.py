"""Random crops side by side, to spot bad crops or anything that gives a class away.

    python scripts/contact_sheet.py --manifest data/manifests/gan140k.csv

Writes one sheet per class to data/contact/, which is not committed. Also prints how well
simple image statistics tell the classes apart. An AUC near 0.5 gives nothing away.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepfake_recognition.data.manifest import read_manifest  # noqa: E402
from deepfake_recognition.labels import FAKE, LABEL_MAP  # noqa: E402


def statistics(path: Path) -> dict[str, float]:
    image = np.asarray(Image.open(path)).astype(np.float32)
    grey = image.mean(axis=2)
    edge = np.concatenate([grey[:4].ravel(), grey[-4:].ravel(), grey[:, :4].ravel(), grey[:, -4:].ravel()])
    inner = np.concatenate([grey[4:8].ravel(), grey[-8:-4].ravel(), grey[:, 4:8].ravel(), grey[:, -8:-4].ravel()])
    return {
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "colourfulness": float((image.max(axis=2) - image.min(axis=2)).mean()),
        "sharpness": float(cv2.Laplacian(grey, cv2.CV_32F).std()),
        "border_step": float(abs(edge.mean() - inner.mean())),
        "border_flatness": float(edge.std()),
        "file_bytes": float(path.stat().st_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_dir = args.manifest.resolve().parent.parent
    rows = read_manifest(args.manifest)
    rng = np.random.default_rng(args.seed)
    targets, stats = [], []
    for label in LABEL_MAP:
        chosen = [r for r in rows if r.label == label]
        chosen = [chosen[i] for i in rng.choice(len(chosen), 1500, replace=False)]
        sheet = Image.new("RGB", (10 * args.size, -(-args.count // 10) * args.size))
        for n, row in enumerate(chosen[: args.count]):
            crop = Image.open(data_dir / row.path).resize((args.size, args.size), Image.LANCZOS)
            sheet.paste(crop, (n % 10 * args.size, n // 10 * args.size))
        out = data_dir / "contact" / f"{args.manifest.stem}_{label}.jpg"
        out.parent.mkdir(exist_ok=True)
        sheet.save(out, quality=92)
        print(f"wrote {out}")
        stats += [statistics(data_dir / r.path) for r in chosen]
        targets += [r.target for r in chosen]
    for key in stats[0]:
        auc = roc_auc_score(np.array(targets) == FAKE, [s[key] for s in stats])
        print(f"{key:16s} AUC {auc:.3f}")


if __name__ == "__main__":
    main()
