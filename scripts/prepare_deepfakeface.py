"""Prepare DeepFakeFace as an UNSEEN test set. Never train on it, and never choose settings with it.

    python scripts/prepare_deepfakeface.py --zip-dir <folder with dff-wiki.zip, dff-insight.zip, ...>

Real photos are from IMDB-WIKI. Fakes were made from them in three ways: face swap (InsightFace),
inpainting and text to image (both Stable Diffusion).

As published, every fake is 512 x 512 at one JPEG setting and hardly any real photo is. So that a
score cannot come from that, small faces are left out in both classes and every crop goes through
the same JPEG step (quality 75) before it is stored.

Writes data/deepfakeface/, data/manifests/deepfakeface.csv and reports/data/deepfakeface.json.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.checkpoint import file_sha256  # noqa: E402
from deepfake_recognition.data.manifest import Row, write_manifest  # noqa: E402
from deepfake_recognition.preprocess import load_image, save_crop  # noqa: E402
from deepfake_recognition.utils.face_pipeline import FacePipeline  # noqa: E402

DATASET = "deepfakeface"
KINDS = {"wiki": "real", "insight": "fake", "inpainting": "fake", "text2img": "fake"}
MIN_FACE_PX = 100
_thread = local()


def process(task: tuple[str, bytes, str, Path]) -> str:
    name, data, kind, data_dir = task
    if not hasattr(_thread, "faces"):
        _thread.faces = FacePipeline(min_face_pixels=MIN_FACE_PX)
    try:
        image = load_image(data)
    except OSError:
        return "unreadable"
    found = _thread.faces.detect(image)
    if not found:
        return "no face of at least 100 px"
    face = max(found, key=lambda f: f.area)
    if _thread.faces.outside_fraction(image, face) > 0.02:
        return "face too close to the edge"
    buffer = io.BytesIO()
    _thread.faces.crop(image, face).save(buffer, "JPEG", quality=75)
    save_crop(Image.open(buffer).convert("RGB"), data_dir / DATASET / kind / f"{Path(name).stem}.jpg")
    return "kept"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip-dir", type=Path, required=True)
    parser.add_argument("--real", type=int, default=6000, help="crops to keep; each kind of fake gets a third")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    data_dir = ROOT / "data"
    rng = np.random.default_rng(0)
    rows, outcome = [], {}
    for kind, label in KINDS.items():
        wanted = args.real if label == "real" else args.real // 3
        counts: Counter = Counter()
        with zipfile.ZipFile(args.zip_dir / f"dff-{kind}.zip") as archive, ThreadPoolExecutor(args.threads) as pool:
            names = [i.filename for i in archive.infolist() if not i.is_dir()]
            order = [names[i] for i in rng.permutation(len(names))]
            for start in range(0, len(order), 200):
                batch = order[start:start + 200]
                results = pool.map(process, [(n, archive.read(n), kind, data_dir) for n in batch])
                for name, result in zip(batch, results):
                    if result == "kept" and counts["kept"] == wanted:
                        continue
                    counts[result] += 1
                    if result == "kept":
                        stem = Path(name).stem
                        rows.append(Row(f"{DATASET}/{kind}/{stem}.jpg", label, kind, f"{kind}:{stem}",
                                        (stem.split("_")[0],), "test"))
                if counts["kept"] == wanted:
                    break
        outcome[kind] = dict(counts)
        print(kind, outcome[kind], flush=True)
    manifest = data_dir / "manifests" / f"{DATASET}.csv"
    write_manifest(manifest, rows)
    report = {
        "dataset": DATASET,
        "description": "DeepFakeFace: IMDB-WIKI photos and three kinds of fakes made from them. Never used for training.",
        "manifest_sha256": file_sha256(manifest),
        "outcome": outcome,
        "evening_out": "faces of at least 100 px in both classes; every crop saved once at JPEG quality 75",
    }
    (ROOT / "reports" / "data" / f"{DATASET}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
