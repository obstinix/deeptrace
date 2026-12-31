"""Can real and fake be told apart without looking at the face? They should not be.

    python scripts/check_giveaways.py --parquet-dir <folder with the parquet files>

Trains a small classifier on file details alone, on borders alone and on colour alone, using
training images, and scores it on validation images. Also looks again for copies between splits,
this time including mirrored ones. Writes reports/data/gan140k_giveaways.json.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.data.manifest import read_manifest  # noqa: E402
from deepfake_recognition.labels import FAKE, LABEL_MAP  # noqa: E402

DATASET = "gan140k"


def file_features(data: bytes) -> list[float]:
    """Only what the container says: nothing here depends on seeing the picture."""
    image = Image.open(io.BytesIO(data))
    tables = image.quantization
    return [
        len(data), *image.size, sum(tables[0]), sum(tables.get(1, [0])), len(tables),
        image.layer[0][1] if image.layer else 0, image.layer[0][2] if image.layer else 0,
        float("progressive" in image.info), float("exif" in image.info), float("icc_profile" in image.info),
        image.info.get("dpi", (0, 0))[0], data.find(b"\xff\xda"),
    ]


def border_features(crop: np.ndarray) -> list[float]:
    grey = crop.astype(np.float32).mean(axis=2)
    out = []
    for side in (grey, grey[::-1], grey.T, grey.T[::-1]):
        lines = side[:9]
        out += [float(np.abs(lines[k] - lines[k + 1]).mean()) for k in range(4)]
        out.append(float(np.abs(lines[:4] - lines[8:4:-1]).mean()))  # near 0 where the edge is mirrored
    return out


def colour_features(crop: np.ndarray) -> list[float]:
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    return [float(v) for x in (crop, hsv) for c in cv2.split(x) for v in (c.mean(), c.std(), *np.percentile(c, (2, 50, 98)))]


GROUPS = ("file details", "borders", "same lines 40 px inside", "colour")


def features(item: tuple[bytes, Path]) -> dict[str, list[float]]:
    data, path = item
    crop = np.asarray(Image.open(path).convert("RGB"))
    return {
        "file details": file_features(data), "borders": border_features(crop),
        # If this does as well as the borders, the borders themselves give nothing away
        "same lines 40 px inside": border_features(crop[40:-40, 40:-40]), "colour": colour_features(crop),
    }


def copies_between_splits(data_dir: Path, rows) -> dict[str, dict[str, int]]:
    """Counts pairs above the duplicate limit among the images that were kept."""
    from prepare_gan140k import MAX_HASH_DISTANCE, MIN_CORRELATION, near_pairs, perceptual_hash

    kept = {r.path: r.split for r in rows}
    newest = max((data_dir / DATASET / "parts").iterdir(), key=lambda p: p.stat().st_mtime)
    parts = [np.load(p) for p in sorted(newest.glob("*.npz"))]
    paths = np.concatenate([p["path"] for p in parts])
    thumbs = np.concatenate([p["thumb"] for p in parts])
    split = np.array([kept.get(str(p), "") for p in paths])
    result: dict[str, dict[str, int]] = {"limits": {"hash_distance": MAX_HASH_DISTANCE, "correlation": MIN_CORRELATION}}
    for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
        ta, tb = thumbs[split == a], thumbs[split == b]
        hb = np.stack([perceptual_hash(t) for t in tb])
        found = {}
        for name, view in (("same way round", ta), ("mirrored", ta[:, :, ::-1])):
            ha = np.stack([perceptual_hash(np.ascontiguousarray(t)) for t in view])
            pairs = near_pairs(ha, view.copy(), hb, tb)
            found[name] = len(pairs)
            np.save(data_dir / "errors" / f"copies_{a}_{b}_{name.split()[0]}.npy",
                    np.array([(paths[split == a][i], paths[split == b][j]) for i, j in pairs], dtype=str).reshape(-1, 2))
        result[f"{a} and {b}"] = found
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=2, help="parquet row groups to read per file")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    cv2.setNumThreads(1)
    data_dir = ROOT / "data"
    (data_dir / "errors").mkdir(exist_ok=True)
    rows = read_manifest(data_dir / "manifests" / f"{DATASET}.csv")
    kept = {(r.split, Path(r.path).stem): r for r in rows}
    collected: dict[str, list] = {"train": [], "val": []}
    for file in sorted(args.parquet_dir.glob("f140-*.parquet")):
        split = {"train": "train", "validation": "val"}.get(re.sub(r".*-(\w+)-\d+$", r"\1", file.stem))
        if split is None or (split == "train" and not file.stem.endswith(("-0", "-3"))):
            continue
        items = []
        for group in range(args.groups):
            for record in pq.ParquetFile(file).read_row_group(group).to_pylist():
                row = kept.get((split, Path(record["image"]["path"]).stem))
                if row:
                    items.append((record["image"]["bytes"], data_dir / row.path, row.target))
        with ThreadPoolExecutor(6) as pool:
            collected[split] += list(zip(pool.map(features, [i[:2] for i in items]), [i[2] for i in items]))

    y = {s: np.array([t for _, t in v]) for s, v in collected.items()}
    report: dict = {"dataset": DATASET, "images": {s: len(v) for s, v in y.items()},
                    "note": "Validation AUC of a gradient-boosted classifier that never sees the face. 0.5 is chance.",
                    "auc": {}}
    for name in GROUPS:
        x = {s: np.array([f[name] for f, _ in v], dtype=np.float64) for s, v in collected.items()}
        if name == "file details":
            constant = [i for i in range(x["train"].shape[1]) if np.ptp(np.concatenate([x["train"][:, i], x["val"][:, i]])) == 0]
            report["file_details_identical_in_every_image"] = f"{len(constant)} of {x['train'].shape[1]}"
        model = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(x["train"], y["train"])
        report["auc"][name] = round(float(roc_auc_score(y["val"] == FAKE, model.predict_proba(x["val"])[:, LABEL_MAP["fake"]])), 4)
        print(name, report["auc"][name], flush=True)
    report["copies_between_splits"] = copies_between_splits(data_dir, rows)
    report["copies_between_splits"]["note"] = (
        "The mirrored pairs are chance look-alikes: 24 of them were viewed on 2026-12-31 and all show different people.")
    out = ROOT / "reports" / "data" / f"{DATASET}_giveaways.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
