"""Turn the 140k Real and Fake Faces download into aligned crops and a manifest.

    python scripts/prepare_gan140k.py --parquet-dir <folder with the parquet files>

The provided train/validation/test split is kept. Images that appear again, exactly
or nearly, in another split are dropped from the larger split, never from test.
Safe to stop and restart: finished parts are kept.

Writes (all under data/, which is not committed, except the summary):
    data/gan140k/<split>/...jpg       face crops
    data/manifests/gan140k.csv        path, label, source, video_id, identity_ids, split
    reports/data/gan140k.json         counts, duplicates and class-balance checks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.checkpoint import file_sha256  # noqa: E402
from deepfake_recognition.data.manifest import Row, read_manifest, write_manifest  # noqa: E402
from deepfake_recognition.labels import CLASS_NAMES, FAKE, LABEL_MAP, REAL  # noqa: E402
from deepfake_recognition.preprocess import PARAMS, load_image, save_crop  # noqa: E402

DATASET = "gan140k"
SOURCES = {"real": "ffhq", "fake": "stylegan"}
SPLIT_NAMES = {"train": "train", "validation": "val", "test": "test"}
THUMB = 32
HASH_BITS = 64
# Many StyleGAN images here are the same generated person with different fine noise.
# Checked by eye on pairs between train and test: above 0.92 correlation most pairs are
# such copies, below it they are different people. A wrong match only costs a training image.
MAX_HASH_DISTANCE = 16
MIN_CORRELATION = 0.92

_pipeline = None


def perceptual_hash(gray: np.ndarray) -> np.ndarray:
    """64 bits: which low DCT frequencies of a 32 x 32 grey image exceed their median."""
    import cv2

    low = cv2.dct(gray.astype(np.float32))[:8, :8].ravel()
    return low > np.median(low[1:])


def process_part(task: tuple[str, int, str, str, str]) -> dict:
    """Detect, crop and fingerprint every image in one parquet row group."""
    global _pipeline
    import cv2
    import pyarrow.parquet as pq

    from deepfake_recognition.utils.face_pipeline import FacePipeline

    cv2.setNumThreads(1)
    parquet, group, split, out_dir, part_path = task
    if _pipeline is None:
        _pipeline = FacePipeline()
    table = pq.ParquetFile(parquet).read_row_group(group)
    columns: dict[str, list] = {k: [] for k in (
        "path", "label", "image_id", "md5", "hash", "thumb", "score", "outside", "faces", "width", "height", "bytes")}
    failed = []
    for record in table.to_pylist():
        data, name = record["image"]["bytes"], record["image"]["path"]
        label = CLASS_NAMES[record["label"]]
        image_id = Path(name).stem
        image = load_image(data)
        faces = _pipeline.detect(image)
        if not faces:
            failed.append((label, image_id))
            continue
        face = max(faces, key=lambda f: f.area)
        path = f"{DATASET}/{split}/{label}/{image_id[:2]}/{image_id}.jpg"
        save_crop(_pipeline.crop(image, face), Path(out_dir) / path)
        gray = cv2.resize(np.asarray(image.convert("L")), (THUMB, THUMB), interpolation=cv2.INTER_AREA)
        for key, value in {
            "path": path, "label": record["label"], "image_id": image_id,
            "md5": hashlib.md5(data).hexdigest(), "hash": perceptual_hash(gray), "thumb": gray,
            "score": face.confidence, "outside": _pipeline.outside_fraction(image, face),
            "faces": len(faces), "width": image.width, "height": image.height, "bytes": len(data),
        }.items():
            columns[key].append(value)
    temporary = part_path + ".tmp.npz"
    np.savez(temporary, split=split, failed=np.array(failed, dtype=str).reshape(-1, 2),
             **{k: np.array(v) for k, v in columns.items()})
    os.replace(temporary, part_path)
    return {"images": table.num_rows, "failed": len(failed)}


def near_pairs(hash_a, thumb_a, hash_b, thumb_b, same: bool = False, block: int = 4000) -> list[tuple[int, int]]:
    """Index pairs that are near duplicates. Compares everything with everything on the GPU if there is one."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    def bits(h):
        return torch.tensor(h * 2.0 - 1.0, device=device, dtype=dtype)

    def unit(t):
        flat = torch.tensor(t.reshape(len(t), -1), device=device, dtype=torch.float32)
        flat = flat - flat.mean(dim=1, keepdim=True)
        return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-6)

    ha, hb, ta, tb = bits(hash_a), bits(hash_b), unit(thumb_a), unit(thumb_b)
    pairs = []
    for start in range(0, len(ha), block):
        distance = (HASH_BITS - ha[start : start + block] @ hb.T) / 2
        i, j = torch.nonzero(distance <= MAX_HASH_DISTANCE, as_tuple=True)
        i = i + start
        if same:
            i, j = i[i < j], j[i < j]
        for k in range(0, len(i), 500_000):
            left, right = i[k : k + 500_000], j[k : k + 500_000]
            keep = (ta[left] * tb[right]).sum(dim=1) >= MIN_CORRELATION
            pairs += list(zip(left[keep].tolist(), right[keep].tolist()))
    return pairs


def separation(labels: np.ndarray, values: np.ndarray) -> float:
    """AUC of one side measurement used alone as a detector. 0.5 means it gives nothing away."""
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(labels == FAKE, values)), 4)


def build(parts: list[Path], data_dir: Path, report_path: Path) -> None:
    loaded = [np.load(p) for p in parts]
    data = {k: np.concatenate([part[k] for part in loaded]) for k in loaded[0].files if k not in ("split", "failed")}
    split = np.concatenate([np.full(len(part["label"]), str(part["split"])) for part in loaded])
    failures = Counter(f"{part['split']}/{label}" for part in loaded for label in part["failed"][:, 0])
    count = len(split)

    # Drop from train first, then val. Test stays as provided.
    dropped = np.zeros(count, dtype=bool)
    exact, near = {}, {}
    index = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    for loser, keeper in (("train", "test"), ("val", "test"), ("train", "val")):
        a, b = index[loser], index[keeper]
        is_exact = np.isin(data["md5"][a], data["md5"][b])
        pairs = near_pairs(data["hash"][a], data["thumb"][a], data["hash"][b], data["thumb"][b])
        is_near = np.zeros(len(a), dtype=bool)
        is_near[[i for i, _ in pairs]] = True
        exact[f"{loser} also in {keeper}"] = int(is_exact.sum())
        near[f"{loser} also in {keeper}"] = int((is_near & ~is_exact).sum())
        dropped[a[is_exact | is_near]] = True
        np.save(data_dir / DATASET / f"near_{loser}_{keeper}.npy",
                np.array([(data["path"][a[i]], data["path"][b[j]]) for i, j in pairs], dtype=str).reshape(-1, 2))
    within = {s: len(near_pairs(data["hash"][i], data["thumb"][i], data["hash"][i], data["thumb"][i], same=True))
              for s, i in index.items()}

    ids: dict[str, set] = {}
    for image_id, s in zip(data["image_id"], split):
        ids.setdefault(str(image_id), set()).add(s)
    shared_ids = sum(len(s) > 1 for s in ids.values())

    rows = []
    for i in np.flatnonzero(~dropped):
        label = CLASS_NAMES[data["label"][i]]
        rows.append(Row(str(data["path"][i]), label, SOURCES[label], f"{SOURCES[label]}:{data['image_id'][i]}",
                        (), str(split[i])))
    manifest = data_dir / "manifests" / f"{DATASET}.csv"
    write_manifest(manifest, rows)
    rows = read_manifest(manifest)

    labels = data["label"]
    report = {
        "dataset": DATASET,
        "description": "140k Real and Fake Faces: FFHQ photographs and StyleGAN images, 256 x 256",
        "manifest_sha256": file_sha256(manifest),
        "preprocess_version": PARAMS["version"],
        "images_read": count + sum(failures.values()),
        "no_face_found": {f"{s}/{c}": failures.get(f"{s}/{c}", 0) for s in index for c in LABEL_MAP},
        "kept": {f"{s}/{c}": sum(r.split == s and r.label == c for r in rows) for s in index for c in LABEL_MAP},
        "dropped_duplicates": {
            "exact": exact, "near": near, "total_images_dropped": int(dropped.sum()),
            "near_duplicate_rule": f"hash distance <= {MAX_HASH_DISTANCE} of {HASH_BITS} and thumbnail correlation >= {MIN_CORRELATION}",
        },
        "near_duplicate_pairs_inside_a_split": within,
        "image_ids_in_more_than_one_split": shared_ids,
        "giveaway_checks": {
            "note": "AUC of each measurement used alone to tell fake from real. 0.5 gives nothing away.",
            "crop_outside_photo": separation(labels, data["outside"]),
            "face_detector_score": separation(labels, data["score"]),
            "source_file_bytes": separation(labels, data["bytes"]),
            "crop_file_bytes": separation(labels, np.array([(data_dir / p).stat().st_size for p in data["path"]])),
            "source_sizes": sorted({f"{w}x{h}" for w, h in zip(data["width"].tolist(), data["height"].tolist())}),
            "mean_share_of_crop_outside_photo": {
                c: round(float(data["outside"][labels == v].mean()), 5) for c, v in (("real", REAL), ("fake", FAKE))},
        },
        "identities": "The dataset does not say who is shown, so overlap of people between splits cannot be checked.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "data" / f"{DATASET}.json")
    parser.add_argument("--pattern", default=r"(train|validation|test)-\d+", help="regex that finds the split in a file name")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    # Crops depend on the preprocessing, so parts made with other settings are not reused.
    version = hashlib.sha256(json.dumps(PARAMS, sort_keys=True).encode()).hexdigest()[:12]
    part_dir = args.data_dir / DATASET / "parts" / version
    part_dir.mkdir(parents=True, exist_ok=True)
    tasks, parts = [], []
    for file in sorted(args.parquet_dir.glob("f140-*.parquet")):
        match = re.search(args.pattern, file.stem)
        if not match:
            continue
        names = json.loads(pq.ParquetFile(file).schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        if {n: i for i, n in enumerate(names)} != LABEL_MAP:
            sys.exit(f"{file.name} uses label names {names}, expected {LABEL_MAP}")
        for group in range(pq.ParquetFile(file).num_row_groups):
            part = part_dir / f"{file.stem}-{group}.npz"
            parts.append(part)
            if not part.exists():
                tasks.append((str(file), group, SPLIT_NAMES[match.group(1)], str(args.data_dir), str(part)))
    if not parts:
        sys.exit(f"no parquet files found in {args.parquet_dir}")
    print(f"{len(parts)} parts, {len(tasks)} to do", flush=True)

    started, done = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        for n, future in enumerate(as_completed([pool.submit(process_part, t) for t in tasks]), 1):
            done += future.result()["images"]
            rate = done / (time.time() - started)
            print(f"part {n}/{len(tasks)}  {done} images  {rate:.0f}/s", flush=True)
    build(parts, args.data_dir, args.report)


if __name__ == "__main__":
    main()
