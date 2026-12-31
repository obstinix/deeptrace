"""No video, and no person where the dataset names them, may cross splits."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from deepfake_recognition.data.manifest import (
    LeakageError,
    ManifestDataset,
    Row,
    read_manifest,
    write_manifest,
)

MANIFESTS = sorted((Path(__file__).parents[1] / "data" / "manifests").glob("*.csv"))


def row(name, split="train", label="real", people=(), video=None, source="s"):
    return Row(f"d/{name}.jpg", label, source, video or name, tuple(people), split)


def test_round_trip(tmp_path):
    rows = [row("a", people=("id1",)), row("b", "test", "fake", ("id2", "id3"))]
    write_manifest(tmp_path / "d.csv", rows)
    assert read_manifest(tmp_path / "d.csv") == rows


@pytest.mark.parametrize("bad", [
    [row("a", video="v"), row("b", "test", video="v")],
    [row("a", people=("id1",)), row("b", "test", "fake", ("id2", "id1"))],
])
def test_leaks_are_refused_on_write_and_read(tmp_path, bad):
    with pytest.raises(LeakageError):
        write_manifest(tmp_path / "d.csv", bad)
    lines = ["path,label,source,video_id,identity_ids,split"]
    lines += [f"{r.path},{r.label},{r.source},{r.video_id},{';'.join(r.identity_ids)},{r.split}" for r in bad]
    (tmp_path / "d.csv").write_text("\n".join(lines) + "\n")
    with pytest.raises(LeakageError):
        read_manifest(tmp_path / "d.csv")


def test_person_overlap_needs_an_explicit_flag(tmp_path):
    rows = [row("a", people=("id1",)), row("b", "test", people=("id1",))]
    write_manifest(tmp_path / "d.csv", rows, allow_identity_overlap=True)
    with pytest.raises(LeakageError):
        read_manifest(tmp_path / "d.csv")
    assert len(read_manifest(tmp_path / "d.csv", allow_identity_overlap=True)) == 2


@pytest.mark.parametrize("bad", [
    [row("a", label="maybe")], [row("a", split="dev")], [row("a"), row("a")],
    [Row("../a.jpg", "real", "s", "a", (), "train")], [Row("d/a.jpg", "real", "s", "", (), "train")],
])
def test_invalid_rows_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        write_manifest(tmp_path / "d.csv", bad)


def test_dataset_reads_labels_and_splits_from_the_manifest(tmp_path):
    rows = [row("a"), row("b", label="fake"), row("c", "val")]
    for r in rows:
        (tmp_path / r.path).parent.mkdir(exist_ok=True)
        Image.new("RGB", (320, 320)).save(tmp_path / r.path)
    write_manifest(tmp_path / "manifests" / "d.csv", rows)
    dataset = ManifestDataset(tmp_path / "manifests" / "d.csv", "train", 224)
    assert dataset.dataset_id == "d" and dataset.targets().tolist() == [0, 1]
    tensor, target, index = dataset[1]
    assert tensor.shape == (3, 224, 224) and (target, index) == (1, 1)
    (tmp_path / rows[0].path).write_bytes(b"broken")
    with pytest.raises(OSError):
        dataset[0]


def test_sample_weights_balance_classes_and_sources(tmp_path):
    rows = [row(f"r{i}", source="many" if i else "few") for i in range(9)] + [row("f", label="fake")]
    write_manifest(tmp_path / "manifests" / "d.csv", rows)
    dataset = ManifestDataset(tmp_path / "manifests" / "d.csv", "train", 224)
    weights = dataset.sample_weights()
    totals = {}
    for r, w in zip(dataset.rows, weights):
        totals[(r.label, r.source)] = totals.get((r.label, r.source), 0) + w
    assert np.isclose(totals[("real", "few")], totals[("real", "many")])
    assert np.isclose(totals[("real", "few")] + totals[("real", "many")], totals[("fake", "s")])


@pytest.mark.skipif(not MANIFESTS, reason="no dataset has been prepared on this machine")
@pytest.mark.parametrize("path", MANIFESTS, ids=[p.stem for p in MANIFESTS])
def test_prepared_datasets_do_not_leak(path):
    rows = read_manifest(path)  # raises LeakageError on any overlap
    by_split = {s: {r.video_id for r in rows if r.split == s} for s in ("train", "val", "test")}
    if path.stem == "deepfakeface":  # the unseen set may only ever be a test set
        assert not by_split["train"] and not by_split["val"]
    else:
        assert all(by_split.values())
    assert not by_split["train"] & by_split["val"]
    assert not by_split["train"] & by_split["test"]
    assert not by_split["val"] & by_split["test"]
    data_dir = path.parent.parent
    for r in rows[:: max(1, len(rows) // 500)]:
        assert (data_dir / r.path).is_file(), r.path
