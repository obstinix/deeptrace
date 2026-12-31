"""The toy video generator must work, and must never touch real data folders."""
from pathlib import Path

import cv2
import pytest

from tests.fixtures.synthetic_videos import FAKE_DIR, MARKER, REAL_DIR, REPO_ROOT, generate


def test_generates_readable_toy_videos(tmp_path):
    out = generate(tmp_path / "toy", n_videos=1, n_frames=3)
    assert (out / MARKER).exists()
    for folder in (REAL_DIR, FAKE_DIR):
        (video,) = (out / folder).glob("*.mp4")
        capture = cv2.VideoCapture(str(video))
        ok, frame = capture.read()
        capture.release()
        assert ok and frame.shape == (224, 224, 3)


def test_may_overwrite_its_own_output(tmp_path):
    generate(tmp_path / "toy", n_videos=1, n_frames=2)
    generate(tmp_path / "toy", n_videos=1, n_frames=2)


@pytest.mark.parametrize("folder", ["data/raw", "data/frames", "Celeb-real", "Celeb-DF-v2/new", "gan140k", "unseen/x"])
def test_refuses_data_folders(tmp_path, folder):
    target = tmp_path / folder
    with pytest.raises(ValueError, match="data folder"):
        generate(target)
    assert not target.exists()


def test_refuses_repo_root_and_repo_data():
    for target in (REPO_ROOT, REPO_ROOT / "data" / "toy", Path("data")):
        with pytest.raises(ValueError):
            generate(target)


def test_refuses_a_folder_with_other_files(tmp_path):
    (tmp_path / "photo.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        generate(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["photo.jpg"]
