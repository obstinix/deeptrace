"""Toy videos for smoke-testing the data pipeline.

"Real" videos show a green circle and "fake" videos a red square. A model that
separates them has learned nothing about faces, so these files must never sit
next to real training data and no metric measured on them may be published.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MARKER = "SYNTHETIC_TOY_DATA.txt"
REAL_DIR = "toy-real"
FAKE_DIR = "toy-fake"

# A folder with one of these names, at any depth, is treated as real data.
_DATA_DIR_NAMES = {"data", "dataset", "datasets", "celeb-real", "youtube-real", "celeb-synthesis"}
_DATA_DIR_PREFIXES = ("celeb-df", "celebdf", "celeb_df", "gan140k", "faceforensics", "df40", "unseen")


def check_output_dir(output: Path) -> Path:
    """Return the resolved folder, or raise ValueError if it could hold real data."""
    output = output.resolve()
    for part in output.parts:
        name = part.lower()
        if name in _DATA_DIR_NAMES or name.startswith(_DATA_DIR_PREFIXES):
            raise ValueError(f"refusing to write toy videos into a data folder: {output}")
    if output == REPO_ROOT:
        raise ValueError("refusing to write toy videos into the repository root")
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"not a folder: {output}")
        if any(output.iterdir()) and not (output / MARKER).exists():
            raise ValueError(f"refusing to write toy videos into a folder that is not empty: {output}")
    return output


def write_video(path: Path, is_real: bool, n_frames: int, size: int = 224) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (size, size))
    if not writer.isOpened():
        raise RuntimeError(f"could not open a video writer for {path}")
    rng = np.random.default_rng(0)
    mid = size // 2
    try:
        for _ in range(n_frames):
            frame = rng.integers(100, 150, (size, size, 3), dtype=np.uint8)
            if is_real:
                cv2.circle(frame, (mid, mid), 40, (0, 255, 0), -1)
            else:
                cv2.rectangle(frame, (mid - 40, mid - 40), (mid + 40, mid + 40), (0, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()


def generate(output: Path, n_videos: int = 2, n_frames: int = 10) -> Path:
    """Write n_videos toy videos per class and return the output folder."""
    output = check_output_dir(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / MARKER).write_text("Toy shapes for smoke tests. Not faces. Never train or report on this.\n")
    for i in range(n_videos):
        write_video(output / REAL_DIR / f"toy_real_{i:03d}.mp4", True, n_frames)
        write_video(output / FAKE_DIR / f"toy_fake_{i:03d}.mp4", False, n_frames)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new or empty folder outside any data folder")
    parser.add_argument("--videos", type=int, default=2, help="videos per class")
    args = parser.parse_args()
    try:
        print(f"toy videos written to {generate(args.output, args.videos)}")
    except ValueError as error:
        parser.error(str(error))
