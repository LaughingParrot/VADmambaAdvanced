"""Filesystem helpers: directory creation and ordered frame discovery."""

import os
import re

FRAME_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def ensure_directory(path: str) -> str:
    """Create ``path`` (and parents) if missing and return it."""
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def natural_key(name: str) -> list:
    """Sort key giving natural order, e.g. ``frame_2`` before ``frame_10``."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def list_frames(video_dir: str) -> list[str]:
    """Return the frame image paths of a video directory in natural order."""
    names = [n for n in os.listdir(video_dir) if n.lower().endswith(FRAME_EXTENSIONS)]
    return [os.path.join(video_dir, n) for n in sorted(names, key=natural_key)]
