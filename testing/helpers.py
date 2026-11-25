"""Synthetic data for tests."""

import os

import cv2
import numpy as np


def make_videos(root: str, lengths: dict[str, int], size: int = 16, name_fmt: str = "frame_{}.jpg") -> None:
    rng = np.random.RandomState(0)
    for video, n in lengths.items():
        os.makedirs(os.path.join(root, video), exist_ok=True)
        for i in range(1, n + 1):
            frame = rng.randint(0, 255, (size, size, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(root, video, name_fmt.format(i)), frame)
