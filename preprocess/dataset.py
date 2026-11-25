"""Sliding-window frame-sequence dataset."""

import os
from collections import OrderedDict

import cv2
import numpy as np
import torch
from torch.utils import data

from tools.paths import list_frames, natural_key


def load_frame(path: str, height: int, width: int) -> np.ndarray:
    """Read an image as float32 ``HWC`` (BGR), resized and scaled to [-1, 1]."""
    image = cv2.imread(path)
    if image is None:
        raise OSError(f"Could not decode image: {path}")
    image = cv2.resize(image, (width, height)).astype(np.float32)
    return image / 127.5 - 1.0


class VideoClipDataset(data.Dataset):
    """Yield ``time_step + num_pred`` consecutive frames stacked on the channel axis.

    Each video of length ``L`` provides ``L - time_step`` windows, starting at every
    frame that leaves room for the full window. Output shape: ``(3 * (time_step +
    num_pred), height, width)``.
    """

    def __init__(self, video_folder: str, height: int, width: int, time_step: int, num_pred: int = 1) -> None:
        self.height, self.width = height, width
        self.time_step, self.num_pred = time_step, num_pred
        self.videos: OrderedDict[str, dict] = OrderedDict()
        for name in sorted(os.listdir(video_folder), key=natural_key):
            path = os.path.join(video_folder, name)
            if os.path.isdir(path):
                frames = list_frames(path)
                self.videos[name] = {"path": path, "frame": frames, "length": len(frames)}
        if not self.videos:
            raise FileNotFoundError(f"No video folders found in '{video_folder}'")

        self.samples: list[tuple[str, int]] = [
            (name, start) for name, v in self.videos.items() for start in range(v["length"] - time_step)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        name, start = self.samples[index]
        frames = self.videos[name]["frame"]
        clip = [
            torch.from_numpy(load_frame(frames[start + i], self.height, self.width)).permute(2, 0, 1)
            for i in range(self.time_step + self.num_pred)
        ]
        return torch.cat(clip, dim=0)

    def windows_per_video(self) -> OrderedDict[str, int]:
        """Number of windows each video contributes (``length - time_step``)."""
        return OrderedDict((n, max(v["length"] - self.time_step, 0)) for n, v in self.videos.items())
