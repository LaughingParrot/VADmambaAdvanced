"""Sliding-window frame-clip dataset streamed from disk."""

import os
from collections import OrderedDict

import cv2
import numpy as np
import torch
from torch.utils import data

from tools.core.paths import list_frames, list_videos


def load_frame_uint8(path: str, height: int, width: int) -> np.ndarray:
    """Read an image (BGR, as OpenCV loads it) and resize it to ``(height, width)``: ``uint8 HWC``."""
    image = cv2.imread(path)
    if image is None:
        raise OSError(f"Could not decode image: {path}")
    return cv2.resize(image, (width, height))


def to_unit_range(frames_uint8: torch.Tensor) -> torch.Tensor:
    """Map uint8 intensities to float32 in [-1, 1] (``x / 127.5 - 1``)."""
    return frames_uint8.float() / 127.5 - 1.0


def index_videos(split_folder: str) -> OrderedDict[str, list[str]]:
    """Map every video directory name to its ordered frame paths."""
    videos = OrderedDict((os.path.basename(os.path.normpath(path)), list_frames(path))
                         for path in list_videos(split_folder))
    if not videos:
        raise FileNotFoundError(f"No video folders found in '{split_folder}'")
    return videos


class VideoClipDataset(data.Dataset):
    """Clips of ``time_step + num_pred`` consecutive frames, stacked on the channel axis.

    A video of ``L`` frames yields ``L - time_step`` clips (one per start frame that
    leaves room for the whole clip). Each item is ``(3 * (time_step + num_pred), H, W)``
    in [-1, 1]: the first ``3 * time_step`` channels are the input frames, the rest the
    frame(s) to predict.
    """

    def __init__(self, video_folder: str, height: int, width: int, time_step: int, num_pred: int = 1) -> None:
        self.height, self.width = height, width
        self.time_step, self.num_pred = time_step, num_pred
        self.videos = index_videos(video_folder)
        self.samples: list[tuple[str, int]] = [
            (name, start) for name, frames in self.videos.items() for start in range(len(frames) - time_step)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def clip_paths(self, index: int) -> list[str]:
        name, start = self.samples[index]
        return self.videos[name][start:start + self.time_step + self.num_pred]

    def __getitem__(self, index: int) -> torch.Tensor:
        frames = [load_frame_uint8(p, self.height, self.width) for p in self.clip_paths(index)]
        clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)  # (T, 3, H, W) uint8
        return to_unit_range(clip).reshape(-1, self.height, self.width)

    def video_lengths(self) -> OrderedDict[str, int]:
        return OrderedDict((name, len(frames)) for name, frames in self.videos.items())

    def windows_per_video(self) -> OrderedDict[str, int]:
        """Clips each video contributes (``max(L - time_step, 0)``), in dataset order."""
        return OrderedDict((name, max(len(f) - self.time_step, 0)) for name, f in self.videos.items())


__all__ = ["VideoClipDataset", "index_videos", "load_frame_uint8", "to_unit_range"]
