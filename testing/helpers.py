"""Shared fixtures for the test suite: synthetic videos, configs and stand-in networks."""

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

TEMPLATE_PATH = os.path.join(PROJECT_ROOT, "dataset", "dataset_configs.json.template")


def make_videos(root: str, lengths: dict[str, int], size: int = 16, name_fmt: str = "frame_{}.jpg",
                seed: int = 0) -> None:
    """Random-noise JPEG videos ``root/<video>/<frame>``."""
    rng = np.random.RandomState(seed)
    for video, n in lengths.items():
        os.makedirs(os.path.join(root, video), exist_ok=True)
        for i in range(1, n + 1):
            frame = rng.randint(0, 255, (size, size, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(root, video, name_fmt.format(i)), frame)


def make_moving_square_videos(root: str, lengths: dict[str, int], size: int = 64,
                              anomalous: dict[str, list[int]] | None = None) -> None:
    """A grey square drifting right one pixel per frame; listed frames get a bright blob ("anomaly")."""
    anomalous = anomalous or {}
    for video, n in lengths.items():
        os.makedirs(os.path.join(root, video), exist_ok=True)
        for i in range(n):
            frame = np.full((size, size, 3), 40, dtype=np.uint8)
            x = 8 + i
            frame[24:40, x:x + 16] = 160
            if i in anomalous.get(video, []):
                frame[4:20, 40:60] = 255
            cv2.imwrite(os.path.join(root, video, f"{i:04d}.jpg"), frame)


def write_config(path: str, profiles: dict) -> str:
    """Write a dataset config whose ``base`` profile is the tracked template's base."""
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        base = json.load(f)["base"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"base": base, **profiles}, f, indent=2)
    return path


def tiny_cfg(**overrides):
    """Template ``base`` profile shrunk for fast CPU tests (64x64, t_length 3)."""
    from preprocess.config_loader import load_dataset_config

    defaults = {"h": 64, "w": 64, "t_length": 3, "epochs": 1, "num_workers": 0, "num_workers_test": 0,
                "flownet_weights": None, "dataset_type": "synthetic"}
    defaults.update(overrides)
    return load_dataset_config("base", TEMPLATE_PATH, defaults)


class LastFramePredictor(nn.Module):
    """Predicts the last input frame (stand-in for the FP stream)."""

    def forward(self, x):
        return x[:, -3:], torch.zeros((), device=x.device)


class HalfFlowReconstructor(nn.Module):
    """Returns half the flow (stand-in for the FR stream)."""

    def forward(self, flow):
        return flow * 0.5, torch.zeros((), device=flow.device)


class DifferenceFlow(nn.Module):
    """Frame difference of the first two channels as a 2-channel "flow" (stand-in for FlowNet2-SD)."""

    def forward(self, pair):  # (B, 3, 2, H, W)
        return pair[:, :2, 1] - pair[:, :2, 0]
