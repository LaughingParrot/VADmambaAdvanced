"""Clip datasets of the TCG-Mamba extension.

A *window* is ``(video, target)``: the ``context`` frames before ``target`` are the input, frame
``target`` is predicted. With ``context = t_length`` the scored test frames and their labels are
exactly those of the baseline (:func:`evaluate.labels.load_clip_labels`).

Per item (a dictionary, default-collatable):

* ``frames (T, C_in, h, w)`` -- grey (``0.114 B + 0.587 G + 0.299 R``) or BGR, in [-1, 1];
* ``target (C_out, h, w)``; ``back`` -- frame ``target - context - 1`` (training-only backward head);
* ``origin (2,)`` -- crop top-left ``(x0, y0)`` in full-frame pixels (D1; zeros without cropping);
* ``motion``/``motion_target (2, h/8, w/8)`` -- codec motion vectors of the last input transition and
  of the target frame, when ``motion_vector_dir`` is set (B3);
* ``objects (1, h, w)`` -- detector box mask of the target frame for loss weighting (D9);
* ``rgb_pair (3, 2, h, w)`` -- frames ``target-1, target`` in BGR for the FlowNet2 teacher (D9);
* ``scene``, ``video``, ``target_index`` -- bookkeeping for per-scene calibration and labels.

Training-time augmentation: random crops (D1), clip-consistent photometric jitter (D6), and
the training pseudo-anomaly family (D5). No flips, no time reversal (D7): they would change
what is normal (location statistics, motion direction).
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Callable

import numpy as np
import torch
from torch.utils import data

from tools.core.data_root import resolve_data_path

from .dataset import index_videos, load_frame_uint8
from .pseudo_anomaly import invert_region, paste_moving_patch, skip_target_index

GREY_WEIGHTS_BGR = np.array([0.114, 0.587, 0.299], dtype=np.float32)


def scene_of(video_name: str, from_name: bool) -> str:
    """Scene id: the prefix before the first ``_`` (ShanghaiTech ``01_001`` -> ``01``) or one shared scene."""
    return video_name.split("_")[0] if from_name and "_" in video_name else "0"


def split_train_val(lengths: OrderedDict[str, int], fraction: float, mode: str, min_frames: int,
                    scene_fn: Callable[[str], str]) -> tuple[dict, dict]:
    """Frame ranges ``video -> (lo, hi)`` of the training and normal-validation parts (P5).

    * ``tail``: the last ``fraction`` of every training video is held out (Ped2, Avenue);
    * ``videos``: ``ceil(fraction * n)`` whole videos per scene are held out (ShanghaiTech).
    Validation parts shorter than ``min_frames`` are dropped.
    """
    train, val = {}, {}
    if fraction <= 0:
        return {v: (0, n) for v, n in lengths.items()}, {}
    if mode == "tail":
        for v, n in lengths.items():
            cut = n - int(round(fraction * n))
            if n - cut >= min_frames and cut >= min_frames:
                train[v], val[v] = (0, cut), (cut, n)
            else:
                train[v] = (0, n)
    elif mode == "videos":
        by_scene: dict[str, list[str]] = OrderedDict()
        for v in lengths:
            by_scene.setdefault(scene_fn(v), []).append(v)
        for vids in by_scene.values():
            n_val = math.ceil(fraction * len(vids)) if len(vids) > 1 else 0
            for v in vids[: len(vids) - n_val]:
                train[v] = (0, lengths[v])
            for v in vids[len(vids) - n_val:]:
                val[v] = (0, lengths[v])
    else:
        raise ValueError(f"val_mode must be 'tail' or 'videos', got {mode!r}")
    return train, val


class TCGClipDataset(data.Dataset):
    """Windows of one split with the options of the ``tcg`` config block."""

    def __init__(self, video_folder: str, cfg, ranges: dict | None = None, train: bool = False,
                 videos: OrderedDict | None = None, seed: int = 0) -> None:
        t = cfg.tcg
        self.h, self.w = cfg.h, cfg.w
        self.context = int(t["context"])
        self.input_grey = t["input_mode"] == "grey"
        self.target_grey = t["target_mode"] == "grey"
        self.train = train
        self.with_back = train and t["backward_weight"] > 0
        self.with_rgb_pair = train and t["flow_teacher_weight"] > 0
        self.crop = int(t["crop_size"]) if (train and t.get("crop_size")) else None
        if self.crop and (self.crop > min(self.h, self.w)):
            raise ValueError(f"crop_size {self.crop} exceeds the frame size {self.h}x{self.w}")
        self.jitter = t["photometric_jitter"] if train else None
        self.pseudo_prob = float(t["pseudo_train_prob"]) if train else 0.0
        self.scene_from_name = bool(t.get("scene_from_name", False))
        self.motion_dir = resolve_data_path(t.get("motion_vector_dir"))
        self.objects_dir = resolve_data_path(t.get("object_boxes_dir")) if train and t["object_weight"] > 1 else None
        self.split_name = os.path.basename(os.path.normpath(video_folder))
        self.videos = videos if videos is not None else index_videos(video_folder)
        ranges = ranges or {v: (0, len(f)) for v, f in self.videos.items()}
        first = self.context + (1 if self.with_back else 0)
        self.windows: list[tuple[str, int]] = []
        for v, rng in ranges.items():  # (lo, hi) or (lo, hi, first_target)
            lo, hi = rng[0], rng[1]
            start = max(lo + first, rng[2] if len(rng) > 2 else 0)
            self.windows.extend((v, tau) for tau in range(start, hi))
        self.ranges = ranges
        self.scenes = sorted({scene_of(v, self.scene_from_name) for v in self.videos})
        self.rng = np.random.default_rng(seed)
        self._mv_cache: dict[str, np.ndarray] = {}
        self._box_cache: dict[str, dict] = {}

    def __len__(self) -> int:
        return len(self.windows)

    # ----------------------------------------------------------------- frames
    def _read(self, video: str, index: int) -> np.ndarray:
        """BGR float ``(3, H, W)`` in [-1, 1]."""
        img = load_frame_uint8(self.videos[video][index], self.h, self.w)
        return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32) / 127.5 - 1.0

    @staticmethod
    def to_grey(bgr: np.ndarray) -> np.ndarray:
        return np.tensordot(GREY_WEIGHTS_BGR, bgr, axes=(0, -3))[..., None, :, :] if bgr.ndim == 4 else \
            np.tensordot(GREY_WEIGHTS_BGR, bgr, axes=(0, 0))[None]

    def _motion(self, video: str, index: int) -> np.ndarray | None:
        """Codec motion vectors of frame ``index`` (motion from ``index-1``): ``(2, H/8, W/8)`` in pixels."""
        if not self.motion_dir:
            return None
        if video not in self._mv_cache:
            path = os.path.join(self.motion_dir, self.split_name, f"{video}.npy")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing motion vectors {path} (run tools.data.extract_motion_vectors)")
            self._mv_cache[video] = np.load(path, mmap_mode="r")
        return np.asarray(self._mv_cache[video][index, :2], dtype=np.float32)

    def _objects(self, video: str, index: int) -> np.ndarray:
        """Union of detector boxes (normalised ``x0, y0, x1, y1``) of a frame as a ``(1, H, W)`` mask."""
        if video not in self._box_cache:
            path = os.path.join(self.objects_dir, self.split_name, f"{video}.npz")
            self._box_cache[video] = dict(np.load(path)) if os.path.isfile(path) else {}
        mask = np.zeros((1, self.h, self.w), dtype=np.float32)
        for x0, y0, x1, y1 in self._box_cache[video].get(str(index), np.zeros((0, 4))):
            mask[0, int(y0 * self.h):int(math.ceil(y1 * self.h)), int(x0 * self.w):int(math.ceil(x1 * self.w))] = 1
        return mask

    # ------------------------------------------------------------------- item
    def _crop_origin(self) -> tuple[int, int]:
        if not self.crop:
            return 0, 0
        step = 8  # aligned to the motion-vector grid
        x0 = int(self.rng.integers(0, (self.w - self.crop) // step + 1)) * step
        y0 = int(self.rng.integers(0, (self.h - self.crop) // step + 1)) * step
        return x0, y0

    def load_window(self, video: str, tau: int, target_index: int | None = None) -> dict:
        """Raw window (no augmentation); ``target_index`` overrides the predicted frame (selection pseudo-anomalies)."""
        ctx = np.stack([self._read(video, k) for k in range(tau - self.context, tau)])  # (T, 3, H, W)
        tgt_bgr = self._read(video, tau if target_index is None else target_index)
        item = {"frames_bgr": ctx, "target_bgr": tgt_bgr}
        if self.with_back:
            item["back_bgr"] = self._read(video, tau - self.context - 1)
        if self.motion_dir:
            item["motion"] = self._motion(video, tau - 1)
            item["motion_target"] = self._motion(video, tau if target_index is None else target_index)
        if self.objects_dir:
            item["objects"] = self._objects(video, tau)
        return item

    def finalize(self, raw: dict, video: str, tau: int, origin=(0, 0)) -> dict:
        """Colour conversion, crop and tensors."""
        x0, y0 = origin
        size_h = self.crop or self.h
        size_w = self.crop or self.w

        def cut(a: np.ndarray) -> np.ndarray:
            return a[..., y0:y0 + size_h, x0:x0 + size_w]

        frames = raw["frames_bgr"]
        out = {
            "frames": cut(self.to_grey(frames) if self.input_grey else frames),
            "target": cut(self.to_grey(raw["target_bgr"]) if self.target_grey else raw["target_bgr"]),
            "origin": np.array([x0, y0], dtype=np.float32),
            "scene": self.scenes.index(scene_of(video, self.scene_from_name)),
            "video": list(self.videos).index(video),
            "target_index": tau,
        }
        if "back_bgr" in raw:
            out["back"] = cut(self.to_grey(raw["back_bgr"]) if self.target_grey else raw["back_bgr"])
        if self.with_rgb_pair:
            out["rgb_pair"] = cut(np.stack([frames[-1], raw["target_bgr"]], axis=1))  # (3, 2, H, W)
        for key in ("motion", "motion_target"):
            if key in raw:
                out[key] = raw[key][:, y0 // 8:(y0 + size_h) // 8, x0 // 8:(x0 + size_w) // 8]
        if "objects" in raw:
            out["objects"] = cut(raw["objects"])
        return {k: torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
                for k, v in out.items()}

    def _augment(self, raw: dict) -> dict:
        if self.jitter:
            gain = self.rng.uniform(*self.jitter["gain"])
            bias = self.rng.uniform(*self.jitter["bias"])
            for key in ("frames_bgr", "target_bgr", "back_bgr"):
                if key in raw:
                    raw[key] = np.clip(raw[key] * gain + bias, -1.0, 1.0)
        if self.pseudo_prob > 0 and self.rng.random() < self.pseudo_prob:
            dv, dtau = self.windows[int(self.rng.integers(len(self.windows)))]
            donor = self._read(dv, dtau)
            raw["frames_bgr"] = paste_moving_patch(raw["frames_bgr"], donor, self.rng)
        return raw

    def __getitem__(self, index: int) -> dict:
        video, tau = self.windows[index]
        if self.train:  # per-item generator from torch's RNG, which DataLoader seeds differently per worker
            self.rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))
        raw = self.load_window(video, tau)
        if self.train:
            raw = self._augment(raw)
        return self.finalize(raw, video, tau, self._crop_origin())

    def windows_per_video(self) -> OrderedDict[str, int]:
        counts: OrderedDict[str, int] = OrderedDict((v, 0) for v in self.videos)
        for v, _ in self.windows:
            counts[v] += 1
        return counts

    def video_lengths(self) -> OrderedDict[str, int]:
        return OrderedDict((v, len(f)) for v, f in self.videos.items())


class PseudoSelectionDataset(data.Dataset):
    """Normal-validation windows paired with selection-family pseudo-anomalies (label-free selection).

    Item ``2i`` is window ``i`` unchanged (``pseudo_label 0``); item ``2i+1`` is the same window
    with a pseudo-anomaly (``pseudo_label 1``): a skip-frame target (``kind 1``, motion) on even
    windows, an inverted region in the target (``kind 2``, appearance) on odd ones. Fixed seed, so
    every evaluation sees the same set.
    """

    def __init__(self, base: TCGClipDataset, seed: int = 12345) -> None:
        self.base = base
        self.seed = seed

    def __len__(self) -> int:
        return 2 * len(self.base)

    def __getitem__(self, index: int) -> dict:
        i, anomalous = divmod(index, 2)
        video, tau = self.base.windows[i]
        rng = np.random.default_rng(self.seed + i)
        kind = 0
        if anomalous:
            kind = 1 if i % 2 == 0 else 2
            if kind == 1:
                skip = skip_target_index(tau, len(self.base.videos[video]), rng)
                if skip is None:
                    kind = 2
                else:
                    raw = self.base.load_window(video, tau, target_index=skip)
            if kind == 2:
                raw = self.base.load_window(video, tau)
                raw["target_bgr"] = invert_region(raw["target_bgr"], rng)
        else:
            raw = self.base.load_window(video, tau)
        item = self.base.finalize(raw, video, tau)
        item["pseudo_label"] = anomalous
        item["pseudo_kind"] = kind
        return item


__all__ = ["PseudoSelectionDataset", "TCGClipDataset", "scene_of", "split_train_val"]
