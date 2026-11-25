"""Builds the TCG-Mamba data splits: training, normal-validation (calibration + selection) and test.

Normal validation (P5) is carved out of the *training* videos (``tcg.val_mode``):
  * ``tail``   -- the last ``val_fraction`` of every training video (long videos: Avenue);
  * ``videos`` -- ``ceil(val_fraction * n)`` whole videos per scene (short videos: UCSD;
    many scenes: ShanghaiTech).
Each validation part is split in time into a *calibration* half (fits statistics) and a
*selection* half (scored together with its pseudo-anomalies to choose options), so the windows
that fit a statistic are not the ones that judge it. With too few frames both halves fall back
to the whole validation part (``select_split: same``).
"""

from __future__ import annotations

from collections import OrderedDict

from evaluate.labels import load_clip_labels

from .dataset import index_videos
from .tcg_dataset import PseudoSelectionDataset, TCGClipDataset, scene_of, split_train_val


def _halves(val_ranges: dict, context: int) -> tuple[dict, dict] | None:
    calib, select = {}, {}
    for v, (lo, hi) in val_ranges.items():
        mid = (lo + context + hi) // 2
        if mid - (lo + context) >= 1 and hi - mid >= 1:
            calib[v] = (lo, mid)
            select[v] = (lo, hi, mid)
    return (calib, select) if calib else None


def build_tcg_datasets(cfg, train_folder: str, test_folder: str | None = None) -> dict:
    t = cfg.tcg
    context = int(t["context"])
    videos = index_videos(train_folder)
    lengths = OrderedDict((v, len(f)) for v, f in videos.items())
    min_frames = context + 2 + (1 if t["backward_weight"] > 0 else 0)
    train_ranges, val_ranges = split_train_val(
        lengths, t["val_fraction"], t["val_mode"], min_frames,
        lambda v: scene_of(v, bool(t.get("scene_from_name", False))))
    if not val_ranges:
        raise ValueError(f"No normal-validation frames: training videos are too short for val_mode "
                         f"{t['val_mode']!r} with context {context}; use val_mode 'videos' or a larger val_fraction")
    halves = _halves(val_ranges, context) if t["select_split"] == "half" else None
    calib_ranges, select_ranges = halves or (val_ranges, val_ranges)

    train_ds = TCGClipDataset(train_folder, cfg, train_ranges, train=True, videos=videos, seed=cfg.seed)
    calib_ds = TCGClipDataset(train_folder, cfg, calib_ranges, train=False, videos=videos)
    select_base = TCGClipDataset(train_folder, cfg, select_ranges, train=False, videos=videos)
    out = {
        "train": train_ds,
        "calib": calib_ds,
        "select": PseudoSelectionDataset(select_base, seed=cfg.seed),
        "train_scenes": train_ds.scenes,
        "split": {"train_videos": len(train_ranges), "val_videos": len(val_ranges),
                  "train_windows": len(train_ds), "calib_windows": len(calib_ds),
                  "select_windows": len(select_base)},
    }
    if test_folder:
        test_ds = TCGClipDataset(test_folder, cfg, train=False)
        labels = load_clip_labels(test_ds.video_lengths(), context, cfg.get("labels_path"), cfg.get("gt_dir"),
                                  cfg.get("gt_mismatch", "error"))
        for (name, count), y in zip(test_ds.windows_per_video().items(), labels, strict=True):
            if count != len(y):
                raise ValueError(f"Test video '{name}': {count} windows but {len(y)} labels")
        out["test"], out["test_labels"] = test_ds, labels
    return out


__all__ = ["build_tcg_datasets"]
