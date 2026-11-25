"""Frame-level ground truth aligned to the evaluation clips.

The first ``t_length`` frames of every video have no full input window and are never
scored, so a video of ``L`` frames contributes the labels of frames ``t_length .. L-1``
(1 = anomalous).

Two sources are supported:
  * ``labels_path``: one global ``.npy`` holding every test video back to back
    (UCSD Ped2, CUHK Avenue, ShanghaiTech); it must cover the whole test split;
  * ``gt_dir``: one ``<video_name>.npy`` per test video (fall_detect, harbour, tvad).
"""

import os
import warnings
from collections.abc import Mapping

import numpy as np


def load_clip_labels(
    video_lengths: Mapping[str, int],
    t_length: int,
    labels_path: str | None = None,
    gt_dir: str | None = None,
    gt_mismatch: str = "error",
) -> list[np.ndarray]:
    """Labels of the scored frames of each video, in ``video_lengths`` order.

    With per-video files, ``gt_mismatch="truncate"`` tolerates a label file longer than
    its video (keeps the first ``L`` labels, with a warning); anything else is an error.
    """
    if gt_mismatch not in ("error", "truncate"):
        raise ValueError(f"gt_mismatch must be 'error' or 'truncate', got {gt_mismatch!r}")
    clips: list[np.ndarray] = []
    if labels_path and os.path.isfile(labels_path):
        all_labels = np.load(labels_path)
        all_labels = all_labels.reshape(-1) if all_labels.ndim == 1 else all_labels[0]
        total = sum(video_lengths.values())
        if len(all_labels) != total:
            raise ValueError(f"{labels_path} holds {len(all_labels)} labels but the test videos have {total} "
                             f"frames (a global label file must cover the full test split)")
        offset = 0
        for length in video_lengths.values():
            clips.append(all_labels[offset + t_length:offset + length])
            offset += length
    elif gt_dir and os.path.isdir(gt_dir):
        for name, length in video_lengths.items():
            path = os.path.join(gt_dir, f"{name}.npy")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing ground truth for video '{name}': {path}")
            per_video = np.load(path).reshape(-1)
            if len(per_video) != length:
                if gt_mismatch == "truncate" and len(per_video) > length:
                    warnings.warn(f"Ground truth of '{name}' has {len(per_video)} labels for {length} frames; "
                                  f"keeping the first {length}", stacklevel=2)
                    per_video = per_video[:length]
                else:
                    raise ValueError(f"Ground truth of '{name}' has {len(per_video)} labels for {length} frames")
            clips.append(per_video[t_length:length])
    else:
        raise FileNotFoundError(f"No ground truth found (labels_path={labels_path!r}, gt_dir={gt_dir!r})")
    return [np.asarray(c, dtype=np.float32) for c in clips]


def load_window_labels(video_lengths, t_length, labels_path=None, gt_dir=None, gt_mismatch="error") -> np.ndarray:
    """All scored-frame labels concatenated over videos."""
    clips = load_clip_labels(video_lengths, t_length, labels_path, gt_dir, gt_mismatch)
    return np.concatenate(clips) if clips else np.zeros(0, dtype=np.float32)


__all__ = ["load_clip_labels", "load_window_labels"]
