"""Frame-level ground-truth loading, aligned to the evaluation windows."""

import os
import warnings

import numpy as np


def load_window_labels(
    video_lengths: dict[str, int],
    t_length: int,
    labels_path: str | None = None,
    gt_dir: str | None = None,
    gt_mismatch: str = "error",
) -> np.ndarray:
    """Concatenate per-video labels, dropping the first ``t_length`` frames of each video.

    Those frames have no full input window, so a video of length ``L`` yields
    ``L - t_length`` labels (1 = anomalous).

    Two sources are supported, tried in this order:
      * ``labels_path``: one global ``.npy`` holding all test videos back to back;
      * ``gt_dir``: one ``<video_name>.npy`` per video. When a video's label count differs
        from its frame count, ``gt_mismatch="error"`` (default) raises, while ``"truncate"``
        keeps the first ``length`` labels and warns (a shorter file still raises).
    """
    labels: list[np.ndarray] = []
    if labels_path and os.path.exists(labels_path):
        global_labels = np.load(labels_path)
        global_labels = global_labels.reshape(-1) if global_labels.ndim == 1 else global_labels[0]
        offset = 0
        for length in video_lengths.values():
            labels.append(global_labels[t_length + offset : length + offset])
            offset += length
    elif gt_dir and os.path.isdir(gt_dir):
        for name, length in video_lengths.items():
            path = os.path.join(gt_dir, f"{name}.npy")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing ground truth for video '{name}': {path}")
            per_video = np.load(path).reshape(-1)
            if len(per_video) != length:
                if gt_mismatch == "truncate" and len(per_video) > length:
                    warnings.warn(f"Ground truth of '{name}' has {len(per_video)} labels for {length} frames; "
                                  f"truncating to the first {length}")
                    per_video = per_video[:length]
                else:
                    raise ValueError(f"Ground truth of '{name}' has {len(per_video)} labels for {length} frames")
            labels.append(per_video[t_length:length])
    else:
        raise FileNotFoundError(f"No ground truth found (labels_path={labels_path}, gt_dir={gt_dir})")
    return np.concatenate(labels).astype(np.float32)
