"""Dataset path resolution: frames root, train/test split folders and ground truth."""

import os

from tools.core.paths import resolve_split_folders


def resolve_dataset_paths(cfg) -> tuple[str, str]:
    """Return ``(train_folder, test_folder)`` for a config, failing early with a clear message."""
    dataset_path = cfg.get("dataset_path")
    if not dataset_path or not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Frames for '{cfg.dataset_type}' not found at dataset_path={dataset_path!r}. Place the frames there "
            f"(train|test or training|testing/frames sub-folders) or pass --dataset_path."
        )
    labels_path, gt_dir = cfg.get("labels_path"), cfg.get("gt_dir")
    if not (labels_path and os.path.isfile(labels_path)) and not (gt_dir and os.path.isdir(gt_dir)):
        raise FileNotFoundError(
            f"No ground truth for '{cfg.dataset_type}': labels_path={labels_path!r}, gt_dir={gt_dir!r}"
        )
    return resolve_split_folders(dataset_path)


__all__ = ["resolve_dataset_paths", "resolve_split_folders"]
