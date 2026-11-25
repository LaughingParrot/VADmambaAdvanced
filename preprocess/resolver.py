"""Locate the train/test frame folders of a dataset."""

import os

TRAIN_CANDIDATES = ("train", os.path.join("training", "frames"), "training")
TEST_CANDIDATES = ("test", os.path.join("testing", "frames"), "testing")


def _first_existing(root: str, candidates: tuple[str, ...], kind: str) -> str:
    for cand in candidates:
        path = os.path.join(root, cand)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(f"No {kind} folder under '{root}' (tried {list(candidates)})")


def resolve_split_folders(dataset_path: str) -> tuple[str, str]:
    """Return ``(train_folder, test_folder)`` under ``dataset_path``.

    Supports ``train|test`` as well as the benchmark layout
    ``training[/frames]|testing[/frames]``.
    """
    return (
        _first_existing(dataset_path, TRAIN_CANDIDATES, "train"),
        _first_existing(dataset_path, TEST_CANDIDATES, "test"),
    )
