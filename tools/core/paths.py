"""Filesystem helpers: directories, train/test split discovery, frame listing, run layout."""

import os

from .sorting import natural_sort_key

FRAME_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
TRAIN_CANDIDATES = ("train", os.path.join("training", "frames"), "training")
TEST_CANDIDATES = ("test", os.path.join("testing", "frames"), "testing")


def ensure_directory(path: str) -> str:
    """Create ``path`` (and parents) when missing; return it."""
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def _first_existing(root: str, candidates: tuple[str, ...], kind: str) -> str:
    for cand in candidates:
        path = os.path.join(root, cand)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(f"No {kind} folder under '{root}' (tried {list(candidates)})")


def resolve_split_folders(dataset_path: str) -> tuple[str, str]:
    """Return ``(train_folder, test_folder)`` under ``dataset_path``.

    Accepts ``train|test`` (BiSP layout) and ``training[/frames]|testing[/frames]``
    (UCSD / Avenue / ShanghaiTech release layout).
    """
    return (
        _first_existing(dataset_path, TRAIN_CANDIDATES, "train"),
        _first_existing(dataset_path, TEST_CANDIDATES, "test"),
    )


def list_frames(video_dir: str) -> list[str]:
    """Frame image paths of one video directory, in natural order."""
    names = [n for n in os.listdir(video_dir) if n.lower().endswith(FRAME_EXTENSIONS)]
    return [os.path.join(video_dir, n) for n in sorted(names, key=natural_sort_key)]


def list_videos(split_dir: str) -> list[str]:
    """Video sub-directories of a split folder, in natural order."""
    names = [n for n in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, n))]
    return [os.path.join(split_dir, n) for n in sorted(names, key=natural_sort_key)]


DEFAULT_RUN_NAME = "default"
RUN_SUBDIRS = ("models", "logs", "results", "jobs")
INDEX_NAME = "index.jsonl"


def experiments_root(exp_dir: str) -> str:
    """``exp_dir`` as an absolute path; a relative one is taken from the code checkout, not the cwd."""
    from .data_root import CODE_ROOT

    return exp_dir if os.path.isabs(exp_dir) else os.path.join(CODE_ROOT, exp_dir)


def run_directories(exp_dir: str, dataset_type: str, run_name: str = DEFAULT_RUN_NAME) -> dict[str, str]:
    """Layout of one run: everything it produces lives under one folder.

    ``<exp_dir>/<dataset_type>/<run_name>/``
      ``models/``   ``<stage>_{best,last}.pth``
      ``logs/``     one ``<task>_<timestamp>[_job<id>].log`` per invocation, plus its config snapshot
      ``results/``  per-clip scores of every evaluation
      ``jobs/``     Slurm stdout/stderr of the jobs that ran this run (``cluster/submit.sh``)

    ``root`` is the run folder and ``index`` the task index shared by every run (``<exp_dir>/index.jsonl``).
    """
    if not run_name or os.sep in run_name or "/" in run_name or run_name.startswith("."):
        raise ValueError(f"run_name must be a plain folder name, got {run_name!r}")
    base = experiments_root(exp_dir)
    root = os.path.join(base, dataset_type, run_name)
    dirs = {name: os.path.join(root, name) for name in RUN_SUBDIRS}
    dirs["root"] = root
    dirs["index"] = os.path.join(base, INDEX_NAME)
    return dirs


def stage_checkpoint(models_dir: str, stage: str, kind: str) -> str:
    """Path of a stage checkpoint: ``<models_dir>/<stage>_<kind>.pth`` (kind: ``best`` or ``last``)."""
    if kind not in ("best", "last"):
        raise ValueError(f"kind must be 'best' or 'last', got {kind!r}")
    return os.path.join(models_dir, f"{stage}_{kind}.pth")


__all__ = [
    "DEFAULT_RUN_NAME",
    "FRAME_EXTENSIONS",
    "INDEX_NAME",
    "RUN_SUBDIRS",
    "ensure_directory",
    "experiments_root",
    "list_frames",
    "list_videos",
    "resolve_split_folders",
    "run_directories",
    "stage_checkpoint",
]
