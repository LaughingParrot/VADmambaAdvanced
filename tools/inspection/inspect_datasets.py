"""Report frames, clips and label consistency for dataset profiles.

Example::

    uv run python -m tools.inspection.inspect_datasets fall_detect harbour tvad
"""

import argparse
import os

import numpy as np

from evaluate.labels import load_clip_labels
from preprocess.config_loader import DEFAULT_CONFIG_PATH, load_dataset_config
from tools.core.paths import list_frames, list_videos, resolve_split_folders


def inspect(profile: str, config_path: str) -> None:
    cfg = load_dataset_config(profile, config_path)
    if not os.path.isdir(cfg.get("dataset_path") or ""):
        print(f"{profile}: frames missing at {cfg.get('dataset_path')!r}")
        return
    train, test = resolve_split_folders(cfg.dataset_path)
    n_train = [len(list_frames(v)) for v in list_videos(train)]
    lengths = {os.path.basename(v): len(list_frames(v)) for v in list_videos(test)}
    print(f"{profile}: train {len(n_train)} videos / {sum(n_train)} frames, test {len(lengths)} videos / "
          f"{sum(lengths.values())} frames, t_length {cfg.t_length}")
    try:
        clips = load_clip_labels(lengths, cfg.t_length, cfg.get("labels_path"), cfg.get("gt_dir"),
                                 cfg.get("gt_mismatch", "error"))
    except (OSError, ValueError) as err:
        print(f"  labels: PROBLEM - {err}")
        return
    labels = np.concatenate(clips)
    single = sum(1 for c in clips if np.unique(c).size < 2)
    print(f"  labels: {labels.size} scored frames, {int(labels.sum())} anomalous ({labels.mean():.1%}); "
          f"{single} clips with a single class")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profiles", nargs="+")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = ap.parse_args(argv)
    for profile in args.profiles:
        inspect(profile, args.config)


if __name__ == "__main__":
    main()
