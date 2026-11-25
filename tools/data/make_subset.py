"""Build a tiny copy of a per-video-labelled dataset for smoke tests.

Copies the first ``--frames`` frames of ``--train-videos`` training videos and, from
``--test-videos`` test videos, a ``--frames`` window whose scored part (after the first
``--t-length`` frames) contains both normal and anomalous frames when possible.

Example::

    uv run python -m tools.data.make_subset --source dataset/tvad --gt-subdir gt_framelevel \
        --out dataset/tvad_smoke --train-videos 2 --test-videos 3 --frames 40 --t-length 16
"""

import argparse
import os
import shutil

import numpy as np

from tools.core.paths import list_frames, list_videos


def pick_window(labels: np.ndarray, length: int, t_length: int) -> int:
    """Start of the ``length``-frame window whose scored frames are closest to a 50/50 class balance."""
    best_start, best_minority = 0, -1
    for start in range(0, max(len(labels) - length, 0) + 1):
        scored = labels[start + t_length:start + length]
        minority = min(int(scored.sum()), int(scored.size - scored.sum()))
        if minority > best_minority:
            best_start, best_minority = start, minority
    return best_start


def copy_frames(paths: list[str], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        shutil.copy2(p, os.path.join(out_dir, os.path.basename(p)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="dataset root holding frames/{train,test} and the gt folder")
    ap.add_argument("--frames-subdir", default="frames")
    ap.add_argument("--gt-subdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-videos", type=int, default=2)
    ap.add_argument("--test-videos", type=int, default=3)
    ap.add_argument("--frames", type=int, default=40, help="frames per video (must exceed --t-length)")
    ap.add_argument("--t-length", type=int, default=16)
    args = ap.parse_args(argv)
    if args.frames <= args.t_length:
        raise SystemExit("--frames must be larger than --t-length")
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; remove it first")

    frames_root = os.path.join(args.source, args.frames_subdir)
    for video in list_videos(os.path.join(frames_root, "train"))[:args.train_videos]:
        copy_frames(list_frames(video)[:args.frames],
                    os.path.join(args.out, "frames", "train", os.path.basename(video)))

    gt_out = os.path.join(args.out, "gt")
    os.makedirs(gt_out, exist_ok=True)
    chosen = 0
    for video in list_videos(os.path.join(frames_root, "test")):
        if chosen == args.test_videos:
            break
        name = os.path.basename(video)
        frames = list_frames(video)
        labels = np.load(os.path.join(args.source, args.gt_subdir, f"{name}.npy")).reshape(-1)[:len(frames)]
        start = pick_window(labels, args.frames, args.t_length)
        window = labels[start:start + args.frames]
        scored = window[args.t_length:]
        if not (0 < scored.sum() < scored.size):
            continue  # keep only test clips with both classes
        copy_frames(frames[start:start + args.frames], os.path.join(args.out, "frames", "test", name))
        np.save(os.path.join(gt_out, f"{name}.npy"), window)
        print(f"test {name}: frames {start}..{start + args.frames - 1}, anomalous scored frames "
              f"{int(scored.sum())}/{scored.size}")
        chosen += 1
    print(f"Subset written to {args.out}")


if __name__ == "__main__":
    main()
