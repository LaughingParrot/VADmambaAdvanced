"""Object boxes of the *training* frames for loss weighting (extension D9, training only).

A COCO-pretrained detector from torchvision (Faster R-CNN, MobileNetV3-Large FPN) runs once,
offline, over the training split; nothing here is used at test time. Boxes of people and
vehicles above a score threshold are saved per video as ``<out>/<split>/<video>.npz`` with one
``(n, 4)`` array of normalised ``x0, y0, x1, y1`` per frame index (key = frame index).

Set ``tcg.object_boxes_dir`` to ``<out>`` and ``tcg.object_weight`` > 1 to use them.

Example::

    uv run python -m tools.data.detect_objects --dataset_type avenue --out dataset/benchmark/avenue/objects
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from preprocess.config_loader import DEFAULT_CONFIG_PATH, load_dataset_config  # noqa: E402
from preprocess.dataset import index_videos, load_frame_uint8  # noqa: E402
from preprocess.resolver import resolve_dataset_paths  # noqa: E402
from tools.core.data_root import data_output_path  # noqa: E402

COCO_KEEP = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


@torch.no_grad()
def detect_split(folder: str, out_dir: str, height: int, width: int, device, score: float, batch: int) -> None:
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1)
    model = model.to(device).eval()
    os.makedirs(out_dir, exist_ok=True)
    for video, paths in index_videos(folder).items():
        target = os.path.join(out_dir, f"{video}.npz")
        if os.path.isfile(target):
            continue
        boxes: dict[str, np.ndarray] = {}
        for start in range(0, len(paths), batch):
            imgs = [torch.from_numpy(load_frame_uint8(p, height, width)[..., ::-1].copy()).permute(2, 0, 1)
                    .float().div(255).to(device) for p in paths[start:start + batch]]
            for k, det in enumerate(model(imgs)):
                keep = (det["scores"] >= score) & torch.isin(det["labels"],
                                                             torch.tensor(list(COCO_KEEP), device=device))
                b = det["boxes"][keep].cpu().numpy()
                b[:, [0, 2]] /= width
                b[:, [1, 3]] /= height
                boxes[str(start + k)] = b.astype(np.float32)
        np.savez_compressed(target, **boxes)
        print(f"  {video}: {len(paths)} frames, {sum(len(v) for v in boxes.values())} boxes", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset_type", required=True)
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p.add_argument("--out", required=True)
    p.add_argument("--score", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args(argv)
    args.out = data_output_path(args.out)  # relative -> the shared data folder
    cfg = load_dataset_config(args.dataset_type, args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_folder, _ = resolve_dataset_paths(cfg)
    split = os.path.basename(os.path.normpath(train_folder))
    detect_split(train_folder, os.path.join(args.out, split), cfg.h, cfg.w, device, args.score, args.batch)
    print(f"Boxes written to {args.out}; set tcg.object_boxes_dir to it and tcg.object_weight > 1", flush=True)


if __name__ == "__main__":
    main()
