"""Extract H.264 codec motion vectors of every frame (extension B3), luma only.

The frames of each video are converted to grey (BT.601 luma), resized to the model resolution
and encoded **once** with fixed settings chosen so the vectors are causal and comparable between
training and test:

* ``libx264``, ``preset`` fixed, constant quantiser ``qp`` (a varying bit budget would change the
  encoder's motion choices);
* ``bf=0`` -- no B-frames (they reference *future* frames);
* ``ref=1`` -- every P-frame predicts from the previous frame only, so all vectors span one frame;
* ``keyint`` = the video length and ``scenecut=0`` -- a single I-frame (I-frames carry no vectors);
* ``merange`` >= the largest displacement of interest (fast anomalies must not be clipped).

The decoder exports the vectors (``flags2=+export_mvs``). They are rasterised onto an 8x8-pixel
grid and saved per video as ``(N, 3, H/8, W/8)`` float16: ``dx, dy`` (pixels, motion from frame
``i-1`` to ``i``) and ``valid`` (1 where an inter-coded block covered the cell; intra blocks and the
first frame are 0). The settings are written next to the arrays in ``settings.json``.

Example::

    uv sync --extra motion
    uv run python -m tools.data.extract_motion_vectors --dataset_type ped2 --out dataset/benchmark/ped2/motion_vectors
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from preprocess.config_loader import DEFAULT_CONFIG_PATH, load_dataset_config  # noqa: E402
from preprocess.dataset import index_videos, load_frame_uint8  # noqa: E402
from preprocess.resolver import resolve_dataset_paths  # noqa: E402
from tools.core.data_root import data_output_path  # noqa: E402

DEFAULT_SETTINGS = {"codec": "libx264", "preset": "medium", "qp": 20, "bf": 0, "ref": 1, "merange": 32,
                    "me": "hex", "pix_fmt": "yuv420p", "grid": 8}


def encode_and_decode(frames: list[np.ndarray], settings: dict) -> list[np.ndarray]:
    """Encode grey ``uint8 (H, W)`` frames; return per-frame motion arrays ``(3, H/g, W/g)``."""
    import av

    h, w = frames[0].shape
    g = settings["grid"]
    buf = io.BytesIO()
    out = av.open(buf, "w", format="h264")
    stream = out.add_stream(settings["codec"], rate=25)
    stream.width, stream.height, stream.pix_fmt = w, h, settings["pix_fmt"]
    x264 = (f"bframes={settings['bf']}:ref={settings['ref']}:keyint={len(frames) + 1}:min-keyint={len(frames) + 1}"
            f":scenecut=0:merange={settings['merange']}:me={settings['me']}:qp={settings['qp']}")
    stream.options = {"preset": settings["preset"], "x264-params": x264}
    for img in frames:
        yuv = np.full((h * 3 // 2, w), 128, dtype=np.uint8)  # neutral chroma: grey video
        yuv[:h] = img
        for packet in stream.encode(av.VideoFrame.from_ndarray(yuv, format="yuv420p")):
            out.mux(packet)
    for packet in stream.encode():
        out.mux(packet)
    out.close()

    buf.seek(0)
    container = av.open(buf, "r", format="h264")
    vstream = container.streams.video[0]
    vstream.codec_context.options = {"flags2": "+export_mvs"}
    result = []
    for frame in container.decode(vstream):
        field = np.zeros((3, h // g, w // g), dtype=np.float32)
        side = None
        try:
            side = frame.side_data.get("MOTION_VECTORS")
        except (AttributeError, KeyError, TypeError):
            side = None
        if side is not None:
            mvs = side.to_ndarray()
            for mv in mvs:
                if mv["source"] >= 0:  # forward prediction from a past frame only
                    continue
                scale = float(mv["motion_scale"]) or 1.0
                dx, dy = -mv["motion_x"] / scale, -mv["motion_y"] / scale  # displacement past -> current
                bw, bh = int(mv["w"]), int(mv["h"])
                x0 = max(0, (int(mv["dst_x"]) - bw // 2) // g)
                y0 = max(0, (int(mv["dst_y"]) - bh // 2) // g)
                x1 = min(w // g, x0 + max(1, bw // g))
                y1 = min(h // g, y0 + max(1, bh // g))
                field[0, y0:y1, x0:x1] = dx
                field[1, y0:y1, x0:x1] = dy
                field[2, y0:y1, x0:x1] = 1
        result.append(field)
    container.close()
    if len(result) != len(frames):
        raise RuntimeError(f"Decoded {len(result)} frames for {len(frames)} encoded")
    return result


def extract_split(split_folder: str, out_dir: str, height: int, width: int, settings: dict) -> int:
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for video, paths in index_videos(split_folder).items():
        target = os.path.join(out_dir, f"{video}.npy")
        if os.path.isfile(target):
            continue
        grey = []
        for p in paths:
            bgr = load_frame_uint8(p, height, width).astype(np.float32)
            grey.append(np.clip(0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2], 0, 255)
                        .astype(np.uint8))
        np.save(target, np.stack(encode_and_decode(grey, settings)).astype(np.float16))
        n += 1
        print(f"  {video}: {len(paths)} frames", flush=True)
    return n


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset_type", required=True)
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p.add_argument("--out", required=True, help="output folder; receives <split>/<video>.npy and settings.json")
    p.add_argument("--qp", type=int, default=DEFAULT_SETTINGS["qp"])
    p.add_argument("--merange", type=int, default=DEFAULT_SETTINGS["merange"])
    p.add_argument("--preset", default=DEFAULT_SETTINGS["preset"])
    args = p.parse_args(argv)
    args.out = data_output_path(args.out)  # relative -> the shared data folder
    cfg = load_dataset_config(args.dataset_type, args.config)
    settings = {**DEFAULT_SETTINGS, "qp": args.qp, "merange": args.merange, "preset": args.preset,
                "height": cfg.h, "width": cfg.w}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    for folder in resolve_dataset_paths(cfg):
        split = os.path.basename(os.path.normpath(folder))
        print(f"{split}: {folder}", flush=True)
        extract_split(folder, os.path.join(args.out, split), cfg.h, cfg.w, settings)
    print(f"Motion vectors written to {args.out}; set tcg.motion_vector_dir to this folder", flush=True)


if __name__ == "__main__":
    main()
