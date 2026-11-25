"""Unpack the VAD benchmark archives into ``dataset/benchmark/<name>/`` and verify them.

The official downloads are not plain folders of frames:

* ``UCSD_Anomaly_Dataset.tar.gz`` holds UCSD Ped1 and Ped2 as TIFF frames, pixel masks
  (``TestXXX_gt`` folders of BMPs), the frame-level ground truth as a MATLAB list
  (``UCSDpedN.m``) and macOS metadata (``._*``, ``.DS_Store``) that must be skipped.
* ``Avenue_Dataset.zip`` holds CUHK Avenue as AVI videos (plus MATLAB volumes, not needed);
  frames are decoded from the videos.
* ``Shanghai_Tech.zip`` wraps ``shanghaitech.tar.gz`` split into parts (``.aa`` ... ``.ag``);
  the parts are streamed back to back (no merged copy on disk). Training data are AVI
  videos (decoded to frames), test data are JPEG frames with per-video frame masks.

Output (the ``training|testing/frames`` layout used by every benchmark profile)::

    <out>/<name>/training/frames/<video>/<frame>
    <out>/<name>/testing/frames/<video>/<frame>
    <out>/<name>/testing/frame_gt/<video>.npy     # 1 = anomalous frame (UCSD .m, SHT masks)
    <out>/<name>/testing/pixel_gt/<video>/...      # UCSD masks (ShanghaiTech with --pixel-masks)
    <out>/<name>/PREPARED.json                     # counts and verification summary

UCSD frames keep their original lossless TIFFs; decoded video frames are written as JPEG
(quality 95). Each benchmark is verified against ``dataset/frame_labels_<name>.npy``.

Example::

    uv run python -m tools.data.prepare_benchmarks --ucsd UCSD_Anomaly_Dataset.tar.gz \
        --avenue Avenue_Dataset.zip --shanghaitech Shanghai_Tech.zip --out dataset/benchmark
"""

import argparse
import gzip
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

from tools.core.data_root import data_output_path, data_root
from tools.core.paths import list_frames, list_videos

LABELS_DIR = os.path.join(data_root(), "dataset")  # shared data folder
EXPECTED_VIDEOS = {  # (training, testing) videos per the dataset descriptions
    "ped1": (34, 36),
    "ped2": (16, 12),
    "avenue": (16, 21),
    "shanghaitech": (330, 107),
}


# --------------------------------------------------------------------- helpers
def _is_junk(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.startswith("._") or name == ".DS_Store" or name.endswith("~") or name == "Thumbs.db"


def _write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def decode_video(video_path: str, out_dir: str, jpeg_quality: int) -> int:
    """Decode every frame of a video to ``out_dir/0000.jpg ...``; return the frame count."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Cannot open video {video_path}")
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not cv2.imwrite(os.path.join(out_dir, f"{count:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
            raise OSError(f"Failed to write frame {count} of {video_path}")
        count += 1
    cap.release()
    if count == 0:
        raise OSError(f"No frame decoded from {video_path}")
    return count


def parse_ucsd_ground_truth(matlab_text: str) -> list[list[tuple[int, int]]]:
    """``TestVideoFile{end+1}.gt_frame = [60:152, 170:180];`` lines -> 1-based inclusive ranges per video."""
    videos = []
    for body in re.findall(r"gt_frame\s*=\s*\[([^\]]*)\]", matlab_text):
        ranges = []
        for part in body.split(","):
            part = part.strip()
            if not part:
                continue
            lo, _, hi = part.partition(":")
            ranges.append((int(lo), int(hi or lo)))
        videos.append(ranges)
    return videos


class _ChainedReader(io.RawIOBase):
    """Read several zip members back to back as one stream (split ``.tar.gz`` parts)."""

    def __init__(self, archive: zipfile.ZipFile, names: list[str]) -> None:
        self.archive, self.names, self.current = archive, list(names), None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while True:
            if self.current is None:
                if not self.names:
                    return 0
                self.current = self.archive.open(self.names.pop(0))
            n = self.current.readinto(buffer)
            if n:
                return n
            self.current.close()
            self.current = None


def _target_dir(out: str, name: str, overwrite: bool) -> str | None:
    target = os.path.join(out, name)
    if os.path.isdir(target) and os.listdir(target):
        if not overwrite:
            print(f"[{name}] {target} already exists; skipping (use --overwrite to rebuild)")
            return None
        shutil.rmtree(target)
    os.makedirs(target)
    return target


# ---------------------------------------------------------------------- UCSD
def prepare_ucsd(archive: str, out: str, overwrite: bool) -> list[str]:
    targets = {n: _target_dir(out, n, overwrite) for n in ("ped1", "ped2")}
    if not any(targets.values()):
        return []
    gt_text: dict[str, str] = {}
    seen: set[str] = set()
    started = time.time()
    with gzip.open(archive, "rb") as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
        for member in tar:
            if not member.isfile() or _is_junk(member.name):
                continue
            parts = member.name.split("/")
            if len(parts) == 2 and parts[1] == "README.txt":
                data = tar.extractfile(member).read()
                for target in filter(None, targets.values()):
                    _write(os.path.join(target, "README_UCSD.txt"), data)
                continue
            match = re.fullmatch(r"UCSDped([12])", parts[1]) if len(parts) > 2 else None
            if not match or not targets[f"ped{match.group(1)}"]:
                continue
            target = targets[f"ped{match.group(1)}"]
            if len(parts) == 4 and parts[3].endswith(".m"):
                gt_text[f"ped{match.group(1)}"] = tar.extractfile(member).read().decode("latin-1")
                continue
            if len(parts) != 5:
                continue
            split, video, frame = parts[2], parts[3], parts[4]
            if split == "Train" and frame.lower().endswith(".tif"):
                dest = os.path.join(target, "training", "frames", video, frame)
            elif split == "Test" and video.endswith("_gt") and frame.lower().endswith(".bmp"):
                dest = os.path.join(target, "testing", "pixel_gt", video[:-3], frame)
            elif split == "Test" and frame.lower().endswith(".tif"):
                dest = os.path.join(target, "testing", "frames", video, frame)
            else:
                continue
            _write(dest, tar.extractfile(member).read())
            seen.add(f"ped{match.group(1)}")

    for name, target in targets.items():
        if target and name not in seen:  # this variant is not in the archive
            shutil.rmtree(target)
            targets[name] = None
        if not targets[name]:
            continue
        if name not in gt_text:
            raise ValueError(f"Ground-truth list UCSD{name}.m not found in {archive}")
        videos = list_videos(os.path.join(target, "testing", "frames"))
        ranges = parse_ucsd_ground_truth(gt_text[name])
        if len(ranges) != len(videos):
            raise ValueError(f"{name}: {len(ranges)} ground-truth entries for {len(videos)} test videos")
        os.makedirs(os.path.join(target, "testing", "frame_gt"), exist_ok=True)
        for video, video_ranges in zip(videos, ranges, strict=True):
            labels = np.zeros(len(list_frames(video)), dtype=np.int8)
            for lo, hi in video_ranges:
                labels[lo - 1:hi] = 1
            np.save(os.path.join(target, "testing", "frame_gt", os.path.basename(video) + ".npy"), labels)
    print(f"[ucsd] unpacked in {time.time() - started:.0f}s")
    return [n for n, t in targets.items() if t]


# -------------------------------------------------------------------- Avenue
def prepare_avenue(archive: str, out: str, overwrite: bool, workers: int, quality: int) -> list[str]:
    target = _target_dir(out, "avenue", overwrite)
    if not target:
        return []
    started = time.time()
    splits = {"training_videos": "training", "testing_videos": "testing"}
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=out) as tmp, \
            ThreadPoolExecutor(workers) as pool:
        jobs = []
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if len(parts) != 3 or parts[1] not in splits or not parts[2].lower().endswith(".avi") or _is_junk(name):
                continue
            video_path = z.extract(name, tmp)
            video = os.path.splitext(parts[2])[0]
            dest = os.path.join(target, splits[parts[1]], "frames", video)
            jobs.append(pool.submit(decode_video, video_path, dest, quality))
        for job in jobs:
            job.result()
    print(f"[avenue] decoded in {time.time() - started:.0f}s")
    return ["avenue"]


# -------------------------------------------------------------- ShanghaiTech
def prepare_shanghaitech(archive: str, out: str, overwrite: bool, workers: int, quality: int,
                         pixel_masks: bool) -> list[str]:
    target = _target_dir(out, "shanghaitech", overwrite)
    if not target:
        return []
    started = time.time()
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=out) as tmp, \
            ThreadPoolExecutor(workers) as pool:
        parts = sorted(n for n in z.namelist() if re.search(r"\.tar\.gz\.[a-z]{2}$", n))
        if not parts:
            raise ValueError(f"No split tar.gz parts found in {archive}")
        print(f"[shanghaitech] streaming {len(parts)} parts: {[p.rsplit('/', 1)[-1] for p in parts]}")
        # gzip.GzipFile decompresses with bounded buffers; tarfile's own "r|gz" stream re-copies its
        # buffer on every read, which is quadratic on the highly compressible pixel masks.
        stream = gzip.GzipFile(fileobj=io.BufferedReader(_ChainedReader(z, parts), 1 << 22))
        pending: list[Future] = []
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                if not member.isfile() or _is_junk(member.name):
                    continue
                path = member.name.split("/")
                if "training" in path and path[-1].lower().endswith(".avi"):
                    video = os.path.splitext(path[-1])[0]
                    video_path = os.path.join(tmp, path[-1])
                    _write(video_path, tar.extractfile(member).read())
                    pending.append(pool.submit(_decode_and_remove, video_path,
                                               os.path.join(target, "training", "frames", video), quality))
                    if len(pending) >= 4 * workers:  # bound temporary disk use
                        pending.pop(0).result()
                elif "testing" in path and "frames" in path and path[-1].lower().endswith(".jpg"):
                    dest = os.path.join(target, "testing", "frames", path[-2], path[-1])
                    _write(dest, tar.extractfile(member).read())
                elif "test_frame_mask" in path and path[-1].endswith(".npy"):
                    _write(os.path.join(target, "testing", "frame_gt", path[-1]), tar.extractfile(member).read())
                elif pixel_masks and "test_pixel_mask" in path and path[-1].endswith(".npy"):
                    _write(os.path.join(target, "testing", "pixel_gt", path[-1]), tar.extractfile(member).read())
        for job in pending:
            job.result()
    print(f"[shanghaitech] unpacked in {time.time() - started:.0f}s")
    return ["shanghaitech"]


def _decode_and_remove(video_path: str, dest: str, quality: int) -> int:
    try:
        return decode_video(video_path, dest, quality)
    finally:
        os.remove(video_path)


# -------------------------------------------------------------- verification
def verify(out: str, name: str, labels_dir: str = LABELS_DIR) -> dict:
    """Counts per split and consistency with the global label file and per-video ground truth."""
    root = os.path.join(out, name)
    report: dict = {"name": name, "problems": []}
    for split in ("training", "testing"):
        videos = list_videos(os.path.join(root, split, "frames"))
        lengths = [len(list_frames(v)) for v in videos]
        report[split] = {"videos": len(videos), "frames": int(sum(lengths)),
                         "empty_videos": [os.path.basename(v) for v, n in zip(videos, lengths, strict=True) if n == 0]}
        if report[split]["empty_videos"]:
            report["problems"].append(f"{split}: empty videos {report[split]['empty_videos']}")
    expected_train, expected_test = EXPECTED_VIDEOS[name]
    if (report["training"]["videos"], report["testing"]["videos"]) != (expected_train, expected_test):
        report["problems"].append(f"expected {expected_train}/{expected_test} train/test videos")

    test_videos = list_videos(os.path.join(root, "testing", "frames"))
    lengths = [len(list_frames(v)) for v in test_videos]
    label_file = os.path.join(labels_dir, f"frame_labels_{name}.npy")
    if os.path.isfile(label_file):
        labels = np.load(label_file).reshape(-1)
        report["global_labels"] = {"file": label_file, "length": int(labels.size), "anomalous": int(labels.sum())}
        if labels.size != sum(lengths):
            report["problems"].append(f"{label_file} has {labels.size} labels for {sum(lengths)} test frames")
        gt_dir = os.path.join(root, "testing", "frame_gt")
        if os.path.isdir(gt_dir) and labels.size == sum(lengths):
            mismatched, offset = [], 0
            for video, n in zip(test_videos, lengths, strict=True):
                per_video = np.load(os.path.join(gt_dir, os.path.basename(video) + ".npy")).reshape(-1)
                expected = labels[offset:offset + n].astype(int)
                if per_video.size != n or not np.array_equal(per_video.astype(int), expected):
                    mismatched.append(os.path.basename(video))
                offset += n
            report["per_video_gt_matches_global"] = not mismatched
            if mismatched:
                report["problems"].append(f"per-video ground truth differs from {label_file} for {mismatched}")
    report["ok"] = not report["problems"]
    with open(os.path.join(root, "PREPARED.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ucsd", help="UCSD_Anomaly_Dataset.tar.gz (Ped1 + Ped2)")
    ap.add_argument("--avenue", help="Avenue_Dataset.zip")
    ap.add_argument("--shanghaitech", help="Shanghai_Tech.zip (split shanghaitech.tar.gz parts)")
    ap.add_argument("--out", default=os.path.join("dataset", "benchmark"))
    ap.add_argument("--workers", type=int, default=4, help="parallel video decoders")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--pixel-masks", action="store_true", help="also unpack ShanghaiTech pixel masks (large)")
    ap.add_argument("--overwrite", action="store_true", help="rebuild benchmarks that already exist")
    ap.add_argument("--verify-only", nargs="*", default=None, help="only verify these prepared benchmarks")
    args = ap.parse_args(argv)
    args.out = data_output_path(args.out)  # relative -> the shared data folder
    os.makedirs(args.out, exist_ok=True)

    prepared = list(args.verify_only or [])
    if args.verify_only is None:
        if args.ucsd:
            prepared += prepare_ucsd(args.ucsd, args.out, args.overwrite)
        if args.avenue:
            prepared += prepare_avenue(args.avenue, args.out, args.overwrite, args.workers, args.jpeg_quality)
        if args.shanghaitech:
            prepared += prepare_shanghaitech(args.shanghaitech, args.out, args.overwrite, args.workers,
                                             args.jpeg_quality, args.pixel_masks)
    for name in prepared:
        r = verify(args.out, name)
        status = "OK" if r["ok"] else "PROBLEMS: " + "; ".join(r["problems"])
        print(f"[{name}] train {r['training']['videos']} videos / {r['training']['frames']} frames, "
              f"test {r['testing']['videos']} videos / {r['testing']['frames']} frames -> {status}")


if __name__ == "__main__":
    main()
