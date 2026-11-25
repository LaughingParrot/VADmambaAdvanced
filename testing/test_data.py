"""Data pipeline: frame discovery, clip datasets, VRAM cache, path resolution and labels."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import cv2
import numpy as np
import torch

from evaluate.labels import load_clip_labels, load_window_labels
from preprocess.dataset import VideoClipDataset, load_frame_uint8
from preprocess.resolver import resolve_dataset_paths
from preprocess.sharding import VRAMBatchLoader, VRAMShardedDataset
from tools.core.data_root import resolve_data_path
from testing.helpers import PROJECT_ROOT, make_videos, tiny_cfg
from tools.core.paths import list_frames, resolve_split_folders
from tools.core.sorting import natural_sort_key

# Test-video lengths of the benchmark releases (from the reference evaluation code)
BENCHMARK_FRAMES = {
    "ped2": [180, 180, 150, 180, 150, 180, 180, 180, 120, 150, 180, 180],
    "avenue": [1439, 1211, 923, 947, 1007, 1283, 605, 36, 1175, 841, 472, 1271, 549, 507, 1001, 740, 426, 294,
               248, 273, 76],
}


def reference_frame(path: str, size: int) -> torch.Tensor:
    """Reference preprocessing: OpenCV BGR read, resize, ``/127.5 - 1``, CHW."""
    image = cv2.resize(cv2.imread(path), (size, size)).astype(np.float32)
    return torch.from_numpy(image / 127.5 - 1.0).permute(2, 0, 1)


class TestFramesAndClips(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_natural_sort(self):
        names = ["frame_10.jpg", "frame_2.jpg", "Frame_1.jpg", "frame_100.jpg"]
        self.assertEqual(sorted(names, key=natural_sort_key),
                         ["Frame_1.jpg", "frame_2.jpg", "frame_10.jpg", "frame_100.jpg"])

    def test_list_frames_filters_and_orders(self):
        for n in ("10.jpg", "2.png", "1.tif", "notes.txt", "x.npy"):
            open(os.path.join(self.root, n), "wb").close()
        self.assertEqual([os.path.basename(p) for p in list_frames(self.root)], ["1.tif", "2.png", "10.jpg"])

    def test_clip_windows_shape_and_values(self):
        make_videos(self.root, {"v1": 8, "v2": 6}, size=16)
        ds = VideoClipDataset(self.root, 32, 32, time_step=3)
        self.assertEqual(len(ds), (8 - 3) + (6 - 3))
        self.assertEqual(dict(ds.windows_per_video()), {"v1": 5, "v2": 3})
        clip = ds[0]
        self.assertEqual(tuple(clip.shape), (3 * 4, 32, 32))
        self.assertEqual(clip.dtype, torch.float32)
        self.assertTrue(torch.equal(clip[:3], reference_frame(os.path.join(self.root, "v1", "frame_1.jpg"), 32)))
        last = ds[len(ds) - 1]  # last clip of v2 ends with its last frame
        self.assertTrue(torch.equal(last[-3:], reference_frame(os.path.join(self.root, "v2", "frame_6.jpg"), 32)))

    def test_natural_order_of_frames_and_videos(self):
        make_videos(self.root, {"v10": 12, "v2": 4})
        ds = VideoClipDataset(self.root, 16, 16, 2)
        self.assertEqual(list(ds.videos), ["v2", "v10"])
        self.assertEqual([os.path.basename(p) for p in ds.videos["v10"]], [f"frame_{i}.jpg" for i in range(1, 13)])

    def test_short_videos_yield_no_clips(self):
        make_videos(self.root, {"short": 3, "ok": 6})
        ds = VideoClipDataset(self.root, 16, 16, time_step=3)
        self.assertEqual(dict(ds.windows_per_video()), {"short": 0, "ok": 3})

    def test_empty_folder_and_corrupt_frame(self):
        with self.assertRaises(FileNotFoundError):
            VideoClipDataset(self.root, 16, 16, 2)
        bad = os.path.join(self.root, "bad.jpg")
        with open(bad, "wb") as f:
            f.write(b"not an image")
        with self.assertRaises(OSError):
            load_frame_uint8(bad, 16, 16)

    def test_split_resolution(self):
        layouts = (("train", "test"), (os.path.join("training", "frames"), os.path.join("testing", "frames")))
        for train, test in layouts:
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(os.path.join(d, train))
                os.makedirs(os.path.join(d, test))
                self.assertEqual(resolve_split_folders(d), (os.path.join(d, train), os.path.join(d, test)))
        with self.assertRaises(FileNotFoundError):
            resolve_split_folders(self.root)

    def test_resolve_dataset_paths_reports_missing_data(self):
        with self.assertRaises(FileNotFoundError):
            resolve_dataset_paths(tiny_cfg(dataset_path=os.path.join(self.root, "absent")))
        os.makedirs(os.path.join(self.root, "frames", "train"))
        os.makedirs(os.path.join(self.root, "frames", "test"))
        with self.assertRaises(FileNotFoundError):  # frames exist, ground truth does not
            resolve_dataset_paths(tiny_cfg(dataset_path=os.path.join(self.root, "frames")))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the VRAM cache")
class TestVRAMCache(unittest.TestCase):
    def test_cache_matches_disk_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            make_videos(d, {"a": 9, "b": 7}, size=24)
            disk = VideoClipDataset(d, 32, 32, time_step=3)
            cache = VRAMShardedDataset(d, 32, 32, time_step=3, device=torch.device("cuda"))
            self.assertEqual(len(cache), len(disk))
            self.assertEqual(cache.num_frames, 16)
            # the cached uint8 frames are bit-exact copies of the decoded frames
            for path, idx in ((p, i) for i in range(len(disk)) for p in disk.clip_paths(i)[:1]):
                frame = torch.from_numpy(load_frame_uint8(path, 32, 32)).permute(2, 0, 1)
                self.assertTrue(torch.equal(cache.buffer[cache.clip_index[idx, 0]].cpu(), frame), path)
            # float conversion on the GPU (x * (1/127.5)) may differ from the CPU by 1 ulp
            batch = cache.gather(torch.arange(len(disk), device="cuda")).cpu()
            for i in range(len(disk)):
                torch.testing.assert_close(batch[i], disk[i], rtol=0, atol=2.5e-7)
            loader = VRAMBatchLoader(cache, batch_size=4, shuffle=True, drop_last=True)
            self.assertEqual(len(loader), len(disk) // 4)
            self.assertEqual({tuple(b.shape) for b in loader}, {(4, 12, 32, 32)})

    def test_cache_refuses_when_memory_is_short(self):
        with tempfile.TemporaryDirectory() as d:
            make_videos(d, {"a": 6})
            with self.assertRaises(MemoryError):
                VRAMShardedDataset(d, 32, 32, 3, torch.device("cuda"), safety_margin=1e-12)


class TestLabels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_global_labels_drop_first_t_frames_of_each_video(self):
        path = os.path.join(self.tmp.name, "labels.npy")
        np.save(path, np.arange(10)[None])  # video a: frames 0..5, video b: 6..9 (2-D like the release files)
        clips = load_clip_labels({"a": 6, "b": 4}, t_length=2, labels_path=path)
        self.assertEqual([c.tolist() for c in clips], [[2, 3, 4, 5], [8, 9]])
        self.assertEqual(load_window_labels({"a": 6, "b": 4}, 2, labels_path=path).tolist(), [2, 3, 4, 5, 8, 9])

    def test_global_labels_must_cover_split(self):
        path = os.path.join(self.tmp.name, "labels.npy")
        np.save(path, np.zeros(9))
        with self.assertRaises(ValueError):
            load_clip_labels({"a": 6, "b": 4}, t_length=2, labels_path=path)

    def test_per_video_labels_and_mismatch_policy(self):
        d = self.tmp.name
        np.save(os.path.join(d, "a.npy"), np.array([0, 0, 1, 1, 0]))
        np.save(os.path.join(d, "b.npy"), np.arange(8))
        self.assertEqual(load_clip_labels({"a": 5}, 1, gt_dir=d)[0].tolist(), [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            load_clip_labels({"b": 5}, 1, gt_dir=d)
        with self.assertWarns(UserWarning):
            truncated = load_clip_labels({"b": 5}, 1, gt_dir=d, gt_mismatch="truncate")
        self.assertEqual(truncated[0].tolist(), [1, 2, 3, 4])
        with self.assertRaises(ValueError):  # shorter label files are never accepted
            load_clip_labels({"a": 9}, 1, gt_dir=d, gt_mismatch="truncate")
        with self.assertRaises(FileNotFoundError):
            load_clip_labels({"zzz": 5}, 1, gt_dir=d)
        with self.assertRaises(FileNotFoundError):
            load_clip_labels({"a": 5}, 1)

    def test_benchmark_label_files(self):
        for name, lengths in BENCHMARK_FRAMES.items():
            path = resolve_data_path(os.path.join("dataset", f"frame_labels_{name}.npy"))
            if not os.path.isfile(path):
                self.skipTest(f"{path} is not in the shared data folder")
            labels = np.load(path).reshape(-1)
            self.assertEqual(labels.size, sum(lengths), name)
            self.assertTrue(set(np.unique(labels).tolist()) <= {0, 1}, name)
            clips = load_clip_labels(dict(enumerate(lengths)), 16, labels_path=path)
            self.assertEqual([len(c) for c in clips], [max(n - 16, 0) for n in lengths])


if __name__ == "__main__":
    unittest.main(verbosity=2)
