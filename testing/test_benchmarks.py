"""Benchmark preparation: UCSD ground-truth parsing and unpacking of synthetic official-format archives."""

import io
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import cv2
import numpy as np

from tools.data.prepare_benchmarks import (
    _is_junk,
    parse_ucsd_ground_truth,
    prepare_shanghaitech,
    prepare_ucsd,
    verify,
)


def _png(seed: int, size: int = 32, ext: str = ".jpg") -> bytes:
    frame = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    return cv2.imencode(ext, frame)[1].tobytes()


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


class TestHelpers(unittest.TestCase):
    def test_parse_ucsd_ground_truth(self):
        text = ("TestVideoFile = {};\nTestVideoFile{end+1}.gt_frame = [60:152];\n"
                "TestVideoFile{end+1}.gt_frame = [5:90, 140:200];\nTestVideoFile{end+1}.gt_frame = [7];\n")
        self.assertEqual(parse_ucsd_ground_truth(text), [[(60, 152)], [(5, 90), (140, 200)], [(7, 7)]])

    def test_junk_files(self):
        for name in ("a/._001.tif", "a/.DS_Store", "README.txt~", "x/Thumbs.db"):
            self.assertTrue(_is_junk(name), name)
        self.assertFalse(_is_junk("UCSDped2/Test/Test001/001.tif"))


class TestUnpacking(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "benchmark")
        os.makedirs(self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ucsd_layout_labels_and_junk(self):
        archive = os.path.join(self.tmp.name, "UCSD_Anomaly_Dataset.tar.gz")
        root = "UCSD_Anomaly_Dataset.v1p2/UCSDped2"
        with tarfile.open(archive, "w:gz") as tar:
            _add(tar, "UCSD_Anomaly_Dataset.v1p2/README.txt", b"readme")
            for i in range(1, 5):
                _add(tar, f"{root}/Train/Train001/{i:03d}.tif", _png(i, ext=".tif"))
                _add(tar, f"{root}/Test/Test001/{i:03d}.tif", _png(10 + i, ext=".tif"))
                _add(tar, f"{root}/Test/Test001_gt/{i:03d}.bmp", _png(20 + i, ext=".bmp"))
            _add(tar, f"{root}/Test/Test001/._001.tif", b"mac metadata")
            _add(tar, f"{root}/.DS_Store", b"x")
            _add(tar, f"{root}/Test/UCSDped2.m", b"TestVideoFile = {};\nTestVideoFile{end+1}.gt_frame = [2:3];\n")
        self.assertEqual(prepare_ucsd(archive, self.out, overwrite=False), ["ped2"])  # ped1 absent: skipped
        ped2 = os.path.join(self.out, "ped2")
        self.assertFalse(os.path.exists(os.path.join(self.out, "ped1")))
        self.assertEqual(sorted(os.listdir(os.path.join(ped2, "testing", "frames", "Test001"))),
                         ["001.tif", "002.tif", "003.tif", "004.tif"])
        self.assertEqual(len(os.listdir(os.path.join(ped2, "testing", "pixel_gt", "Test001"))), 4)
        np.testing.assert_array_equal(np.load(os.path.join(ped2, "testing", "frame_gt", "Test001.npy")),
                                      [0, 1, 1, 0])
        labels_dir = os.path.join(self.tmp.name, "labels")
        os.makedirs(labels_dir)
        np.save(os.path.join(labels_dir, "frame_labels_ped2.npy"), np.array([[0, 1, 1, 0]]))
        report = verify(self.out, "ped2", labels_dir)
        self.assertTrue(report["per_video_gt_matches_global"])
        self.assertEqual(report["testing"]["frames"], 4)

    def test_shanghaitech_split_archive(self):
        staging = os.path.join(self.tmp.name, "staging")
        os.makedirs(staging)
        video = os.path.join(staging, "01_001.avi")
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
        for i in range(6):
            writer.write(np.full((32, 32, 3), 40 * i, dtype=np.uint8))
        writer.release()

        tar_bytes = io.BytesIO()
        with tarfile.open(fileobj=tar_bytes, mode="w:gz") as tar:
            with open(video, "rb") as f:
                _add(tar, "shanghaitech/training/videos/01_001.avi", f.read())
            for i in range(5):
                _add(tar, f"shanghaitech/testing/frames/01_0014/{i:03d}.jpg", _png(i))
            mask = io.BytesIO()
            np.save(mask, np.array([0, 0, 1, 1, 0], dtype=np.int8))
            _add(tar, "shanghaitech/testing/test_frame_mask/01_0014.npy", mask.getvalue())
            _add(tar, "shanghaitech/testing/._junk", b"x")
        data = tar_bytes.getvalue()
        archive = os.path.join(self.tmp.name, "Shanghai_Tech.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
            z.writestr("splits/readme.txt", "cat shanghaitech.tar.gz.* > shanghaitech.tar.gz")
            third = len(data) // 3 + 1
            for k, suffix in enumerate(("aa", "ab", "ac")):  # split mid-stream, like the official parts
                z.writestr(f"splits/shanghaitech.tar.gz.{suffix}", data[k * third:(k + 1) * third])

        self.assertEqual(prepare_shanghaitech(archive, self.out, False, workers=2, quality=95, pixel_masks=False),
                         ["shanghaitech"])
        root = os.path.join(self.out, "shanghaitech")
        self.assertEqual(len(os.listdir(os.path.join(root, "training", "frames", "01_001"))), 6)
        self.assertEqual(len(os.listdir(os.path.join(root, "testing", "frames", "01_0014"))), 5)
        self.assertEqual(os.listdir(os.path.join(root, "testing", "frame_gt")), ["01_0014.npy"])
        self.assertEqual([n for n in os.listdir(self.out) if n != "shanghaitech"], [])  # temp files removed

        labels_dir = os.path.join(self.tmp.name, "labels")
        os.makedirs(labels_dir)
        np.save(os.path.join(labels_dir, "frame_labels_shanghaitech.npy"), np.array([0, 0, 1, 1, 0]))
        report = verify(self.out, "shanghaitech", labels_dir)
        self.assertTrue(report["per_video_gt_matches_global"])
        self.assertEqual(report["training"]["frames"], 6)
        # a second run leaves existing data alone unless --overwrite is given
        self.assertEqual(prepare_shanghaitech(archive, self.out, False, 2, 95, False), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
