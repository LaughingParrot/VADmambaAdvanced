"""Shared tools: seeding, environment, paths, memory, device selection and logging."""

import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import torch

from gpu_accelerator.device import describe_device, setup_device
from logger.logger import DualLogger
from tools.core.checks import all_finite, check_vram_allocation_safety
from tools.core.environment import configure_cluster_threads, is_login_node_environment
from tools.core.memory import bytes_to_mb, estimate_frame_buffer_bytes
from tools.core.paths import ensure_directory, run_directories, stage_checkpoint
from tools.core.reproducibility import set_seed


class TestTools(unittest.TestCase):
    def test_set_seed_is_reproducible(self):
        set_seed(7)
        a = torch.rand(4)
        set_seed(7)
        self.assertTrue(torch.equal(a, torch.rand(4)))

    def test_thread_configuration_respects_existing_values(self):
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "3"}, clear=False):
            os.environ.pop("MKL_NUM_THREADS", None)
            configure_cluster_threads(2)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "3")
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "2")

    def test_login_node_detection(self):
        with mock.patch.dict(os.environ, {"SLURM_CONF": "x"}, clear=False):
            os.environ.pop("SLURM_JOB_ID", None)
            self.assertTrue(is_login_node_environment())
            os.environ["SLURM_JOB_ID"] = "1"
            self.assertFalse(is_login_node_environment())

    def test_paths(self):
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "a", "b")
            self.assertEqual(ensure_directory(target), target)
            self.assertTrue(os.path.isdir(target))
        with tempfile.TemporaryDirectory() as d:
            dirs = run_directories(d, "ped2", "base")
            self.assertEqual(dirs["models"], os.path.join(d, "ped2", "base", "models"))
            self.assertEqual(dirs["jobs"], os.path.join(d, "ped2", "base", "jobs"))
            self.assertEqual(dirs["index"], os.path.join(d, "index.jsonl"))
        self.assertTrue(os.path.isabs(run_directories("experiments", "ped2")["root"]))
        with self.assertRaises(ValueError):
            run_directories("experiments", "ped2", "../escape")
        self.assertEqual(stage_checkpoint("m", "pred", "best"), os.path.join("m", "pred_best.pth"))
        with self.assertRaises(ValueError):
            stage_checkpoint("m", "pred", "worst")

    def test_memory_and_checks(self):
        self.assertEqual(estimate_frame_buffer_bytes(10, 256, 256), 10 * 3 * 256 * 256)
        self.assertAlmostEqual(bytes_to_mb(1024 * 1024), 1.0)
        self.assertEqual(check_vram_allocation_safety(torch.device("cpu"), 1), (False, 0.0))
        self.assertTrue(all_finite(torch.ones(3)))
        self.assertFalse(all_finite(torch.tensor([1.0, float("nan")])))

    def test_device_selection(self):
        self.assertEqual(setup_device("cpu"), torch.device("cpu"))
        self.assertEqual(setup_device(["cpu"]), torch.device("cpu"))
        self.assertEqual(describe_device(torch.device("cpu")), "CPU")

    def test_dual_logger_tees_and_restores_stdout(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "logs", "log.txt")
            original, buffer = sys.stdout, io.StringIO()
            sys.stdout = buffer
            try:
                with DualLogger(path):
                    print("hello log")
                self.assertIs(sys.stdout, buffer)
            finally:
                sys.stdout = original
            self.assertIn("hello log", buffer.getvalue())
            with open(path, encoding="utf-8") as f:
                self.assertIn("hello log", f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
