"""End-to-end integration: Train.py -> checkpoints -> Evaluate.py, resume and FR-only training.

Runs the real VADMamba streams on a tiny synthetic dataset (64x64, t_length 3) with a
randomly initialised FlowNet2-SD, on the GPU when available. Running this file directly
executes the complete suite (every ``testing/test_*.py``).
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import numpy as np
import torch

import Evaluate
import Train
from evaluate.evaluator import Evaluator
from logger.task_log import merge_tasks, read_index
from model.checkpoint import load_checkpoint_file
from testing.helpers import (
    PROJECT_ROOT,
    DifferenceFlow,
    HalfFlowReconstructor,
    LastFramePredictor,
    make_moving_square_videos,
    tiny_cfg,
    write_config,
)

TRAIN_VIDEOS = {"t1": 10, "t2": 10}
TEST_VIDEOS = {"s1": 12, "s2": 12}
ANOMALIES = {"s1": [7, 8, 9, 10], "s2": [5, 6, 7, 8]}


def build_synthetic_dataset(root: str) -> None:
    make_moving_square_videos(os.path.join(root, "frames", "train"), TRAIN_VIDEOS)
    make_moving_square_videos(os.path.join(root, "frames", "test"), TEST_VIDEOS, anomalous=ANOMALIES)
    os.makedirs(os.path.join(root, "gt"))
    for video, n in TEST_VIDEOS.items():
        labels = np.zeros(n)
        labels[ANOMALIES[video]] = 1
        np.save(os.path.join(root, "gt", f"{video}.npy"), labels)


class TestEvaluatorWithStandIns(unittest.TestCase):
    """Evaluator mechanics with tiny stand-in networks (fast, no Mamba)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        build_synthetic_dataset(cls.tmp.name)
        cfg = tiny_cfg(gt_dir=os.path.join(cls.tmp.name, "gt"), test_batch_size=4)
        cls.evaluator = Evaluator(os.path.join(cls.tmp.name, "frames", "test"), cfg, torch.device("cpu"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_labels_align_with_clips(self):
        self.assertEqual([len(c) for c in self.evaluator.clip_labels], [12 - 3, 12 - 3])
        self.assertEqual(len(self.evaluator.dataset), 18)

    def test_single_and_fused_streams(self):
        pred_only = self.evaluator.evaluate(pred_model=LastFramePredictor())
        self.assertEqual(pred_only.auc, pred_only.auc_pred)
        self.assertIsNone(pred_only.auc_recon)
        both = self.evaluator.evaluate(LastFramePredictor(), HalfFlowReconstructor(), DifferenceFlow())
        self.assertEqual(len(both.chosen), 2)
        for value in (both.auc, both.auc_pred, both.auc_recon):
            self.assertTrue(0.0 <= value <= 1.0)
        # the fused AUC is computed from per-clip winners, so it equals the AUC of those scores
        self.assertEqual(len(np.concatenate(both.fused_scores)), 18)

    def test_batch_size_does_not_change_scores(self):
        one = tiny_cfg(gt_dir=os.path.join(self.tmp.name, "gt"), test_batch_size=1)
        ev1 = Evaluator(os.path.join(self.tmp.name, "frames", "test"), one, torch.device("cpu"))
        a = ev1.evaluate(pred_model=LastFramePredictor())
        b = self.evaluator.evaluate(pred_model=LastFramePredictor())
        for x, y in zip(a.pred_scores, b.pred_scores, strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-6)

    def test_argument_validation(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate()
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(recon_model=HalfFlowReconstructor())

    def test_scores_can_be_saved(self):
        result = self.evaluator.evaluate(LastFramePredictor(), HalfFlowReconstructor(), DifferenceFlow())
        path = os.path.join(self.tmp.name, "scores.npz")
        result.save(path)
        with np.load(path) as data:
            self.assertIn("fused_scores/s1", data.files)
            self.assertAlmostEqual(float(data["auc"]), result.auc)


class TestEndToEnd(unittest.TestCase):
    """Real VADMamba streams through the command-line entry points."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        build_synthetic_dataset(root)
        cls.exp = os.path.join(root, "exp")
        cls.config = write_config(os.path.join(root, "configs.json"), {
            "synthetic": {
                "inherit": "base",
                "dataset_path": os.path.join(root, "frames"),
                "gt_dir": os.path.join(root, "gt"),
                "exp_dir": cls.exp,
                "h": 64, "w": 64, "t_length": 3, "epochs": 1, "batch_size": 2,
                "num_workers": 0, "num_workers_test": 0, "flownet_weights": None,
            }
        })
        cls.run_dir = os.path.join(cls.exp, "synthetic", "default")
        cls.models = os.path.join(cls.run_dir, "models")
        cls.best = Train.main(["--dataset_type", "synthetic", "--config", cls.config])
        cls.first_run = {f"{stage}_{kind}": load_checkpoint_file(os.path.join(cls.models, f"{stage}_{kind}.pth"))
                         for stage in ("pred", "recon") for kind in ("best", "last")}
        cls.first_log = cls.latest_log("train")

    @classmethod
    def latest_log(cls, task: str) -> str:
        logs = os.path.join(cls.run_dir, "logs")
        name = sorted(n for n in os.listdir(logs) if n.startswith(f"{task}_") and n.endswith(".log"))[-1]
        with open(os.path.join(logs, name), encoding="utf-8") as f:
            return f.read()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_training_runs_both_stages_and_saves_checkpoints(self):
        self.assertEqual(set(self.best), {"pred", "recon"})
        for name, ckpt in self.first_run.items():
            self.assertEqual(ckpt["stage"], name.split("_")[0])
            self.assertEqual(ckpt["epoch"], 1)
            self.assertIn("optimizer_state_dict", ckpt)
            self.assertEqual(ckpt["config"]["t_length"], 3)
        self.assertIn("Training is finished", self.first_log)
        self.assertIn("Loaded best FP model", self.first_log)  # FR is trained with the best FP model
        self.assertIn("MIX AUC", self.first_log)  # and selected with the fused score
        first = merge_tasks(read_index(os.path.join(self.exp, "index.jsonl")))[0]
        self.assertEqual((first["task"], first["status"], first["run"]), ("train", "ok", "default"))
        self.assertEqual(set(first["metrics"]), {"best_auc_pred", "best_auc_recon"})

    def test_evaluate_entry_point(self):
        result = Evaluate.main(["--dataset_type", "synthetic", "--config", self.config])
        self.assertIsNotNone(result.auc_pred)
        self.assertIsNotNone(result.auc_recon)
        self.assertEqual(len(result.chosen), len(TEST_VIDEOS))
        self.assertAlmostEqual(result.auc, self.best["recon"], places=6)  # same weights, same score
        results_dir = os.path.join(self.run_dir, "results")
        self.assertTrue(any(name.endswith(".npz") for name in os.listdir(results_dir)))
        evals = [t for t in merge_tasks(read_index(os.path.join(self.exp, "index.jsonl"))) if t["task"] == "eval"]
        self.assertEqual(evals[-1]["status"], "ok")
        self.assertAlmostEqual(evals[-1]["metrics"]["auc"], result.auc, places=6)

    def test_resume_continues_training(self):
        Train.main(["--dataset_type", "synthetic", "--config", self.config, "--epochs", "2", "--resume", "true"])
        for stage in ("pred", "recon"):
            self.assertEqual(load_checkpoint_file(os.path.join(self.models, f"{stage}_last.pth"))["epoch"], 2)
        self.assertIn("Resumed pred stage", self.latest_log("train"))  # a new log file, not appended
        logs = os.listdir(os.path.join(self.run_dir, "logs"))
        self.assertGreaterEqual(sum(n.startswith("train_") and n.endswith(".log") for n in logs), 2)

    def test_recon_only_with_pretrained_prediction_model(self):
        other_exp = os.path.join(self.tmp.name, "exp_fr_only")
        best = Train.main(["--dataset_type", "synthetic", "--config", self.config, "--exp_dir", other_exp,
                           "--stages", "recon", "--pretrained_pred", os.path.join(self.models, "pred_best.pth")])
        self.assertEqual(set(best), {"recon"})
        self.assertFalse(os.path.exists(os.path.join(other_exp, "synthetic", "default", "models", "pred_last.pth")))

    def test_stage_order_is_enforced(self):
        with self.assertRaises(ValueError):
            Train.main(["--dataset_type", "synthetic", "--config", self.config, "--exp_dir",
                        os.path.join(self.tmp.name, "exp_bad"), "--stages", "recon", "pred"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(os.path.dirname(os.path.abspath(__file__)), pattern="test_*.py",
                                                top_level_dir=PROJECT_ROOT)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if outcome.wasSuccessful() else 1)
