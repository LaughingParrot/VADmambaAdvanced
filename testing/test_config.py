"""Configuration loading: inheritance, deep merge, overrides, failure modes and paper settings."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from preprocess.config_loader import DatasetConfig, load_dataset_config, str2bool
from testing.helpers import TEMPLATE_PATH

PROFILES = {
    "base": {"h": 256, "batch_size": 1, "seed": 1, "optimizer": {"name": "AdamW", "lr": 2e-4, "weight_decay": 0.01}},
    "mid": {"inherit": "base", "batch_size": 4, "optimizer": {"lr": 1e-3}},
    "leaf": {"inherit": "mid", "seed": 9},
    "a": {"inherit": "b"},
    "b": {"inherit": "a"},
    "orphan": {"inherit": "missing"},
}


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "cfg.json")
        with open(self.path, "w") as f:
            json.dump(PROFILES, f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_str2bool(self):
        for v in (True, "True", "1", "yes", "y", "t", " true "):
            self.assertTrue(str2bool(v), v)
        for v in (False, "false", "0", "no", "", None, "maybe"):
            self.assertFalse(str2bool(v), v)

    def test_dataset_config_access(self):
        cfg = DatasetConfig(lr=0.1, opt={"a": 1})
        self.assertEqual(cfg["lr"], 0.1)
        cfg["epochs"] = 3
        self.assertEqual(cfg.epochs, 3)
        self.assertIn("lr", cfg)
        self.assertEqual(cfg.get("missing", 7), 7)
        snapshot = cfg.to_dict()
        snapshot["opt"]["a"] = 2
        self.assertEqual(cfg.opt["a"], 1, "to_dict must return a copy")

    def test_inheritance_and_deep_merge(self):
        cfg = load_dataset_config("leaf", self.path)
        self.assertEqual((cfg.h, cfg.batch_size, cfg.seed), (256, 4, 9))
        self.assertEqual(cfg.optimizer, {"name": "AdamW", "lr": 1e-3, "weight_decay": 0.01})
        self.assertEqual(cfg.dataset_type, "leaf")
        self.assertNotIn("inherit", cfg)

    def test_cli_overrides(self):
        cfg = load_dataset_config("leaf", self.path, {"seed": 5, "batch_size": None, "optimizer": {"lr": 5e-5}})
        self.assertEqual(cfg.seed, 5)
        self.assertEqual(cfg.batch_size, 4)
        self.assertEqual(cfg.optimizer, {"name": "AdamW", "lr": 5e-5, "weight_decay": 0.01})

    def test_failures(self):
        with self.assertRaises(ValueError):
            load_dataset_config("a", self.path)
        with self.assertRaises(KeyError):
            load_dataset_config("nope", self.path)
        with self.assertRaises(KeyError):
            load_dataset_config("orphan", self.path)
        with self.assertRaises(FileNotFoundError):
            load_dataset_config("base", os.path.join(self.tmp.name, "absent.json"))

    def test_template_fallback(self):
        missing_local = os.path.join(self.tmp.name, "dataset_configs.json")
        with open(missing_local + ".template", "w") as f:
            json.dump(PROFILES, f)
        self.assertEqual(load_dataset_config("leaf", missing_local).seed, 9)

    def test_template_matches_paper_settings(self):
        """Implementation details of the paper (Sec. III-A, Table III) and the released code."""
        for name in ("ped2", "avenue", "shanghaitech", "fall_detect", "harbour", "tvad"):
            cfg = load_dataset_config(name, TEMPLATE_PATH)
            self.assertEqual(cfg.dataset_type, name)
            self.assertEqual((cfg.h, cfg.w, cfg.c, cfg.t_length), (256, 256, 3, 16))
            self.assertEqual(cfg.stages, ["pred", "recon"])
            self.assertEqual(cfg.optimizer["name"], "AdamW")
            self.assertAlmostEqual(cfg.optimizer["lr"], 2e-4)
            self.assertEqual((cfg.pred_embeddings, cfg.recon_embeddings), (50, 10))
            self.assertAlmostEqual(cfg.motion_weight, 0.01)
        self.assertEqual(load_dataset_config("avenue", TEMPLATE_PATH).depths, [2, 2, 2, 2])
        for name in ("ped2", "shanghaitech"):
            self.assertEqual(load_dataset_config(name, TEMPLATE_PATH).depths, [1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
