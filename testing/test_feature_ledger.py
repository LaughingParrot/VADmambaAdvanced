"""Feature ledger: dynamic feature extraction, seed pooling and one-feature attribution."""

import json
import os
import tempfile
import unittest

from logger.feature_ledger import (
    ABSENT,
    FeatureLedger,
    attribute,
    diff_features,
    extract_features,
    format_report,
    load,
)


def config(**tcg):
    base = {"dataset_type": "ped2", "seed": 1, "gpus": [0], "num_workers": 4, "exp_dir": "x",
            "dataset_path": "/data/ped2", "flownet_weights": "w.pth", "depths": [1, 1, 1, 1],
            "tcg": {"stem": "tss", "stem_strides": [2], "motion_vector_dir": None,
                    "scoring": {"use_regions": True, "topk": 4}}}
    base["tcg"].update(tcg)
    return base


class TestExtraction(unittest.TestCase):
    def test_features_are_read_from_config_not_a_fixed_list(self):
        f = extract_features(config(new_feature=0.3))
        self.assertIn("tcg.new_feature", f)  # an option added later is tracked automatically
        self.assertIn("tcg.scoring.use_regions", f)
        self.assertEqual(f["tcg.stem_strides"], [2])

    def test_non_result_keys_dropped_and_paths_reduced_to_presence(self):
        f = extract_features(config(motion_vector_dir="/mv"))
        for key in ("seed", "gpus", "num_workers", "exp_dir", "dataset_path", "dataset_type"):
            self.assertNotIn(key, f)
        self.assertIs(f["tcg.motion_vector_dir"], True)
        self.assertIs(extract_features(config())["tcg.motion_vector_dir"], False)

    def test_diff_marks_missing_keys_absent(self):
        old = extract_features(config())
        new = extract_features(config(new_feature=1))
        self.assertEqual(diff_features(old, new), {"tcg.new_feature": (ABSENT, 1)})


class TestAttribution(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "ledger.jsonl")

    def _run(self, run, seed, auc, **tcg):
        cfg = config(**tcg)
        cfg["seed"] = seed
        FeatureLedger(cfg, run, self.path).log("train", {"pseudo_auc": auc, "val_mse": 0.01,
                                                          "pseudo_auc_by_kind": {"motion": auc}})

    def test_one_feature_effect_with_pooled_seeds(self):
        for seed, auc in ((1, 0.80), (2, 0.82)):
            self._run("base", seed, auc)
        for seed, auc in ((1, 0.85), (2, 0.87)):
            self._run("multistride", seed, auc, stem_strides=[1, 2, 4])
        self._run("two_changes", 1, 0.90, stem_strides=[1, 2, 4], stem="conv")  # differs from base in 2 keys

        records = load(self.path)
        effects = attribute(records)
        self.assertIn("tcg.stem_strides", effects)
        e = effects["tcg.stem_strides"][0]
        self.assertAlmostEqual(e["metrics"]["pseudo_auc"]["delta"], 0.05, places=6)
        self.assertEqual(e["metrics"]["pseudo_auc"]["n_from"], 2)
        self.assertIn("pseudo_auc_by_kind.motion", e["metrics"])  # nested metrics are flattened
        self.assertIn("tcg.stem", effects)  # multistride vs two_changes differ only in the stem
        text = format_report(records)
        self.assertIn("tcg.stem_strides", text)

    def test_describe_finds_nearest_earlier_run(self):
        self._run("base", 1, 0.8)
        led = FeatureLedger(config(stem_strides=[4]), "new", self.path)
        text = led.describe("train")
        self.assertIn("nearest earlier run: base", text)
        self.assertIn("tcg.stem_strides", text)

    def test_records_are_json_lines(self):
        self._run("base", 1, 0.8)
        with open(self.path, encoding="utf-8") as f:
            rec = json.loads(f.readline())
        self.assertEqual(rec["kind"], "train")
        self.assertEqual(rec["metrics"]["pseudo_auc"], 0.8)


if __name__ == "__main__":
    unittest.main()
