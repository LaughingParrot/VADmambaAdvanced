"""TCG-Mamba extension: stem, quantiser options, data windows, pseudo-anomalies, scoring, end to end."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import numpy as np
import torch

from evaluate.calibrated_scoring import (
    Calibration,
    causal_smooth,
    regions_from_motion,
    safe_auc,
    separation,
    topk_mean,
    video_level_aucs,
    window_maps,
)
from evaluate.metrics import macro_auc, mean_fusion
from model.quantizer import VectorQuantizer
from model.tcg_loss import TCGLoss
from model.tcg_mamba import TCGMamba
from model.temporal_stem import PositionEncoding, TemporalScanStem, frame_differences, subsample_context
from preprocess.pseudo_anomaly import invert_region, paste_moving_patch, skip_target_index
from preprocess.tcg_dataset import PseudoSelectionDataset, TCGClipDataset, scene_of, split_train_val
from tcg_cli import parse_tcg_overrides
from testing.helpers import TEMPLATE_PATH, make_moving_square_videos, write_config
from tools.selection.select_codebook import select_codebook_size


def tcg_cfg(**tcg_overrides):
    from preprocess.config_loader import load_dataset_config

    tcg = {"context": 4, "crop_size": None, "val_mode": "videos", "val_fraction": 0.25}
    tcg.update(tcg_overrides)
    return load_dataset_config("base", TEMPLATE_PATH, {
        "h": 64, "w": 64, "depths": [1, 1], "epochs": 1, "num_workers": 0, "num_workers_test": 0,
        "dataset_type": "synthetic", "tcg": tcg})


class TestStem(unittest.TestCase):
    def test_subsample_keeps_last_frame_in_order(self):
        frames = torch.arange(16).float().view(1, 16, 1, 1, 1)
        self.assertEqual(subsample_context(frames, 2).flatten().tolist(), [1, 3, 5, 7, 9, 11, 13, 15])
        self.assertEqual(subsample_context(frames, 4).flatten().tolist(), [3, 7, 11, 15])
        self.assertEqual(subsample_context(frames, 1).shape[1], 16)

    def test_frame_differences(self):
        x = torch.tensor([1.0, 4.0, 9.0]).view(1, 3, 1, 1, 1)
        self.assertEqual(frame_differences(x).flatten().tolist(), [0.0, 3.0, 5.0])

    def test_scan_stem_shape_and_size(self):
        stem = TemporalScanStem(1, 64, strides=[2])
        out = stem(torch.randn(2, 16, 1, 32, 32))
        self.assertEqual(tuple(out.shape), (2, 8, 8, 64))
        n = sum(p.numel() for p in stem.parameters())
        self.assertLess(n, 10_000, "the single-stride stem should add only a few thousand parameters")
        multi = TemporalScanStem(1, 64, strides=[1, 2, 4])
        self.assertAlmostEqual(float(multi.branch_weights().sum()), 1.0, places=6)

    def test_position_encoding_is_zero_at_init_and_absolute(self):
        pe = PositionEncoding(8)
        coords = PositionEncoding.token_coordinates(torch.tensor([[32.0, 16.0]]), (2, 2), 4, (64, 64))
        self.assertTrue(torch.allclose(coords[0, 0, 0], torch.tensor([34 / 64, 18 / 64])))
        self.assertEqual(float(pe(coords).detach().abs().sum()), 0.0)


class TestQuantizer(unittest.TestCase):
    def test_straight_through_reaches_the_encoder(self):
        for st, expect_grad in ((False, False), (True, True)):
            vq = VectorQuantizer(8, 4, straight_through=st)
            z_e = torch.randn(2, 3, 3, 4, requires_grad=True)
            vq(z_e)["z"].sum().backward()
            self.assertEqual(bool(z_e.grad is not None and z_e.grad.abs().sum() > 0), expect_grad)

    def test_region_codebooks_are_respected(self):
        vq = VectorQuantizer(5, 4, regions=2)
        regions = torch.tensor([[[0, 1], [2, 3]]])
        idx = vq(torch.randn(1, 2, 2, 4), regions)["indices"]
        self.assertTrue(torch.equal(idx // 5, regions))

    def test_dead_code_reset(self):
        vq = VectorQuantizer(6, 4, track_usage=True).train()
        vq.embedding.weight.data[1:] = 100.0  # only code 0 is ever chosen
        vq(torch.zeros(1, 4, 4, 4))
        self.assertEqual(vq.reset_dead_codes(), 5)
        self.assertLess(float(vq.embedding.weight.data[1:].abs().max()), 1.0)


class TestModel(unittest.TestCase):
    def test_outputs_and_heads(self):
        m = TCGMamba(context=4, frame_hw=(64, 64), depths=[1, 1], stem_strides=[1, 2], flow_head=True)
        out = m(torch.randn(2, 4, 1, 32, 32), torch.tensor([[0.0, 32.0], [32.0, 0.0]]))
        self.assertEqual(tuple(out["pred"].shape), (2, 3, 32, 32))
        self.assertEqual(tuple(out["back"].shape), (2, 3, 32, 32))
        self.assertEqual(tuple(out["flow"].shape), (2, 2, 32, 32))
        self.assertEqual(tuple(out["latent_distance"].shape), (2, 4, 4))

    def test_deepest_stage_trained_by_prediction_loss_only_with_straight_through(self):
        for st in (False, True):
            torch.manual_seed(0)
            m = TCGMamba(context=4, frame_hw=(32, 32), depths=[1, 1], drop_path_rate=0.0, vq_straight_through=st)
            m(torch.randn(1, 4, 1, 32, 32))["pred"].pow(2).mean().backward()
            grad = m.layers[-1].blocks[0].ln_1.weight.grad
            self.assertEqual(bool(grad is not None and grad.abs().sum() > 0), st)


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        make_moving_square_videos(os.path.join(cls.tmp.name, "train"), {"v1": 20, "v2": 20, "v3": 20, "v4": 20})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_windows_align_with_baseline_labels(self):
        cfg = tcg_cfg()
        ds = TCGClipDataset(os.path.join(self.tmp.name, "train"), cfg)
        self.assertEqual(list(ds.windows_per_video().values()), [16] * 4)  # L - context
        item = ds[0]
        self.assertEqual(tuple(item["frames"].shape), (4, 1, 64, 64))
        self.assertEqual(tuple(item["target"].shape), (3, 64, 64))
        self.assertEqual(item["target_index"], 4)

    def test_grey_is_bt601_luma(self):
        bgr = np.array([1.0, 0.0, -1.0], dtype=np.float32).reshape(3, 1, 1)
        self.assertAlmostEqual(float(TCGClipDataset.to_grey(bgr)[0, 0, 0]), 0.114 - 0.299, places=6)

    def test_training_crops_backward_and_jitter(self):
        cfg = tcg_cfg(crop_size=32)
        ds = TCGClipDataset(os.path.join(self.tmp.name, "train"), cfg, train=True)
        item = ds[3]
        self.assertEqual(tuple(item["frames"].shape), (4, 1, 32, 32))
        self.assertIn("back", item)
        self.assertTrue(all(int(o) % 8 == 0 for o in item["origin"]))
        self.assertEqual(list(ds.windows_per_video().values()), [15] * 4)  # backward frame needs one more

    def test_split_modes(self):
        lengths = {"01_001": 100, "01_002": 100, "02_001": 100, "02_002": 100}
        train, val = split_train_val(lengths, 0.1, "tail", 10, lambda v: scene_of(v, True))
        self.assertEqual(val["01_001"], (90, 100))
        train, val = split_train_val(lengths, 0.5, "videos", 10, lambda v: scene_of(v, True))
        self.assertEqual(sorted(val), ["01_002", "02_002"])
        self.assertTrue(set(train).isdisjoint(val))

    def test_selection_pairs(self):
        cfg = tcg_cfg()
        sel = PseudoSelectionDataset(TCGClipDataset(os.path.join(self.tmp.name, "train"), cfg))
        a, b = sel[0], sel[1]
        self.assertEqual((a["pseudo_label"], b["pseudo_label"]), (0, 1))
        self.assertFalse(torch.equal(a["target"], b["target"]))
        self.assertTrue(torch.equal(a["frames"], b["frames"]))


class TestPseudoAnomalies(unittest.TestCase):
    def test_generators(self):
        rng = np.random.default_rng(0)
        inputs = np.zeros((4, 1, 32, 32), np.float32)
        donor = np.ones((1, 32, 32), np.float32)
        out = paste_moving_patch(inputs, donor, rng)
        self.assertTrue((out != 0).any(axis=(1, 2, 3)).all())  # every frame carries the patch
        target = np.full((3, 32, 32), 0.5, np.float32)
        inv = invert_region(target, rng)
        self.assertTrue((inv != target).any() and (inv == target).any())
        self.assertIsNone(skip_target_index(10, 12, rng))
        self.assertIn(skip_target_index(2, 20, rng), [5, 6, 7, 8])


class TestScoring(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(topk_mean(np.array([[1.0, 5.0, 3.0, 4.0]]), 2).tolist(), [4.5])
        self.assertAlmostEqual(separation(0.5), 0.0, places=6)
        self.assertAlmostEqual(separation(0.9214), np.sqrt(2) * 1.4152, places=2)
        motion = np.zeros((8, 8))
        motion[2:4, 2:4] = 1
        boxes = regions_from_motion(motion, 0.5, 0.5, 2)
        self.assertEqual(boxes, [(1, 5, 1, 5)])
        self.assertEqual(regions_from_motion(motion, 0.5, 0.5, 5), [])
        self.assertEqual(causal_smooth(np.array([0.0, 1.0, 1.0]), 0.5).tolist(), [0.0, 0.5, 0.75])

    def test_window_maps_split_luma_and_chroma(self):
        pred = torch.zeros(1, 3, 32, 32)
        target = pred.clone()
        target[:, 2] = 0.5  # red shift: both luma and chroma differ
        maps = window_maps(pred, target, pred, torch.zeros(1, 2, 2), 4, 8)
        self.assertGreater(float(maps["ey_c"].sum()), 0)
        self.assertGreater(float(maps["ec_c"].sum()), 0)
        grey = window_maps(pred[:, :1], target[:, :1], pred[:, :1], torch.zeros(1, 2, 2), 4, 8)
        self.assertNotIn("ec_c", grey)

    def test_admissibility_rejects_a_redundant_weak_score_and_admits_a_useful_one(self):
        rng = np.random.default_rng(0)
        n = 4000
        labels = np.r_[np.zeros(n), np.ones(n)]
        base = rng.standard_normal(2 * n) + 1.5 * labels
        redundant = 0.95 * base + np.sqrt(1 - 0.95 ** 2) * rng.standard_normal(2 * n) - 1.0 * labels
        independent = rng.standard_normal(2 * n) + 1.5 * labels
        cal = Calibration(scoring={"components": ["a", "b", "c"], "admissibility": True})
        cal.select({"a": base, "b": redundant, "c": independent}, labels, labels == 0)
        self.assertEqual(sorted(cal.admitted), ["a", "c"])
        gates = {g["component"]: g for g in cal.report["gates"]}
        self.assertFalse(gates["b"]["admitted"])

    def test_calibration_round_trip(self):
        with open(TEMPLATE_PATH, encoding="utf-8") as f:
            sc = json.load(f)["base"]["tcg"]["scoring"]
        rng = np.random.default_rng(1)
        maps = {"mse": rng.random(20) + 0.1, "ey_c": rng.random((20, 8, 8)) + 0.1,
                "ey_f": rng.random((20, 32, 32)) + 0.1, "latent": rng.random((20, 4)), "motion": rng.random((20, 32, 32))}
        scenes = np.array(["0"] * 20)
        cal = Calibration(scoring=sc)
        cal.fit_cells(maps, scenes)
        cal.fit_component_stats(cal.raw_components(maps, scenes), scenes)
        cal.admitted = ["frame", "topk_y"]
        again = Calibration.from_dict(json.loads(json.dumps(cal.to_dict())))
        np.testing.assert_allclose(cal.score(maps, scenes)["fused"], again.score(maps, scenes)["fused"])
        self.assertFalse(cal.chroma)

    def test_video_level_aucs(self):
        scores = [np.r_[np.zeros(20), np.ones(10)], np.r_[np.ones(5), np.zeros(25)]]
        labels = [np.r_[np.zeros(20), np.ones(10)], np.r_[np.ones(5), np.zeros(25)]]
        aucs = video_level_aucs(scores, labels)
        for key in ("micro", "macro", "causal"):
            self.assertGreater(aucs[key], 0.9)
        self.assertTrue(np.isnan(safe_auc(np.zeros(3), np.arange(3))))


class TestBaselineAdditions(unittest.TestCase):
    def test_mean_fusion_and_macro(self):
        p, r = [np.array([1.0, 0.0])], [np.array([0.0, 1.0])]
        self.assertEqual(mean_fusion(p, r)[0].tolist(), [0.5, 0.5])
        self.assertEqual(macro_auc([np.array([1.0, 0.0, 1.0])], [np.array([0, 1, 0])]), 1.0)


class TestLossAndTools(unittest.TestCase):
    def test_loss_parts(self):
        loss = TCGLoss(3, backward_weight=0.5, object_weight=3.0)
        target = torch.zeros(2, 3, 16, 16)
        out = {"pred": torch.ones_like(target), "back": torch.ones_like(target), "vq_loss": torch.tensor(0.1)}
        batch = {"target": target, "back": target, "objects": torch.zeros(2, 1, 16, 16)}
        total, parts = loss(out, batch)
        self.assertAlmostEqual(float(parts["pred"]), 1.0, places=6)  # weights renormalised to mean 1
        self.assertAlmostEqual(float(total), float(parts["pred"] + parts["grad"] + 0.1 + 0.5 * parts["back"]), 5)

    def test_cli_overrides_and_codebook_rule(self):
        self.assertEqual(parse_tcg_overrides(["stem_strides=[1,2]", "scoring.topk=8", "stem=stack"]),
                         {"stem_strides": [1, 2], "scoring": {"topk": 8}, "stem": "stack"})
        self.assertEqual(select_codebook_size({16: 0.0105, 32: 0.01005, 50: 0.0100, 128: 0.0099}), 32)


class TestEndToEnd(unittest.TestCase):
    """TrainTCG -> best checkpoint + calibration -> EvaluateTCG on a tiny synthetic dataset (CPU)."""

    def test_train_then_evaluate(self):
        import EvaluateTCG
        import TrainTCG

        with tempfile.TemporaryDirectory() as tmp:
            make_moving_square_videos(os.path.join(tmp, "frames", "train"), {f"t{i}": 20 for i in range(4)})
            anomalies = {"s1": [12, 13, 14], "s2": [9, 10, 11]}
            make_moving_square_videos(os.path.join(tmp, "frames", "test"), {"s1": 18, "s2": 18}, anomalous=anomalies)
            os.makedirs(os.path.join(tmp, "gt"))
            for v, idx in anomalies.items():
                y = np.zeros(18)
                y[idx] = 1
                np.save(os.path.join(tmp, "gt", f"{v}.npy"), y)
            config = write_config(os.path.join(tmp, "cfg.json"), {"syn": {
                "inherit": "base", "dataset_path": os.path.join(tmp, "frames"), "gt_dir": os.path.join(tmp, "gt"),
                "h": 64, "w": 64, "depths": [1, 1], "epochs": 1, "batch_size": 4, "num_workers": 0,
                "num_workers_test": 0, "test_batch_size": 4,
                "tcg": {"context": 4, "crop_size": 32, "val_mode": "videos", "val_fraction": 0.25,
                        "scoring": {"latent_k_options": [1, 4]}}}})
            common = ["--dataset_type", "syn", "--config", config, "--exp_dir", os.path.join(tmp, "exp"),
                      "--gpus", "cpu"]
            state = TrainTCG.main(common + ["--report_test", "true"])
            self.assertGreater(state["best_pseudo_auc"], 0.0)
            models = os.path.join(tmp, "exp", "syn", "tcg", "models")
            for name in ("tcg_best.pth", "tcg_last.pth", "tcg_calibration.json", "tcg_history.json"):
                self.assertTrue(os.path.isfile(os.path.join(models, name)), name)
            report = EvaluateTCG.main(common)
            for key in ("micro", "macro", "causal"):
                self.assertTrue(0.0 <= report[key] <= 1.0)
            self.assertTrue(report["admitted"])


if __name__ == "__main__":
    unittest.main()
