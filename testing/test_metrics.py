"""Scoring metrics: PSNR, Eq. 8 normalisation, temporal smoothing, AUC and clip-level fusion (Eq. 9)."""

import math
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import cv2
import numpy as np

from evaluate.metrics import (
    AUC,
    clip_auc,
    clip_level_fusion,
    clip_scores,
    multi_future_frames_to_scores,
    normalize_score_list_gel,
    psnr,
)


class TestScores(unittest.TestCase):
    def test_psnr(self):
        self.assertAlmostEqual(psnr(0.01), 20.0)
        self.assertAlmostEqual(psnr(1.0), 0.0)

    def test_min_max_normalisation(self):
        np.testing.assert_allclose(normalize_score_list_gel([10.0, 20.0, 30.0]), [0.0, 0.5, 1.0])
        np.testing.assert_allclose(normalize_score_list_gel([3.0, 3.0]), [0.5, 0.5])  # undefined -> constant

    def test_smoothing_runs_along_time_with_sigma_10(self):
        """Equivalent to an 81-tap (sigma 10) Gaussian along the sequence with reflect-101 borders."""
        rng = np.random.default_rng(0)
        scores = rng.random(200)
        kernel = cv2.getGaussianKernel(81, 10).reshape(-1)
        expected = np.convolve(np.pad(scores, 40, mode="reflect"), kernel, mode="valid")
        np.testing.assert_allclose(multi_future_frames_to_scores(scores), expected, atol=1e-10)
        self.assertEqual(multi_future_frames_to_scores(np.ones(7)).shape, (7,))

    def test_clip_scores_pipeline(self):
        out = clip_scores([30.0, 31.0, 20.0, 31.0, 30.0])
        self.assertEqual(out.shape, (5,))
        self.assertTrue(np.all((out >= 0) & (out <= 1)))

    def test_auc(self):
        labels = np.array([[0, 0, 1, 1]])
        self.assertEqual(AUC(np.array([0.1, 0.2, 0.8, 0.9]), labels), 1.0)
        self.assertEqual(AUC(np.array([0.9, 0.8, 0.2, 0.1]), labels), 0.0)
        with self.assertRaises(ValueError):
            AUC(np.zeros(3), labels)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(AUC(np.array([0.1, 0.2]), np.array([[1, 1]])), 0.5)
        self.assertTrue(any("single class" in str(w.message) for w in caught))

    def test_clip_auc(self):
        anomaly = np.array([0, 0, 1, 1])
        self.assertEqual(clip_auc(anomaly, np.array([0.9, 0.8, 0.2, 0.1])), 1.0)  # high score = normal
        self.assertTrue(math.isnan(clip_auc(np.zeros(4), np.arange(4.0))))


class TestClipLevelFusion(unittest.TestCase):
    def test_selects_better_stream_per_clip(self):
        y = [np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0])]
        good_1, bad_1 = np.array([0.9, 0.8, 0.1, 0.2]), np.array([0.1, 0.2, 0.9, 0.8])
        good_2, bad_2 = np.array([0.9, 0.1, 0.2, 0.8]), np.array([0.1, 0.9, 0.8, 0.2])
        fused, chosen = clip_level_fusion([good_1, bad_2], [bad_1, good_2], y, "ped2")
        self.assertEqual(chosen, ["P", "R"])
        self.assertIs(fused[0], good_1)
        self.assertIs(fused[1], good_2)

    def test_ties_keep_prediction(self):
        y = [np.array([0, 1])]
        s = np.array([0.9, 0.1])
        self.assertEqual(clip_level_fusion([s], [s.copy()], y, "ped2")[1], ["P"])

    def test_single_class_clips_follow_reference_rule(self):
        y = [np.zeros(4)]  # AUC undefined (NaN) for both streams
        p, r = np.arange(4.0), np.arange(4.0)[::-1]
        self.assertEqual(clip_level_fusion([p], [r], y, "ped2")[1], ["P"])
        self.assertEqual(clip_level_fusion([p], [r], y, "avenue")[1], ["R"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
