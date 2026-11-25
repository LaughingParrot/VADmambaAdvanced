"""Scoring metrics: PSNR, per-video min-max normalisation, temporal smoothing, frame AUC."""

import math

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score


def psnr(mse: float) -> float:
    """PSNR for a signal whose peak value is 1 (inputs are mapped to [0, 1])."""
    return 10 * math.log10(1 / mse)


def AUC(anomal_scores, labels) -> float:
    """Frame-level ROC-AUC. ``labels`` has shape ``(1, N)``, ``anomal_scores`` ``(N,)``."""
    return roc_auc_score(y_true=np.squeeze(labels, axis=0), y_score=np.squeeze(anomal_scores))


def normalize_score_list_gel(score) -> list:
    """Min-max normalise a score list (applied per video)."""
    hi, lo = np.max(score), np.min(score)
    return [(s - lo) / (hi - lo) for s in score]


def multi_future_frames_to_scores(scores: np.ndarray) -> np.ndarray:
    """Gaussian temporal smoothing of a 1-D score sequence (sigma 10).

    The sequence is passed to OpenCV as an ``N x 1`` column so the filter runs along
    time. (A bare 1-D array is interpreted as a column by OpenCV 4 but as a row by
    OpenCV 5, which silently changes the filter, so the shape is made explicit.)
    """
    column = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    return cv2.GaussianBlur(column, (5, 0), 10).reshape(-1)
