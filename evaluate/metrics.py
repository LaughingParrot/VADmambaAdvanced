"""Anomaly scores and frame-level AUC (paper Eq. 8-9).

Per video clip: PSNR of every frame -> min-max normalisation (Eq. 8) -> Gaussian
temporal smoothing. Scores are "normality" scores (high = normal), so AUC is computed
against ``1 - label``. Clip-level fusion (Eq. 9) keeps, per clip, the stream (frame
prediction or flow reconstruction) whose clip AUC is higher.
"""

import math
import warnings
from collections.abc import Sequence

import cv2
import numpy as np
from sklearn import metrics
from sklearn.metrics import roc_auc_score


def psnr(mse: float) -> float:
    """PSNR (dB) for signals with peak value 1."""
    return 10 * math.log10(1 / mse)


def normalize_score_list_gel(score: Sequence[float]) -> np.ndarray:
    """Min-max normalise one clip's scores to [0, 1] (Eq. 8).

    A constant clip (where Eq. 8 is undefined) maps to 0.5 everywhere instead of NaN.
    """
    arr = np.asarray(score, dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    if hi - lo <= 1e-12:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


def multi_future_frames_to_scores(scores: Sequence[float]) -> np.ndarray:
    """Gaussian temporal smoothing (``cv2.GaussianBlur``, sigma 10) of a 1-D score sequence.

    The sequence is given to OpenCV as an ``N x 1`` column so the filter runs along time;
    OpenCV 4 treated bare 1-D arrays this way, OpenCV 5 would treat them as a row.
    """
    column = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
    return cv2.GaussianBlur(column, (5, 0), 10).reshape(-1)


def clip_scores(psnr_values: Sequence[float]) -> np.ndarray:
    """PSNR sequence of one clip -> smoothed normality scores."""
    return multi_future_frames_to_scores(normalize_score_list_gel(psnr_values))


def AUC(anomal_scores: np.ndarray, labels: np.ndarray) -> float:
    """Frame-level ROC-AUC; ``labels`` are the positive-class indicators (here ``1 - anomaly``).

    Returns 0.5 with a warning when only one class is present (AUC undefined).
    """
    y_true = np.asarray(labels).reshape(-1)
    y_score = np.asarray(anomal_scores, dtype=np.float64).reshape(-1)
    if y_true.shape != y_score.shape:
        raise ValueError(f"{y_score.size} scores for {y_true.size} labels")
    if np.unique(y_true).size < 2:
        warnings.warn("AUC undefined: ground truth contains a single class; returning 0.5", stacklevel=2)
        return 0.5
    return float(roc_auc_score(y_true=y_true, y_score=y_score))


def clip_auc(anomaly_labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC of one clip (NaN when the clip contains a single class)."""
    y_true = 1 - np.asarray(anomaly_labels)
    if np.unique(y_true).size < 2:
        return float("nan")
    fpr, tpr, _ = metrics.roc_curve(y_true, scores, pos_label=1)
    return float(metrics.auc(fpr, tpr))


def clip_level_fusion(
    pred_scores: Sequence[np.ndarray],
    recon_scores: Sequence[np.ndarray],
    clip_labels: Sequence[np.ndarray],
    dataset_type: str,
) -> tuple[list[np.ndarray], list[str]]:
    """Eq. 9: per clip keep ``S_p`` if ``AUC(S_p) >= AUC(S_r)`` else ``S_r``.

    Clips without both classes have NaN AUC; as in the released evaluation they keep the
    prediction scores, except on Avenue where they take the reconstruction scores.
    Returns the fused per-clip scores and the chosen stream per clip (``"P"``/``"R"``).
    """
    fused, chosen = [], []
    for p, r, y in zip(pred_scores, recon_scores, clip_labels, strict=True):
        auc_p, auc_r = clip_auc(y, p), clip_auc(y, r)
        keep_pred = auc_p >= auc_r or (math.isnan(auc_p) and dataset_type != "avenue")
        fused.append(p if keep_pred else r)
        chosen.append("P" if keep_pred else "R")
    return fused, chosen


def mean_fusion(pred_scores: Sequence[np.ndarray], recon_scores: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Label-free fusion: the average of the two normalised, smoothed streams of every clip.

    Eq. 9 (:func:`clip_level_fusion`) picks a stream per clip by that clip's AUC, which needs the
    clip's test labels; this is the comparable fusion that does not.
    """
    return [(p + r) / 2 for p, r in zip(pred_scores, recon_scores, strict=True)]


def macro_auc(scores: Sequence[np.ndarray], clip_labels: Sequence[np.ndarray]) -> float:
    """Mean of per-clip AUCs over clips containing both classes (``macro`` AUC; normality scores)."""
    values = [clip_auc(y, s) for s, y in zip(scores, clip_labels, strict=True)]
    values = [v for v in values if not math.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


__all__ = [
    "AUC",
    "clip_auc",
    "clip_level_fusion",
    "clip_scores",
    "macro_auc",
    "mean_fusion",
    "multi_future_frames_to_scores",
    "normalize_score_list_gel",
    "psnr",
]
