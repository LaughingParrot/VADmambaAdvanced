import numpy as np
import pytest

from evaluate.labels import load_window_labels
from evaluate.metrics import AUC, multi_future_frames_to_scores, normalize_score_list_gel, psnr


def test_psnr():
    assert psnr(0.01) == pytest.approx(20.0)
    assert psnr(1.0) == pytest.approx(0.0)


def test_normalize_range_and_order():
    assert normalize_score_list_gel([10.0, 20.0, 30.0]) == [0.0, 0.5, 1.0]


def test_smoothing_preserves_length_and_constant():
    out = multi_future_frames_to_scores(np.ones(20))
    assert out.shape == (20,) and np.allclose(out, 1.0)


def test_auc_perfect_and_inverted():
    labels = np.array([[0, 0, 1, 1]])
    assert AUC(np.array([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
    assert AUC(np.array([0.9, 0.8, 0.2, 0.1]), labels) == 0.0


def test_global_labels_drop_first_t_per_video(tmp_path):
    path = tmp_path / "labels.npy"
    np.save(path, np.arange(10))  # video a: frames 0..5, video b: frames 6..9
    out = load_window_labels({"a": 6, "b": 4}, t_length=2, labels_path=str(path))
    assert out.tolist() == [2, 3, 4, 5, 8, 9]


def test_per_video_labels(tmp_path):
    np.save(tmp_path / "a.npy", np.array([0, 0, 1, 1, 0]))
    np.save(tmp_path / "b.npy", np.array([0, 1, 1]))
    out = load_window_labels({"a": 5, "b": 3}, t_length=1, gt_dir=str(tmp_path))
    assert out.tolist() == [0, 1, 1, 0, 1, 1]


def test_per_video_length_mismatch_rejected(tmp_path):
    np.save(tmp_path / "a.npy", np.zeros(4))
    with pytest.raises(ValueError):
        load_window_labels({"a": 5}, t_length=1, gt_dir=str(tmp_path))


def test_missing_ground_truth_rejected():
    with pytest.raises(FileNotFoundError):
        load_window_labels({"a": 5}, t_length=1)


def test_gt_mismatch_truncate_only_for_longer_files(tmp_path):
    np.save(tmp_path / "a.npy", np.arange(8))
    out = load_window_labels({"a": 5}, t_length=1, gt_dir=str(tmp_path), gt_mismatch="truncate")
    assert out.tolist() == [1, 2, 3, 4]
    np.save(tmp_path / "a.npy", np.arange(3))
    with pytest.raises(ValueError):
        load_window_labels({"a": 5}, t_length=1, gt_dir=str(tmp_path), gt_mismatch="truncate")
