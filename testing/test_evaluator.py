"""End-to-end evaluator checks with stand-in networks (no CUDA / Mamba kernels needed)."""

import numpy as np
import pytest
import torch
from torch import nn

from evaluate.evaluator import Evaluator
from preprocess.config_loader import DatasetConfig
from testing.helpers import make_videos

T = 3


class Predictor(nn.Module):
    """Predicts the last input frame."""

    def forward(self, x):
        return x[:, -3:], torch.zeros(())


class Reconstructor(nn.Module):
    def forward(self, flow):
        return flow * 0.5, torch.zeros(())


class FakeFlow(nn.Module):
    """Returns the frame difference as a 2-channel 'flow' with the same spatial size."""

    def forward(self, pair):  # (B, 3, 2, H, W)
        return pair[:, :2, 1] - pair[:, :2, 0]


@pytest.fixture
def evaluator(tmp_path):
    make_videos(str(tmp_path / "test"), {"v1": 10, "v2": 9}, size=16)
    labels = np.zeros(19)
    labels[[6, 7, 8, 14, 15]] = 1
    np.save(tmp_path / "labels.npy", labels)
    cfg = DatasetConfig(h=16, w=16, t_length=T, test_batch_size=1, num_workers_test=0,
                        dataset_type="synthetic", labels_path=str(tmp_path / "labels.npy"), gt_dir=None)
    return Evaluator(str(tmp_path / "test"), cfg, torch.device("cpu"))


def test_label_count_matches_windows(evaluator):
    assert len(evaluator.labels) == len(evaluator.dataset) == (10 - T) + (9 - T)


def test_single_stream_returns_valid_auc(evaluator):
    assert 0.0 <= evaluator.evaluate(pred_model=Predictor())["auc"] <= 1.0
    out = evaluator.evaluate(recon_model=Reconstructor(), flow_net=FakeFlow())
    assert set(out) == {"auc"} and 0.0 <= out["auc"] <= 1.0


def test_mixed_returns_all_aucs(evaluator):
    out = evaluator.evaluate(Predictor(), Reconstructor(), FakeFlow())
    assert set(out) == {"auc", "auc_pred", "auc_recon"}
    assert all(0.0 <= v <= 1.0 for v in out.values())


def test_requires_a_model_and_flow_net(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate()
    with pytest.raises(ValueError):
        evaluator.evaluate(recon_model=Reconstructor())
