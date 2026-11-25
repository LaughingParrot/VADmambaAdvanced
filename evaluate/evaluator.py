"""Frame-level anomaly evaluation of the prediction and flow-reconstruction streams."""

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics
from torch.utils import data

from evaluate.labels import load_window_labels
from evaluate.metrics import AUC, multi_future_frames_to_scores, normalize_score_list_gel, psnr
from model.flow import consecutive_flows
from preprocess.dataset import VideoClipDataset


def _video_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC of one video (anomalies are the negative class, as in the frame-level protocol).

    Returns NaN when the video contains a single class, where AUC is undefined.
    """
    y_true = 1 - labels
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = metrics.roc_curve(y_true, scores, pos_label=1)
    return metrics.auc(fpr, tpr)


class Evaluator:
    """Score a test split with the prediction model, the flow-reconstruction model, or both.

    * prediction only -> PSNR of the predicted next frame;
    * reconstruction only -> PSNR of the reconstructed optical flow;
    * both -> per video, keep the stream with the higher AUC (prediction when its AUC is
      NaN, except on Avenue), as in the reference implementation.
    """

    def __init__(self, test_folder: str, cfg, device: torch.device) -> None:
        self.cfg, self.device = cfg, device
        self.dataset = VideoClipDataset(test_folder, cfg.h, cfg.w, cfg.t_length)
        self.loader = data.DataLoader(
            self.dataset,
            batch_size=cfg.test_batch_size,
            shuffle=False,
            num_workers=cfg.num_workers_test,
            drop_last=False,
        )
        self.windows = self.dataset.windows_per_video()
        video_lengths = {n: v["length"] for n, v in self.dataset.videos.items()}
        self.labels = load_window_labels(
            video_lengths,
            cfg.t_length,
            getattr(cfg, "labels_path", None),
            getattr(cfg, "gt_dir", None),
            getattr(cfg, "gt_mismatch", "error"),
        )
        if len(self.labels) != len(self.dataset):
            raise ValueError(f"{len(self.labels)} labels for {len(self.dataset)} evaluation windows")

    @torch.no_grad()
    def _window_errors(self, pred_model, recon_model, flow_net) -> tuple[list[float], list[float]]:
        """Per-window MSE (in [0, 1] range) for the prediction and reconstruction streams."""
        mse = nn.MSELoss(reduction="none")
        t = self.cfg.t_length
        pred_errors: list[float] = []
        recon_errors: list[float] = []
        for imgs in self.loader:
            imgs = imgs.to(self.device)
            if pred_model is not None:
                outputs, _ = pred_model(imgs[:, : 3 * t])
                target = imgs[:, 3 * t :]
                pred_errors.append(torch.mean(mse((outputs + 1) / 2, (target + 1) / 2)).item())
            if recon_model is not None:
                _, true_flow = consecutive_flows(flow_net, imgs, t)
                restored, _ = recon_model(true_flow)
                recon_errors.append(torch.mean(mse((restored + 1) / 2, (true_flow + 1) / 2)).item())
        return pred_errors, recon_errors

    def _per_video_scores(self, errors: list[float]) -> list[np.ndarray]:
        scores, start = [], 0
        for count in self.windows.values():
            video_psnr = [psnr(e) for e in errors[start : start + count]]
            scores.append(multi_future_frames_to_scores(np.array(normalize_score_list_gel(video_psnr))))
            start += count
        return scores

    def evaluate(self, pred_model=None, recon_model=None, flow_net=None) -> dict[str, float]:
        """Return AUCs: ``auc`` (headline), plus ``auc_pred`` / ``auc_recon`` when both streams run."""
        if pred_model is None and recon_model is None:
            raise ValueError("Provide at least one of pred_model / recon_model")
        if recon_model is not None and flow_net is None:
            raise ValueError("recon_model requires flow_net")
        for m in (pred_model, recon_model, flow_net):
            if m is not None:
                m.eval()

        pred_errors, recon_errors = self._window_errors(pred_model, recon_model, flow_net)
        truth = np.expand_dims(1 - self.labels, 0)

        if recon_model is None:
            return {"auc": AUC(np.concatenate(self._per_video_scores(pred_errors)), truth)}
        if pred_model is None:
            return {"auc": AUC(np.concatenate(self._per_video_scores(recon_errors)), truth)}

        pred_scores = self._per_video_scores(pred_errors)
        recon_scores = self._per_video_scores(recon_errors)
        mixed, start = [], 0
        for p, r, count in zip(pred_scores, recon_scores, self.windows.values()):
            video_labels = self.labels[start : start + count]
            acc_p, acc_r = _video_auc(video_labels, p), _video_auc(video_labels, r)
            keep_pred = acc_p >= acc_r or (np.isnan(acc_p) and self.cfg.dataset_type != "avenue")
            mixed.append(p if keep_pred else r)
            start += count
        return {
            "auc": AUC(np.concatenate(mixed), truth),
            "auc_pred": AUC(np.concatenate(pred_scores), truth),
            "auc_recon": AUC(np.concatenate(recon_scores), truth),
        }
