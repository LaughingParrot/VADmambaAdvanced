"""Frame-level evaluation of the frame-prediction (FP) and flow-reconstruction (FR) streams."""

import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils import data

from gpu_accelerator.ops import per_sample_mse, psnr_tensor
from model.flow import consecutive_flows
from preprocess.dataset import VideoClipDataset

from .labels import load_clip_labels
from .metrics import AUC, clip_level_fusion, clip_scores, macro_auc, mean_fusion


@dataclass
class EvaluationResult:
    """AUCs (as fractions) plus the per-clip scores they were computed from."""

    auc: float
    auc_pred: float | None = None
    auc_recon: float | None = None
    auc_mean_fusion: float | None = None  # label-free fusion (the Eq. 9 fusion uses test labels)
    auc_macro: float | None = None  # per-clip AUC averaged over clips, of the headline scores
    chosen: list[str] = field(default_factory=list)
    clip_names: list[str] = field(default_factory=list)
    pred_scores: list[np.ndarray] = field(default_factory=list)
    recon_scores: list[np.ndarray] = field(default_factory=list)
    fused_scores: list[np.ndarray] = field(default_factory=list)
    clip_labels: list[np.ndarray] = field(default_factory=list)

    def summary(self) -> str:
        parts = []
        if self.auc_pred is not None:
            parts.append(f"AUC_PRED {self.auc_pred * 100:.2f}%")
        if self.auc_recon is not None:
            parts.append(f"AUC_RECON {self.auc_recon * 100:.2f}%")
        if self.chosen:
            n_pred, n_recon = self.chosen.count("P"), self.chosen.count("R")
            parts.append(f"MIX AUC {self.auc * 100:.2f}% (clips P/R: {n_pred}/{n_recon}; label-chosen)")
        if self.auc_mean_fusion is not None:
            parts.append(f"MEAN-FUSION AUC {self.auc_mean_fusion * 100:.2f}% (label-free)")
        if self.auc_macro is not None:
            parts.append(f"macro AUC {self.auc_macro * 100:.2f}%")
        return " | ".join(parts)

    def save(self, path: str) -> None:
        """Store per-clip scores and labels as ``.npz`` (one array per clip and stream)."""
        arrays = {"auc": np.array(self.auc), "clip_names": np.array(self.clip_names)}
        if self.auc_pred is not None:
            arrays["auc_pred"] = np.array(self.auc_pred)
        if self.auc_recon is not None:
            arrays["auc_recon"] = np.array(self.auc_recon)
        if self.auc_mean_fusion is not None:
            arrays["auc_mean_fusion"] = np.array(self.auc_mean_fusion)
        if self.chosen:
            arrays["chosen"] = np.array(self.chosen)
        for kind in ("pred_scores", "recon_scores", "fused_scores", "clip_labels"):
            for name, values in zip(self.clip_names, getattr(self, kind), strict=False):  # [] if not scored
                arrays[f"{kind}/{name}"] = values
        np.savez(path, **arrays)


class Evaluator:
    """Scores the test split of a dataset with either stream or both (clip-level fusion)."""

    def __init__(self, test_folder: str, cfg, device: torch.device) -> None:
        self.cfg, self.device = cfg, device
        self.dataset = VideoClipDataset(test_folder, cfg.h, cfg.w, cfg.t_length)
        self.loader = data.DataLoader(
            self.dataset,
            batch_size=cfg.test_batch_size,
            shuffle=False,
            num_workers=cfg.num_workers_test,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        self.windows = self.dataset.windows_per_video()
        self.clip_labels = load_clip_labels(
            self.dataset.video_lengths(), cfg.t_length, cfg.get("labels_path"), cfg.get("gt_dir"),
            cfg.get("gt_mismatch", "error"),
        )
        for (name, count), labels in zip(self.windows.items(), self.clip_labels, strict=True):
            if len(labels) != count:
                raise ValueError(f"Clip '{name}': {len(labels)} labels for {count} evaluation windows")
        self.use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"

    @torch.no_grad()
    def _psnr_per_window(self, pred_model, recon_model, flow_net) -> tuple[np.ndarray | None, np.ndarray | None]:
        t = self.cfg.t_length
        pred_buf, recon_buf = [], []
        autocast = torch.autocast("cuda", dtype=torch.float16) if self.use_amp else nullcontext()
        start, total = time.time(), len(self.loader)
        log_every = max(1, total // 5)
        for k, imgs in enumerate(self.loader):
            imgs = imgs.to(self.device, non_blocking=True)
            if pred_model is not None:
                with autocast:
                    outputs, _ = pred_model(imgs[:, :3 * t])
                target = imgs[:, 3 * t:3 * (t + 1)]
                pred_buf.append(psnr_tensor(per_sample_mse((outputs.float() + 1) / 2, (target + 1) / 2)))
            if recon_model is not None:
                _, true_flow = consecutive_flows(flow_net, imgs, t)
                with autocast:
                    restored, _ = recon_model(true_flow)
                recon_buf.append(psnr_tensor(per_sample_mse((restored.float() + 1) / 2, (true_flow + 1) / 2)))
            if (k + 1) % log_every == 0 or k + 1 == total:
                rate = (k + 1) * self.loader.batch_size / (time.time() - start)
                print(f"    [Eval] batch {k + 1}/{total} ({rate:.1f} clips/s)", flush=True)
        def to_numpy(buf):  # one device-to-host transfer per stream
            return torch.cat(buf).double().cpu().numpy() if buf else None

        return to_numpy(pred_buf), to_numpy(recon_buf)

    def _split(self, values: np.ndarray) -> list[np.ndarray]:
        out, start = [], 0
        for count in self.windows.values():
            out.append(clip_scores(values[start:start + count]))
            start += count
        return out

    def evaluate(self, pred_model=None, recon_model=None, flow_net=None) -> EvaluationResult:
        """AUC of the given stream(s); with both streams the headline AUC is the fused one."""
        if pred_model is None and recon_model is None:
            raise ValueError("Provide at least one of pred_model / recon_model")
        if recon_model is not None and flow_net is None:
            raise ValueError("recon_model requires flow_net")

        models = [m for m in (pred_model, recon_model, flow_net) if m is not None]
        was_training = [m.training for m in models]
        for m in models:
            m.eval()
        try:
            pred_psnr, recon_psnr = self._psnr_per_window(pred_model, recon_model, flow_net)
        finally:
            for m, mode in zip(models, was_training, strict=True):
                m.train(mode)

        labels = np.concatenate(self.clip_labels)
        truth = np.expand_dims(1 - labels, 0)
        result = EvaluationResult(auc=float("nan"), clip_names=list(self.windows), clip_labels=self.clip_labels)
        if pred_psnr is not None:
            result.pred_scores = self._split(pred_psnr)
            result.auc_pred = AUC(np.concatenate(result.pred_scores), truth)
        if recon_psnr is not None:
            result.recon_scores = self._split(recon_psnr)
            result.auc_recon = AUC(np.concatenate(result.recon_scores), truth)
        if pred_psnr is not None and recon_psnr is not None:
            result.fused_scores, result.chosen = clip_level_fusion(
                result.pred_scores, result.recon_scores, self.clip_labels, self.cfg.dataset_type)
            result.auc = AUC(np.concatenate(result.fused_scores), truth)
            result.auc_mean_fusion = AUC(np.concatenate(mean_fusion(result.pred_scores, result.recon_scores)),
                                         truth)
            result.auc_macro = macro_auc(result.fused_scores, self.clip_labels)
        else:
            result.auc = result.auc_pred if pred_psnr is not None else result.auc_recon
            result.auc_macro = macro_auc(result.pred_scores or result.recon_scores, self.clip_labels)
        return result


__all__ = ["EvaluationResult", "Evaluator"]
