"""Two-stage VADMamba training: frame prediction (FP), then flow reconstruction (FR).

Following the paper, FP is trained first and FR afterwards with the best FP model
(the two tasks converge at different speeds, so they are not trained jointly).
``cfg.stages`` selects the stages to run; ``pretrained_pred`` / ``pretrained_recon``
supply a stream trained in an earlier run.

Model selection after every evaluation:
  * FP stage: frame-prediction AUC;
  * FR stage: clip-level fused AUC when an FP model is available, else FR AUC.
"""

import math
import os
import time
from contextlib import nullcontext

import torch
from torch import nn

from evaluate.evaluator import EvaluationResult, Evaluator
from gpu_accelerator.device import get_peak_vram_mb
from model.checkpoint import build_flow_net, load_checkpoint_file, load_model_weights, save_checkpoint
from model.flow import consecutive_flows
from model.loss_func import FlowReconstructionLoss, FramePredictionLoss
from model.vadmamba import build_pred_model, build_recon_model, count_parameters
from tools.core.paths import stage_checkpoint

from .optim import build_optimizer, build_scheduler

STAGES = ("pred", "recon")


class Trainer:
    def __init__(self, cfg, device: torch.device, train_loader, evaluator: Evaluator | None, models_dir: str) -> None:
        stages = list(cfg.stages)
        unknown = [s for s in stages if s not in STAGES]
        if not stages or unknown or len(set(stages)) != len(stages):
            raise ValueError(f"stages must be a non-empty subset of {STAGES} without repeats, got {stages}")
        if stages == ["recon", "pred"]:
            raise ValueError("Train 'pred' before 'recon' (the FR stage is selected with the best FP model)")
        self.cfg, self.device, self.stages = cfg, device, stages
        self.train_loader, self.evaluator, self.models_dir = train_loader, evaluator, models_dir
        os.makedirs(models_dir, exist_ok=True)

        needs_pred = "pred" in stages or cfg.get("pretrained_pred")
        needs_recon = "recon" in stages or cfg.get("pretrained_recon")
        allow_pickle = bool(cfg.get("allow_pickle", False))
        self.pred_model = build_pred_model(cfg).to(device) if needs_pred else None
        self.recon_model = build_recon_model(cfg).to(device) if needs_recon else None
        self.flow_net = build_flow_net(cfg.get("flownet_weights"), device, allow_pickle) if needs_recon else None

        # streams usable for evaluation before their own stage runs
        self.available: set[str] = set()
        if cfg.get("pretrained_pred"):
            load_model_weights(self.pred_model, cfg.pretrained_pred, device, allow_pickle)
            self.available.add("pred")
        if cfg.get("pretrained_recon"):
            load_model_weights(self.recon_model, cfg.pretrained_recon, device, allow_pickle)
            self.available.add("recon")

        self.fp_loss = FramePredictionLoss(cfg.c).to(device)
        self.fr_loss = FlowReconstructionLoss(motion_weight=cfg.get("motion_weight", 0.01)).to(device)
        self.use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"
        self.history: list[dict] = []

    # ------------------------------------------------------------------ public
    def fit(self) -> dict[str, float]:
        """Run every configured stage; return the best selection AUC of each."""
        best: dict[str, float] = {}
        for stage in self.stages:
            best[stage] = self._run_stage(stage)
            if stage == "pred":
                best_path = stage_checkpoint(self.models_dir, "pred", "best")
                if os.path.isfile(best_path):
                    load_model_weights(self.pred_model, best_path, self.device)
                    print(f"Loaded best FP model ({best_path}) for the following stage", flush=True)
            self.available.add(stage)
            print("-" * 100, flush=True)
        print("Training is finished", flush=True)
        return best

    # ----------------------------------------------------------------- helpers
    def _model(self, stage: str) -> nn.Module:
        return self.pred_model if stage == "pred" else self.recon_model

    def _evaluate(self, stage: str) -> tuple[float, EvaluationResult]:
        """Evaluate every usable stream; return the stage's selection AUC and the full result."""
        use_pred = stage == "pred" or "pred" in self.available
        use_recon = stage == "recon" or "recon" in self.available
        result = self.evaluator.evaluate(
            pred_model=self.pred_model if use_pred else None,
            recon_model=self.recon_model if use_recon else None,
            flow_net=self.flow_net if use_recon else None,
        )
        if stage == "pred":
            metric = result.auc_pred
        else:
            metric = result.auc if use_pred else result.auc_recon
        return metric, result

    def _step(self, stage: str, model: nn.Module, imgs: torch.Tensor):
        t = self.cfg.t_length
        autocast = torch.autocast("cuda", dtype=torch.float16) if self.use_amp else nullcontext()
        if stage == "pred":
            with autocast:
                outputs, z_loss = model(imgs[:, :3 * t])
            target = imgs[:, 3 * t:3 * (t + 1)]
            return self.fp_loss(outputs.float(), target, z_loss.float())
        prev_flow, true_flow = consecutive_flows(self.flow_net, imgs, t)
        with autocast:
            restored, z_loss = model(true_flow)
        return self.fr_loss(restored.float(), true_flow, prev_flow, z_loss.float())

    def _payload(self, stage, model, optimizer, scheduler, scaler, epoch, best_auc, epoch_auc, stale, stopped_early):
        return {
            "stage": stage,
            "epoch": epoch,
            "stopped_early": stopped_early,
            "best_auc": best_auc,
            "epoch_auc": epoch_auc,
            "epochs_without_improvement": stale,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(),
            "config": self.cfg.to_dict(),
        }

    def _resume(self, stage, model, optimizer, scheduler, scaler) -> tuple[int, float, int, bool]:
        """Restore ``<stage>_last.pth`` when ``cfg.resume`` is set: (start_epoch, best_auc, stale, stopped_early)."""
        path = stage_checkpoint(self.models_dir, stage, "last")
        if not (self.cfg.get("resume") and os.path.isfile(path)):
            return 0, 0.0, 0, False
        ckpt = load_checkpoint_file(path, map_location=self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        print(f"Resumed {stage} stage from {path} (epoch {ckpt['epoch']}, best AUC {ckpt['best_auc'] * 100:.2f}%)",
              flush=True)
        return int(ckpt["epoch"]), float(ckpt["best_auc"]), int(ckpt["epochs_without_improvement"]), bool(
            ckpt.get("stopped_early", False))

    # ------------------------------------------------------------------ stages
    def _run_stage(self, stage: str) -> float:
        cfg, model = self.cfg, self._model(stage)
        optimizer = build_optimizer(cfg, model.parameters())
        scheduler = build_scheduler(cfg, optimizer)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        start_epoch, best_auc, stale, stopped_early = self._resume(stage, model, optimizer, scheduler, scaler)
        name = "Pred" if stage == "pred" else "Recon"
        print(f"=== {name} stage: {count_parameters(model) / 1e6:.2f}M parameters, "
              f"epochs {start_epoch + 1}..{cfg.epochs}, AMP {'on' if self.use_amp else 'off'} ===", flush=True)
        if stopped_early:
            print(f"{name} stage stopped early in a previous run; skipping", flush=True)
            return best_auc
        if start_epoch >= cfg.epochs:
            print(f"{name} stage already trained for {start_epoch} epochs; skipping", flush=True)
            return best_auc

        for epoch in range(start_epoch, cfg.epochs):
            epoch_start = time.time()
            components = self._train_epoch(stage, model, optimizer, scaler, epoch)
            if scheduler is not None:
                scheduler.step()

            print("-" * 40)
            print(f"{name} Epoch: {epoch + 1}")
            print(" / ".join(f"{k}: {v:.6f}" for k, v in components.items()))
            print("-" * 40, flush=True)

            epoch_auc = float("nan")
            evaluate_now = self.evaluator is not None and (
                (epoch + 1) % cfg.get("eval_every", 1) == 0 or epoch + 1 == cfg.epochs)
            if evaluate_now:
                epoch_auc, result = self._evaluate(stage)
                print(f"  {result.summary()}", flush=True)
                if epoch_auc > best_auc:
                    best_auc, stale = epoch_auc, 0
                    save_checkpoint(self._payload(stage, model, optimizer, scheduler, scaler, epoch + 1, best_auc,
                                                  epoch_auc, stale, False),
                                    stage_checkpoint(self.models_dir, stage, "best"))
                else:
                    stale += 1
                    print("Score drop! Model not saved", flush=True)
            stop_early = bool(cfg.get("early_stop")) and stale >= cfg.patience
            save_checkpoint(self._payload(stage, model, optimizer, scheduler, scaler, epoch + 1, best_auc, epoch_auc,
                                          stale, stop_early),
                            stage_checkpoint(self.models_dir, stage, "last"))
            self.history.append({"stage": stage, "epoch": epoch + 1, "auc": epoch_auc, **components})
            print(f"With {epoch + 1} epochs, auc score is: {epoch_auc}, best score is: {best_auc}, "
                  f"used time: {time.time() - epoch_start:.1f}s, lr: {optimizer.param_groups[0]['lr']:.2e}, "
                  f"peak VRAM: {get_peak_vram_mb():.0f} MB\n", flush=True)
            if stop_early:
                print(f"Early stopping: no improvement for {cfg.patience} evaluations", flush=True)
                break
        return best_auc

    def _train_epoch(self, stage: str, model: nn.Module, optimizer, scaler, epoch: int) -> dict[str, float]:
        model.train()
        total = len(self.train_loader)
        log_every = max(1, total // 10)
        sums: dict[str, float] = {}
        steps, skipped, start = 0, 0, time.time()
        for batch_idx, imgs in enumerate(self.train_loader):
            imgs = imgs.to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = self._step(stage, model, imgs)
            values = {k: float(v.detach()) for k, v in parts.items()}
            if not math.isfinite(values["loss"]):
                skipped += 1
                print(f"  [Warning] non-finite loss at epoch {epoch + 1} batch {batch_idx + 1}; step skipped",
                      flush=True)
                continue
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            steps += 1
            for k, v in values.items():
                sums[k] = sums.get(k, 0.0) + v
            if (batch_idx + 1) % log_every == 0 or batch_idx + 1 == total:
                rate = (batch_idx + 1) / max(time.time() - start, 1e-6)
                print(f"  Epoch {epoch + 1} [{batch_idx + 1}/{total}] loss {values['loss']:.6f} | {rate:.2f} batch/s",
                      flush=True)
        if steps == 0:
            raise RuntimeError(f"No valid training step in epoch {epoch + 1} ({skipped} non-finite, {total} batches)")
        return {k: v / steps for k, v in sums.items()}


__all__ = ["STAGES", "Trainer"]
