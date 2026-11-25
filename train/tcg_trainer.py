"""Training of the TCG-Mamba extension with label-free model selection (P5).

Per epoch:
  1. train on the training part (random crops, jitter, optional training pseudo-anomalies);
  2. reset dead codebook entries (C4) and log the codebook perplexity;
  3. every ``eval_every`` epochs: fit the calibration on the normal-validation windows and choose
     scoring options on the selection pseudo-anomalies (:class:`evaluate.tcg_evaluator.TCGRunner`).

Model selection uses the **pseudo-anomaly AUC** of the fused score. Three failure modes are
monitored separately:
  * underfitting  -- normal-validation error high and flat;
  * overfitting   -- normal-validation error rises while training error falls -> early stopping
    after ``patience`` evaluations without a new best normal-validation error;
  * over-generalisation -- pseudo-anomaly AUC falls while normal-validation error still falls
    (the network starts predicting anomalies too) -> logged as a warning.
When a test split is given its AUC is printed **for reporting only**; it never influences a choice.
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext

import torch

from evaluate.tcg_evaluator import TCGRunner
from gpu_accelerator.device import get_peak_vram_mb
from model.checkpoint import build_flow_net, load_checkpoint_file, save_checkpoint
from model.tcg_loss import TCGLoss
from model.tcg_mamba import build_tcg_model
from model.vadmamba import count_parameters

from .optim import build_optimizer, build_scheduler

BEST, LAST, CALIBRATION, HISTORY = "tcg_best.pth", "tcg_last.pth", "tcg_calibration.json", "tcg_history.json"


class TCGTrainer:
    def __init__(self, cfg, device, train_loader, calib_loader, select_loader, models_dir,
                 test_loader=None, test_labels=None, ledger=None) -> None:
        self.cfg, self.device, self.t = cfg, device, cfg.tcg
        self.ledger = ledger  # logger.feature_ledger.FeatureLedger, optional
        self.train_loader, self.calib_loader, self.select_loader = train_loader, calib_loader, select_loader
        self.test_loader, self.test_labels = test_loader, test_labels
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        self.model = build_tcg_model(cfg).to(device)
        out_channels = 1 if self.t["target_mode"] == "grey" else 3
        self.loss = TCGLoss(out_channels, backward_weight=self.t["backward_weight"],
                            perceptual_weight=self.t["perceptual_weight"],
                            flow_weight=self.t["flow_teacher_weight"],
                            object_weight=self.t["object_weight"]).to(device)
        self.flow_net = None
        if self.t["flow_teacher_weight"] > 0:
            self.flow_net = build_flow_net(cfg.get("flownet_weights"), device, bool(cfg.get("allow_pickle")))
        self.runner = TCGRunner(self.model, cfg, device)
        self.use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"
        self.history: list[dict] = []

    # ---------------------------------------------------------------- steps
    def _flow_target(self, batch: dict) -> torch.Tensor | None:
        if self.flow_net is None or "rgb_pair" not in batch:
            return None
        with torch.no_grad():
            return self.flow_net(batch["rgb_pair"].to(self.device) * 255.0) / 255.0

    def _train_epoch(self, optimizer, scaler, epoch: int) -> dict[str, float]:
        self.model.train()
        autocast = torch.autocast("cuda", dtype=torch.float16) if self.use_amp else nullcontext()
        sums: dict[str, float] = {}
        steps, total, start = 0, len(self.train_loader), time.time()
        log_every = max(1, total // 10)
        for i, batch in enumerate(self.train_loader):
            batch = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                out = self.model(batch["frames"], batch["origin"], batch.get("motion"))
            loss, parts = self.loss(out, batch, self._flow_target(batch))
            values = {k: float(v.detach()) for k, v in parts.items()}
            values["perplexity"] = float(out["perplexity"])
            if not math.isfinite(values["loss"]):
                print(f"  [Warning] non-finite loss at epoch {epoch + 1} batch {i + 1}; step skipped", flush=True)
                continue
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            steps += 1
            for k, v in values.items():
                sums[k] = sums.get(k, 0.0) + v
            if (i + 1) % log_every == 0 or i + 1 == total:
                print(f"  Epoch {epoch + 1} [{i + 1}/{total}] loss {values['loss']:.5f} | "
                      f"{(i + 1) / max(time.time() - start, 1e-6):.2f} batch/s", flush=True)
        if steps == 0:
            raise RuntimeError(f"No valid training step in epoch {epoch + 1}")
        return {k: v / steps for k, v in sums.items()}

    # ------------------------------------------------------------ checkpoints
    def _save(self, name, optimizer, scheduler, scaler, epoch, state):
        save_checkpoint({
            "epoch": epoch, "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(), "state": state, "config": self.cfg.to_dict(),
        }, os.path.join(self.models_dir, name))

    def _resume(self, optimizer, scheduler, scaler) -> tuple[int, dict]:
        path = os.path.join(self.models_dir, LAST)
        if not (self.cfg.get("resume") and os.path.isfile(path)):
            return 0, {}
        ckpt = load_checkpoint_file(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        hist = os.path.join(self.models_dir, HISTORY)
        if os.path.isfile(hist):
            with open(hist, encoding="utf-8") as f:
                self.history = json.load(f)
        print(f"Resumed TCG training from {path} (epoch {ckpt['epoch']})", flush=True)
        return int(ckpt["epoch"]), dict(ckpt.get("state") or {})

    # ------------------------------------------------------------------ fit
    def fit(self) -> dict:
        cfg = self.cfg
        optimizer = build_optimizer(cfg, self.model.parameters())
        scheduler = build_scheduler(cfg, optimizer)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        start_epoch, state = self._resume(optimizer, scheduler, scaler)
        state = {"best_pseudo_auc": -1.0, "best_val_mse": float("inf"), "stale": 0, "stopped": False, **state}
        print(f"=== TCG-Mamba: {count_parameters(self.model) / 1e6:.2f}M parameters "
              f"(stem {count_parameters(self.model.stem) / 1e3:.1f}k), epochs {start_epoch + 1}..{cfg.epochs} ===",
              flush=True)
        if state["stopped"]:
            print("Training stopped early in a previous run; nothing to do", flush=True)
            return state

        for epoch in range(start_epoch, cfg.epochs):
            t0 = time.time()
            parts = self._train_epoch(optimizer, scaler, epoch)
            reset = self.model.vq.reset_dead_codes() if self.t["vq_dead_code_reset"] else 0
            if scheduler is not None:
                scheduler.step()
            record = {"epoch": epoch + 1, **{f"train_{k}": v for k, v in parts.items()}, "dead_codes_reset": reset}

            evaluate_now = (epoch + 1) % cfg.get("eval_every", 1) == 0 or epoch + 1 == cfg.epochs
            if evaluate_now:
                cal = self.runner.fit_calibration(self.calib_loader, self.select_loader)
                rep = cal.report
                record.update({"val_mse": rep["normal_val_mse"], "val_mse_cv": rep["normal_val_mse_cv"],
                               "pseudo_auc": rep["fused_pseudo_auc"], "pseudo_auc_by_kind": rep["pseudo_auc_by_kind"],
                               "admitted": cal.admitted, "k": dict(cal.k)})
                print(f"  normal-val MSE {rep['normal_val_mse']:.6f} (cv {rep['normal_val_mse_cv']:.3f}) | "
                      f"pseudo-AUC {rep['fused_pseudo_auc'] * 100:.2f}% {rep['pseudo_auc_by_kind']} | "
                      f"components {cal.admitted} k {cal.k}", flush=True)
                if self.test_loader is not None:
                    test = self.runner.evaluate(self.test_loader, self.test_labels, cal)
                    record.update({"test_micro": test["micro"], "test_macro": test["macro"],
                                   "test_causal": test["causal"]})
                    print(f"  [report only, not used for selection] test AUC micro {test['micro'] * 100:.2f}% "
                          f"macro {test['macro'] * 100:.2f}% causal {test['causal'] * 100:.2f}%", flush=True)
                prev = [h for h in self.history if "val_mse" in h]
                if prev and rep["fused_pseudo_auc"] < prev[-1]["pseudo_auc"] - 0.01 \
                        and rep["normal_val_mse"] < prev[-1]["val_mse"]:
                    print("  [Warning] pseudo-anomaly AUC fell while normal-validation error fell: "
                          "possible over-generalisation", flush=True)
                if self.ledger is not None:
                    self.ledger.log("eval", {k: v for k, v in record.items() if k not in ("admitted", "k")},
                                    epoch=epoch + 1, admitted=list(cal.admitted), k=dict(cal.k))
                if rep["fused_pseudo_auc"] > state["best_pseudo_auc"]:
                    state["best_pseudo_auc"] = rep["fused_pseudo_auc"]
                    state["best_record"] = {k: v for k, v in record.items() if k not in ("admitted", "k")}
                    state["best_selection"] = {"admitted": list(cal.admitted), "k": dict(cal.k)}
                    self._save(BEST, optimizer, scheduler, scaler, epoch + 1, state)
                    with open(os.path.join(self.models_dir, CALIBRATION), "w", encoding="utf-8") as f:
                        json.dump(cal.to_dict(), f)
                    print(f"  New best pseudo-AUC; saved {BEST} and {CALIBRATION}", flush=True)
                if rep["normal_val_mse"] < state["best_val_mse"]:
                    state["best_val_mse"], state["stale"] = rep["normal_val_mse"], 0
                else:
                    state["stale"] += 1
            stop = bool(self.t["early_stop"]) and state["stale"] >= self.t["patience"]
            state["stopped"] = stop
            self._save(LAST, optimizer, scheduler, scaler, epoch + 1, state)
            record["seconds"] = time.time() - t0
            record["peak_vram_mb"] = get_peak_vram_mb()
            self.history.append(record)
            with open(os.path.join(self.models_dir, HISTORY), "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=1, default=float)
            print(" / ".join(f"{k}: {v:.5f}" for k, v in parts.items()) + f" | dead codes reset {reset} | "
                  f"{record['seconds']:.0f}s", flush=True)
            if stop:
                print(f"Early stopping: normal-validation error did not improve for {self.t['patience']} "
                      f"evaluations (overfitting control)", flush=True)
                break
        if self.ledger is not None and state.get("best_record"):
            best = state["best_record"]
            self.ledger.log("train", {**best, "params_m": count_parameters(self.model) / 1e6,
                                      "epochs_run": len(self.history)},
                            epoch=best["epoch"], **state.get("best_selection", {}))
            print(f"Logged the selected epoch ({best['epoch']}) to {self.ledger.path}", flush=True)
        return state


__all__ = ["BEST", "CALIBRATION", "HISTORY", "LAST", "TCGTrainer"]
