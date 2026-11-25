"""Two-stage trainer: future-frame prediction, then optical-flow reconstruction.

``cfg.task`` selects the stages (same numbering as the reference implementation):
    0  prediction only
    1  reconstruction only
    2  prediction, then reconstruction (the full model)
    3  reconstruction on top of a pretrained prediction model (``pretrained_pred``)
    4  prediction on top of a pretrained reconstruction model (``pretrained_recon``)
"""

import os
import time

import torch
from torch import nn
from torch.utils import data
from tqdm import tqdm

from evaluate.evaluator import Evaluator
from model.builder import (
    build_flow_net,
    build_pred_model,
    build_recon_model,
    load_checkpoint,
    save_checkpoint,
)
from model.flow import consecutive_flows
from model.loss_func import Difference_loss, Gradient_Loss, calculate_ssim
from preprocess.dataset import VideoClipDataset
from preprocess.resolver import resolve_split_folders
from train.optim import get_optimizer, get_scheduler, setting_config

# task -> (train prediction, train reconstruction)
STAGES = {0: (True, False), 1: (False, True), 2: (True, True), 3: (False, True), 4: (True, False)}


class Trainer:
    def __init__(self, cfg, device: torch.device, model_dir: str) -> None:
        if cfg.task not in STAGES:
            raise ValueError(f"task must be one of {sorted(STAGES)}, got {cfg.task}")
        self.cfg, self.device, self.model_dir = cfg, device, model_dir
        os.makedirs(model_dir, exist_ok=True)

        train_folder, test_folder = resolve_split_folders(cfg.dataset_path)
        train_set = VideoClipDataset(train_folder, cfg.h, cfg.w, cfg.t_length)
        self.train_loader = data.DataLoader(
            train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=True
        )
        self.evaluator = Evaluator(test_folder, cfg, device)

        self.pred_model = build_pred_model(cfg).to(device)
        self.recon_model = build_recon_model(cfg).to(device)
        self.flow_net = build_flow_net(cfg.flownet_weights, device)
        if cfg.task == 3:
            load_checkpoint(self.pred_model, cfg.pretrained_pred, device).eval()
        if cfg.task == 4:
            load_checkpoint(self.recon_model, cfg.pretrained_recon, device).eval()

        self.mse = nn.MSELoss(reduction="none")
        self.gradient_loss = Gradient_Loss(3).to(device)

    # ------------------------------------------------------------------ public
    def fit(self) -> dict[str, float]:
        """Run the stages selected by ``cfg.task``; return the best AUC of each trained stage."""
        train_pred, train_recon = STAGES[self.cfg.task]
        best: dict[str, float] = {}
        if train_pred:
            best["pred"] = self._run_stage("pred", self.pred_model, self._pred_step, "best_pred.pth")
            print("-" * 100)
        if train_recon:
            best["recon"] = self._run_stage("recon", self.recon_model, self._recon_step, "best_recon.pth")
        print("Training is finished")
        return best

    # ----------------------------------------------------------------- stages
    def _evaluate(self) -> float:
        """Headline AUC of the current models.

        Prediction-only and reconstruction-only tasks score their own stream; every
        multi-stream task scores the combined (mixed) model.
        """
        if self.cfg.task == 0:
            return self.evaluator.evaluate(pred_model=self.pred_model)["auc"]
        if self.cfg.task == 1:
            return self.evaluator.evaluate(recon_model=self.recon_model, flow_net=self.flow_net)["auc"]
        scores = self.evaluator.evaluate(self.pred_model, self.recon_model, self.flow_net)
        print(f"AUC_PRED: {scores['auc_pred'] * 100:.4f}%  AUC_RECON: {scores['auc_recon'] * 100:.4f}%  "
              f"MIX AUC: {scores['auc'] * 100:.4f}%")
        return scores["auc"]

    def _run_stage(self, stage: str, model: nn.Module, step_fn, ckpt_name: str) -> float:
        optimizer = get_optimizer(setting_config, model)
        scheduler = get_scheduler(setting_config, optimizer)
        best_auc, stale = 0.0, 0
        for epoch in tqdm(range(self.cfg.epochs), desc=stage):
            start = time.time()
            model.train()
            last: dict[str, float] = {}
            for imgs in self.train_loader:
                imgs = imgs.to(self.device)
                optimizer.zero_grad()
                loss, last = step_fn(model, imgs)
                loss.backward(retain_graph=True)
                optimizer.step()
            scheduler.step()

            print("-" * 40)
            print(f"{stage.capitalize()} Epoch: {epoch + 1}")
            print(" / ".join(f"{k}: {v:.6f}" for k, v in last.items()))
            print("-" * 40)

            auc = self._evaluate()
            if auc > best_auc:
                best_auc, stale = auc, 0
                save_checkpoint(model, os.path.join(self.model_dir, ckpt_name))
            else:
                stale += 1
                print("Score drop! Model not saved")
            print(f"With {epoch + 1} epochs, auc score is: {auc}, best score is: {best_auc}, "
                  f"used time: {time.time() - start:.1f}s\n", flush=True)
            if self.cfg.early_stop and stale >= self.cfg.patience:
                print(f"Early stopping after {epoch + 1} epochs without improvement")
                break
        return best_auc

    def _pred_step(self, model, imgs):
        t = self.cfg.t_length
        outputs, z_loss = model(imgs[:, : 3 * t])
        target = imgs[:, 3 * t:]
        pixel = torch.mean(self.mse(outputs, target))
        gradient = torch.mean(self.gradient_loss(outputs, target))
        loss = pixel + z_loss + gradient
        return loss, {"Loss": loss.item(), "Pred": pixel.item(), "Z_loss": z_loss.item(), "Grad": gradient.item()}

    def _recon_step(self, model, imgs):
        diff_flow, true_flow = consecutive_flows(self.flow_net, imgs, self.cfg.t_length)
        restored, z_loss = model(true_flow)
        pixel = torch.mean(self.mse(restored, true_flow))
        # As in the reference implementation the SSIM term is computed on detached NumPy
        # copies, so it appears in the loss value but carries no gradient.
        ssim_loss = 1 - calculate_ssim(restored.cpu().detach().numpy(), true_flow.cpu().detach().numpy()).to(self.device)
        diff = Difference_loss(restored - diff_flow, true_flow - diff_flow).to(self.device)
        loss = pixel + z_loss + diff * 0.01 + ssim_loss
        return loss, {"Loss": loss.item(), "Recon": pixel.item(), "Z_loss": z_loss.item(),
                      "Diff": diff.item(), "SSIM": ssim_loss.item()}
