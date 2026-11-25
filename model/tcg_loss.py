"""Training objective of TCG-Mamba.

``L = L_p + L_gd + L_vq                      (VADMamba's frame-prediction loss, kept)
      + w_back (L_p + L_gd)(backward head)   (A7, training-only bidirectional prediction)
      + w_vgg  L_perceptual                  (D3, frozen ImageNet VGG16, training only)
      + w_flow ||flow_head - FlowNet2||^2    (D9, frozen FlowNet2-SD teacher, training only)``

``L_p`` can be weighted inside detector boxes (D9): ``w(x) = 1 + (object_weight - 1) * box(x)``,
renormalised to mean 1 so the loss scale does not depend on how much of the frame is covered.
Every external network here is used only to compute training losses; none runs at test time.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .loss_func import Gradient_Loss


class PerceptualLoss(nn.Module):
    """L1 distance between frozen VGG16 features after ReLU1_2 and ReLU2_2 (as in VADMamba++ Eq. 14).

    Inputs are BGR (or grey) in [-1, 1]; they are converted to RGB and ImageNet-normalised.
    """

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:9].eval()  # up to relu2_2
        for p in features.parameters():
            p.requires_grad_(False)
        self.slice1, self.slice2 = features[:4], features[4:9]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):  # the feature extractor always stays in eval mode
        return super().train(False)

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x = (x + 1) / 2
        x = x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x.flip(1)  # grey -> 3 channels; BGR -> RGB
        return (x - self.mean) / self.std

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        a, b = self._prep(prediction), self._prep(target)
        a1, b1 = self.slice1(a), self.slice1(b)
        return F.l1_loss(a1, b1) + F.l1_loss(self.slice2(a1), self.slice2(b1))


class TCGLoss(nn.Module):
    def __init__(self, out_channels: int, backward_weight: float = 0.5, perceptual_weight: float = 0.0,
                 flow_weight: float = 0.0, object_weight: float = 1.0) -> None:
        super().__init__()
        self.gradient = Gradient_Loss(out_channels)
        self.backward_weight = backward_weight
        self.perceptual_weight = perceptual_weight
        self.flow_weight = flow_weight
        self.object_weight = object_weight
        self.perceptual = PerceptualLoss() if perceptual_weight > 0 else None

    def _frame_terms(self, prediction, target, weight=None):
        sq = (prediction - target) ** 2
        l_p = (sq * weight).mean() if weight is not None else sq.mean()
        return l_p, self.gradient(prediction, target).mean()

    def forward(self, out: dict, batch: dict, flow_target: torch.Tensor | None = None):
        target = batch["target"]
        weight = None
        if self.object_weight > 1 and "objects" in batch:
            weight = 1 + (self.object_weight - 1) * batch["objects"]
            weight = weight / weight.mean(dim=(1, 2, 3), keepdim=True)
        pred = out["pred"].float()
        l_p, l_gd = self._frame_terms(pred, target, weight)
        vq = out["vq_loss"].float()
        parts = {"pred": l_p, "grad": l_gd, "vq": vq}
        total = l_p + l_gd + vq
        if self.backward_weight > 0 and "back" in out and "back" in batch:
            b_p, b_gd = self._frame_terms(out["back"].float(), batch["back"])
            parts["back"] = b_p + b_gd
            total = total + self.backward_weight * parts["back"]
        if self.perceptual is not None:
            parts["perceptual"] = self.perceptual(pred, target)
            total = total + self.perceptual_weight * parts["perceptual"]
        if self.flow_weight > 0 and flow_target is not None and "flow" in out:
            parts["flow"] = F.mse_loss(out["flow"].float(), flow_target)
            total = total + self.flow_weight * parts["flow"]
        parts["loss"] = total
        return total, parts


__all__ = ["PerceptualLoss", "TCGLoss"]
