"""Training objectives of VADMamba (paper Eq. 2-7).

* Frame prediction:   L_FP = L_p + L_vq + L_gd
* Flow reconstruction: L_FR = L_r + L_vq + L_sim + 0.01 * L_md
"""

import torch
from torch import nn

from gpu_accelerator.ops import ssim_tensor


class Gradient_Loss(nn.Module):
    """Gradient difference loss map (Eq. 4): ``|grad_x(I) - grad_x(I_hat)|^a + |grad_y(I) - grad_y(I_hat)|^a``.

    Returns the per-pixel map; average it to obtain the scalar loss.
    """

    def __init__(self, channels: int = 1, alpha: int = 1) -> None:
        super().__init__()
        self.alpha = alpha
        kernel = torch.tensor([[-1.0, 1.0]])
        self.register_buffer("filter_x", kernel.view(1, 1, 1, 2).repeat(1, channels, 1, 1))
        self.register_buffer("filter_y", kernel.view(1, 1, 2, 1).repeat(1, channels, 1, 1))

    def forward(self, gen_frames: torch.Tensor, gt_frames: torch.Tensor) -> torch.Tensor:
        pad = nn.functional.pad
        conv = nn.functional.conv2d
        filter_x = self.filter_x.to(gen_frames.dtype)
        filter_y = self.filter_y.to(gen_frames.dtype)
        gen_dx = conv(pad(gen_frames, (1, 0, 0, 0)), filter_x)
        gen_dy = conv(pad(gen_frames, (0, 0, 1, 0)), filter_y)
        gt_dx = conv(pad(gt_frames, (1, 0, 0, 0)), filter_x)
        gt_dy = conv(pad(gt_frames, (0, 0, 1, 0)), filter_y)
        grad_diff_x = torch.abs(gt_dx - gen_dx)
        grad_diff_y = torch.abs(gt_dy - gen_dy)
        return grad_diff_x ** self.alpha + grad_diff_y ** self.alpha


def Difference_loss(pred_diff: torch.Tensor, true_diff: torch.Tensor, epsilon: float = 1e-3) -> torch.Tensor:
    """Motion difference loss (Eq. 7): ``mean_b sqrt((||M_hat_b||_2 - ||M_b||_2)^2 + eps^2)``."""
    diff_pred = torch.norm(pred_diff, p=2, dim=(1, 2, 3))
    diff_true = torch.norm(true_diff, p=2, dim=(1, 2, 3))
    return torch.sqrt((diff_pred - diff_true) ** 2 + epsilon ** 2).mean()


class FramePredictionLoss(nn.Module):
    """``L_FP = L_p + L_vq + L_gd`` with mean-squared prediction error and mean gradient loss."""

    def __init__(self, channels: int = 3) -> None:
        super().__init__()
        self.gradient = Gradient_Loss(channels)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, vq_loss: torch.Tensor):
        l_p = torch.mean((prediction - target) ** 2)
        l_gd = torch.mean(self.gradient(prediction, target))
        total = l_p + vq_loss + l_gd
        return total, {"loss": total, "pred": l_p, "vq": vq_loss, "grad": l_gd}


class FlowReconstructionLoss(nn.Module):
    """``L_FR = L_r + L_vq + L_sim + w_md * L_md`` with ``L_sim = 1 - SSIM(O_t, O_hat_t)``.

    ``M_t = O_t - O_{t-1}`` and ``M_hat_t = O_hat_t - O_{t-1}`` (Eq. 7). SSIM uses the
    constants of the released implementation (data range 255).
    """

    def __init__(self, motion_weight: float = 0.01) -> None:
        super().__init__()
        self.motion_weight = motion_weight

    def forward(self, restored: torch.Tensor, true_flow: torch.Tensor, prev_flow: torch.Tensor,
                vq_loss: torch.Tensor):
        l_r = torch.mean((restored - true_flow) ** 2)
        l_sim = 1 - ssim_tensor(restored.float(), true_flow.float())
        l_md = Difference_loss(restored - prev_flow, true_flow - prev_flow)
        total = l_r + vq_loss + l_sim + self.motion_weight * l_md
        return total, {"loss": total, "recon": l_r, "vq": vq_loss, "ssim": l_sim, "motion": l_md}


GradientLoss = Gradient_Loss
motion_difference_loss = Difference_loss

__all__ = [
    "Difference_loss",
    "FlowReconstructionLoss",
    "FramePredictionLoss",
    "GradientLoss",
    "Gradient_Loss",
    "motion_difference_loss",
]
