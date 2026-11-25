"""Device-agnostic tensor operations used by the losses and the evaluator."""

import torch
import torch.nn.functional as F

# Gaussian windows keyed by (size, sigma, channels, device, dtype)
_GAUSSIAN_WINDOWS: dict[tuple, torch.Tensor] = {}


def per_sample_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error of each sample over all non-batch dimensions -> shape ``(B,)``."""
    return ((prediction - target) ** 2).flatten(1).mean(dim=1)


def psnr_tensor(mse: torch.Tensor) -> torch.Tensor:
    """PSNR (dB) for signals with peak value 1: ``10 * log10(1 / mse)``."""
    return 10.0 * torch.log10(1.0 / mse)


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    key = (size, sigma, channels, device, dtype)
    if key not in _GAUSSIAN_WINDOWS:
        coords = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window = torch.outer(g, g).to(device=device, dtype=dtype)
        _GAUSSIAN_WINDOWS[key] = window.expand(channels, 1, size, size).contiguous()
    return _GAUSSIAN_WINDOWS[key]


def ssim_tensor(
    img1: torch.Tensor,
    img2: torch.Tensor,
    data_range: float = 255.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Differentiable mean SSIM over ``(B, C, H, W)`` tensors.

    Matches the reference implementation (MATLAB-style SSIM: Gaussian window 11 / 1.5,
    statistics on the valid region only, ``C1=(0.01 L)^2``, ``C2=(0.03 L)^2``), averaged
    over channels and samples. ``data_range`` defaults to 255 as in the released code.
    """
    if img1.shape != img2.shape:
        raise ValueError(f"SSIM inputs differ in shape: {tuple(img1.shape)} vs {tuple(img2.shape)}")
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    channels = img1.size(1)
    window = _gaussian_window(window_size, sigma, channels, img1.device, img1.dtype)

    def blur(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, window, groups=channels)  # valid region, like filter2D + crop

    mu1, mu2 = blur(img1), blur(img2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = blur(img1 * img1) - mu1_sq
    sigma2_sq = blur(img2 * img2) - mu2_sq
    sigma12 = blur(img1 * img2) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


__all__ = ["per_sample_mse", "psnr_tensor", "ssim_tensor"]
