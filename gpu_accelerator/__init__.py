"""Device management and device-agnostic tensor operations."""

from .device import (
    clear_cache,
    describe_device,
    enable_hardware_acceleration,
    get_peak_vram_mb,
    get_vram_mb,
    is_gpu_available,
    setup_device,
)
from .ops import per_sample_mse, psnr_tensor, ssim_tensor

__all__ = [
    "clear_cache",
    "describe_device",
    "enable_hardware_acceleration",
    "get_peak_vram_mb",
    "get_vram_mb",
    "is_gpu_available",
    "per_sample_mse",
    "psnr_tensor",
    "setup_device",
    "ssim_tensor",
]
