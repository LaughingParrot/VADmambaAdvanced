"""Defensive runtime checks shared by the data pipeline and the trainer."""

import torch


def check_vram_allocation_safety(
    device: torch.device, required_bytes: int, safety_margin: float = 0.70
) -> tuple[bool, float]:
    """Whether ``required_bytes`` fits in ``safety_margin`` of the device's free memory.

    Returns ``(is_safe, free_mb)``. Non-CUDA devices are never considered safe.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, 0.0
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return required_bytes <= free_bytes * safety_margin, free_bytes / (1024 * 1024)


def all_finite(*tensors: torch.Tensor) -> bool:
    """True when every element of every tensor is finite (forces one host sync)."""
    return all(bool(torch.isfinite(t).all()) for t in tensors)


__all__ = ["all_finite", "check_vram_allocation_safety"]
