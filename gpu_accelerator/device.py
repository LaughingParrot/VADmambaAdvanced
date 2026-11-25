"""Device selection and CUDA runtime configuration."""

import os

import torch

from tools.core.environment import is_login_node_environment


def is_gpu_available() -> bool:
    """CUDA is usable (and we are not on an unallocated Slurm login node)."""
    return not is_login_node_environment() and torch.cuda.is_available()


def setup_device(gpus: str | list[str] | None = None) -> torch.device:
    """Pick the execution device.

    ``gpus`` may be ``None`` (first visible GPU, else CPU), ``"cpu"``, a GPU index or
    a list of indices (exported as ``CUDA_VISIBLE_DEVICES``; call before CUDA is used).
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if gpus is not None:
        ids = [str(g) for g in (gpus if isinstance(gpus, (list, tuple)) else [gpus])]
        if len(ids) == 1 and ids[0].lower() == "cpu":
            return torch.device("cpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    return torch.device("cuda:0") if is_gpu_available() else torch.device("cpu")


def enable_hardware_acceleration(benchmark: bool = True, tf32: bool = False) -> None:
    """Enable cuDNN auto-tuning and, optionally, TF32 tensor-core math.

    TF32 trades float32 matmul/conv precision for speed on Ampere+ GPUs; it is off by
    default so results match the reference float32 implementation.
    """
    if not is_gpu_available():
        return
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def get_vram_mb() -> float:
    """Currently allocated CUDA memory in MB (0 without CUDA)."""
    return torch.cuda.memory_allocated() / (1024 * 1024) if is_gpu_available() else 0.0


def get_peak_vram_mb() -> float:
    """Peak allocated CUDA memory in MB since the last reset (0 without CUDA)."""
    return torch.cuda.max_memory_allocated() / (1024 * 1024) if is_gpu_available() else 0.0


def clear_cache() -> None:
    """Return cached, unused CUDA memory to the driver."""
    if is_gpu_available():
        torch.cuda.empty_cache()


def describe_device(device: torch.device) -> str:
    """Human-readable device summary for logs."""
    if device.type != "cuda":
        return "CPU"
    props = torch.cuda.get_device_properties(device)
    return f"{props.name} ({props.total_memory / 1024 ** 3:.1f} GB, CUDA {torch.version.cuda})"


__all__ = [
    "clear_cache",
    "describe_device",
    "enable_hardware_acceleration",
    "get_peak_vram_mb",
    "get_vram_mb",
    "is_gpu_available",
    "setup_device",
]
