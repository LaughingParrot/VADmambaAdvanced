"""Device selection helpers."""

import os
from collections.abc import Sequence

import torch


def configure_gpus(gpus: Sequence[str] | None) -> None:
    """Restrict visible CUDA devices (PCI bus order). Defaults to GPU 0.

    Must be called before CUDA is initialised.
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus) if gpus else "0"


def get_device() -> torch.device:
    """Return the CUDA device when available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
