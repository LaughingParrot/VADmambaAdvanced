"""Optimiser and learning-rate scheduler built from the config.

Defaults (``configs/dataset_configs.json.template``) reproduce the released settings:
AdamW (lr 2e-4, betas (0.9, 0.999), eps 1e-8, weight decay 1e-2) with
CosineAnnealingLR (T_max 30, eta_min 1e-5) stepped once per epoch.
"""

import torch


def build_optimizer(cfg, params) -> torch.optim.Optimizer:
    """``cfg.optimizer = {"name": <torch.optim class>, **kwargs}``."""
    spec = dict(cfg.optimizer)
    name = spec.pop("name")
    if not hasattr(torch.optim, name):
        raise ValueError(f"Unknown optimizer '{name}'")
    if "betas" in spec:
        spec["betas"] = tuple(spec["betas"])
    return getattr(torch.optim, name)(params, **spec)


def build_scheduler(cfg, optimizer: torch.optim.Optimizer):
    """``cfg.scheduler = {"name": <torch.optim.lr_scheduler class>, **kwargs}``; ``None`` disables it."""
    spec = dict(cfg.get("scheduler") or {})
    name = spec.pop("name", None)
    if name in (None, "none", "None"):
        return None
    if not hasattr(torch.optim.lr_scheduler, name):
        raise ValueError(f"Unknown scheduler '{name}'")
    return getattr(torch.optim.lr_scheduler, name)(optimizer, **spec)


__all__ = ["build_optimizer", "build_scheduler"]
