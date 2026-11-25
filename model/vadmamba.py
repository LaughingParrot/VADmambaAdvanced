"""VADMamba streams: frame prediction (FP) and optical-flow reconstruction (FR).

* FP: ``t`` consecutive RGB frames stacked on the channel axis -> the next frame.
* FR: the 2-channel optical flow of that next frame -> its reconstruction.

Both streams are VQ-MaU networks; only input/output channels and codebook size differ.
"""

from collections.abc import Sequence

import torch
from torch import nn

from .vq_mau import VQMaU

FLOW_CHANNELS = 2

_STAGE_DIMS = {
    4: ([64, 128, 256, 512], [512, 256, 128, 64]),
    3: ([64, 128, 256], [256, 128, 64]),
    2: ([64, 128], [128, 64]),
}


class VADMamba(nn.Module):
    """One VADMamba stream: ``(B, t_length * n_channel, H, W) -> (B, n_channel, H, W)`` plus VQ loss."""

    def __init__(
        self,
        t_length: int = 3,
        n_channel: int = 3,
        depths: Sequence[int] = (1, 1, 1, 1),
        depths_decoder: Sequence[int] = (1, 1, 1, 1),
        num_embeddings: int = 50,
        drop_path_rate: float = 0.2,
        recon: bool = False,
    ) -> None:
        super().__init__()
        if len(depths) not in _STAGE_DIMS:
            raise ValueError(f"depths must have 2, 3 or 4 stages, got {list(depths)}")
        if len(depths_decoder) != len(depths):
            raise ValueError("depths and depths_decoder must have the same number of stages")
        dim_en, dim_de = _STAGE_DIMS[len(depths)]
        self.model = VQMaU(
            input_channels=t_length * n_channel,
            num_classes=n_channel,
            depths=list(depths),
            depths_decoder=list(depths_decoder),
            drop_path_rate=drop_path_rate,
            dims=dim_en,
            dims_decoder=dim_de,
            num_embeddings=num_embeddings,
            recon=recon,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(x)


vadm2 = VADMamba  # name used by the released implementation


def build_pred_model(cfg) -> VADMamba:
    """Frame-prediction stream for a config (``t_length``, ``c``, ``depths``, ``pred_embeddings``)."""
    depths = list(cfg.depths)
    return VADMamba(cfg.t_length, cfg.c, depths=depths, depths_decoder=list(cfg.get("depths_decoder") or depths),
                    num_embeddings=cfg.pred_embeddings, drop_path_rate=cfg.drop_path_rate)


def build_recon_model(cfg) -> VADMamba:
    """Flow-reconstruction stream: one 2-channel flow field in and out (``recon_embeddings`` codes)."""
    depths = list(cfg.depths)
    return VADMamba(1, FLOW_CHANNELS, depths=depths, depths_decoder=list(cfg.get("depths_decoder") or depths),
                    num_embeddings=cfg.recon_embeddings, drop_path_rate=cfg.drop_path_rate)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = ["FLOW_CHANNELS", "VADMamba", "build_pred_model", "build_recon_model", "count_parameters", "vadm2"]
