"""TCG-Mamba: Temporal-scan, Calibrated, Gray-to-RGB Mamba (the grey-input extension).

The network keeps VADMamba's VQ-MaU body (NVSS encoder/decoder stages with patch merging /
expanding, additive skips and a VQ bottleneck) and changes what goes in and what comes out:

* input  -- a dense context of ``T`` past frames ``(B, T, C_in, H, W)``, grey by default
  (``C_in = 1``), entering through :class:`~model.temporal_stem.TemporalScanStem` (B4, B2, B5)
  or the baseline channel-stacking stem;
* absolute token positions (D1) so crop training keeps the "where" prior;
* optional codec motion vectors of the last transition, added to the stem tokens (B3);
* bottleneck -- :class:`~model.quantizer.VectorQuantizer` with the straight-through estimator,
  dead-code reset and per-region codebooks (C4, C13);
* heads -- the next frame (RGB or grey, A4); optionally the frame *before* the context
  (training-only backward prediction, A7) and the optical flow of the next transition
  (training-only FlowNet2 teacher, D9). Only the next-frame head is used at test time.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Final_PatchExpand2D, PatchExpand2D, PatchMerging2D, VSSLayer, VSSLayer_up
from .quantizer import VectorQuantizer
from .temporal_stem import ChannelStackStem, PositionEncoding, TemporalScanStem
from .vq_mau import VSSM

STAGE_DIMS = {
    4: ([64, 128, 256, 512], [512, 256, 128, 64]),
    3: ([64, 128, 256], [256, 128, 64]),
    2: ([64, 128], [128, 64]),
}
PATCH = 4


class _Head(nn.Module):
    """4x patch expansion + 1x1 projection: ``(B, h, w, dim) -> (B, out, 4h, 4w)``."""

    def __init__(self, dim: int, out_channels: int) -> None:
        super().__init__()
        self.up = Final_PatchExpand2D(dim=dim, dim_scale=4, norm_layer=nn.LayerNorm)
        self.proj = nn.Conv2d(dim // 4, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.up(x).permute(0, 3, 1, 2))


class TCGMamba(nn.Module):
    def __init__(
        self,
        context: int = 16,
        in_channels: int = 1,
        out_channels: int = 3,
        frame_hw: tuple[int, int] = (256, 256),
        depths: Sequence[int] = (1, 1, 1, 1),
        depths_decoder: Sequence[int] | None = None,
        num_embeddings: int = 50,
        drop_path_rate: float = 0.2,
        drop_rate: float = 0.1,
        d_state: int = 16,
        stem: str = "tss",
        stem_strides: Sequence[int] = (2,),
        stem_use_diff: bool = True,
        stem_dim: int = 32,
        position: bool = True,
        motion_vectors: bool = False,
        vq_straight_through: bool = True,
        vq_regions: int = 2,
        backward_head: bool = True,
        flow_head: bool = False,
    ) -> None:
        super().__init__()
        depths = list(depths)
        depths_decoder = list(depths_decoder or depths)
        if len(depths) not in STAGE_DIMS or len(depths_decoder) != len(depths):
            raise ValueError(f"depths must have 2-4 stages and match depths_decoder, got {depths}/{depths_decoder}")
        dims, dims_decoder = STAGE_DIMS[len(depths)]
        self.context, self.in_channels, self.out_channels = context, in_channels, out_channels
        self.frame_hw = tuple(frame_hw)
        self.num_layers = len(depths)
        self.bottleneck_stride = PATCH * 2 ** (self.num_layers - 1)

        # encoder / decoder exactly as VQ-MaU (VSSM)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_dec = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]
        self.layers = nn.ModuleList(
            VSSLayer(dim=dims[i], depth=depths[i], d_state=d_state, drop=drop_rate, attn_drop=0.0,
                     drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])], norm_layer=nn.LayerNorm,
                     downsample=PatchMerging2D if i < self.num_layers - 1 else None)
            for i in range(self.num_layers))
        self.layers_up = nn.ModuleList(
            VSSLayer_up(dim=dims_decoder[i], depth=depths_decoder[i], d_state=d_state, drop=drop_rate,
                        attn_drop=0.0, drop_path=dpr_dec[sum(depths_decoder[:i]):sum(depths_decoder[:i + 1])],
                        norm_layer=nn.LayerNorm, upsample=PatchExpand2D if i != 0 else None)
            for i in range(self.num_layers))
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.head = _Head(dims_decoder[-1], out_channels)
        self.back_head = _Head(dims_decoder[-1], out_channels) if backward_head else None
        self.flow_head = _Head(dims_decoder[-1], 2) if flow_head else None
        self.apply(VSSM._init_weights)

        # extension modules keep their own initialisation
        self.vq = VectorQuantizer(num_embeddings, dims[-1], beta=0.25, straight_through=vq_straight_through,
                                  regions=vq_regions, track_usage=True)
        if stem == "tss":
            self.stem = TemporalScanStem(in_channels, dims[0], strides=stem_strides, use_diff=stem_use_diff,
                                         d_inner=stem_dim, d_state=d_state, patch_size=PATCH)
        elif stem == "stack":
            self.stem = ChannelStackStem(context, in_channels, dims[0], patch_size=PATCH)
        else:
            raise ValueError(f"stem must be 'tss' or 'stack', got {stem!r}")
        self.position = PositionEncoding(dims[0]) if position else None
        self.mv_proj = None
        if motion_vectors:
            self.mv_proj = nn.Conv2d(2, dims[0], 1)
            nn.init.zeros_(self.mv_proj.weight)
            nn.init.zeros_(self.mv_proj.bias)

    # ------------------------------------------------------------------ helpers
    def _region_ids(self, origin: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor | None:
        regions = self.vq.regions
        if regions == 1:
            return None
        coords = PositionEncoding.token_coordinates(origin, grid_hw, self.bottleneck_stride, self.frame_hw)
        cell = (coords * regions).floor().clamp(0, regions - 1).long()  # (B, h, w, 2)
        return cell[..., 1] * regions + cell[..., 0]

    def forward(self, frames: torch.Tensor, origin: torch.Tensor | None = None,
                motion: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``frames: (B, T, C_in, H, W)`` in [-1, 1]; ``origin: (B, 2)`` crop top-left ``(x0, y0)`` in pixels."""
        b = frames.shape[0]
        if origin is None:
            origin = frames.new_zeros(b, 2)
        x = self.stem(frames)  # (B, H/4, W/4, C)
        if self.position is not None:
            coords = PositionEncoding.token_coordinates(origin.float(), x.shape[1:3], PATCH, self.frame_hw)
            x = x + self.position(coords)
        if self.mv_proj is not None and motion is not None:
            mv = F.interpolate(motion.float(), size=x.shape[1:3], mode="nearest")
            x = x + self.mv_proj(mv).permute(0, 2, 3, 1)
        skips = []
        for layer in self.layers:
            skips.append(x)
            x = layer(x)
        z_e = self.pos_drop(x)
        q = self.vq(z_e, self._region_ids(origin.float(), z_e.shape[1:3]))
        y = q["z"]
        for i, layer_up in enumerate(self.layers_up):
            y = layer_up(y) if i == 0 else layer_up(y + skips[-i])
        out = {
            "pred": self.head(y),
            "vq_loss": q["z_loss"],
            "latent_distance": q["distance"],  # (B, h_b, w_b)
            "perplexity": q["perplexity"],
            "feat1": skips[0],  # (B, H/4, W/4, dims[0]) for the joint appearance-motion score
        }
        if self.back_head is not None:
            out["back"] = self.back_head(y)
        if self.flow_head is not None:
            out["flow"] = self.flow_head(y)
        return out


def build_tcg_model(cfg) -> TCGMamba:
    """TCG-Mamba from a config: top-level ``h, w, depths, pred_embeddings, drop_path_rate`` and the ``tcg`` block."""
    t = cfg.tcg
    depths = list(cfg.depths)
    return TCGMamba(
        context=t["context"],
        in_channels=1 if t["input_mode"] == "grey" else 3,
        out_channels=1 if t["target_mode"] == "grey" else 3,
        frame_hw=(cfg.h, cfg.w),
        depths=depths,
        depths_decoder=list(cfg.get("depths_decoder") or depths),
        num_embeddings=t.get("codebook_size", cfg.pred_embeddings),
        drop_path_rate=cfg.drop_path_rate,
        stem=t["stem"],
        stem_strides=t["stem_strides"],
        stem_use_diff=t["stem_use_diff"],
        position=t["position_encoding"],
        motion_vectors=t["motion_vector_input"],
        vq_straight_through=t["vq_straight_through"],
        vq_regions=t["vq_regions"],
        backward_head=t["backward_weight"] > 0,
        flow_head=t["flow_teacher_weight"] > 0,
    )


def required_divisor(cfg) -> int:
    """Crop / frame sizes must be multiples of the bottleneck stride (``4 * 2^(stages-1)``)."""
    return PATCH * 2 ** (len(cfg.depths) - 1)


__all__ = ["STAGE_DIMS", "TCGMamba", "build_tcg_model", "required_divisor"]
