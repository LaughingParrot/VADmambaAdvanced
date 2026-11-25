"""Building blocks of VQ-MaU (paper Fig. 2b/2c).

- ``PatchEmbed2D``: 4x4 non-overlapping patch embedding to ``dims[0]`` channels
- ``PatchMerging2D`` / ``PatchExpand2D`` / ``Final_PatchExpand2D``: down/up-sampling
- ``RC``: the Non-negative Enhanced (NE) module (LayerNorm -> Linear -> ReLU->Conv->BN residual)
- ``VSSBlock``: the NVSS block = vanilla VSS (SS2D) branch + NE module
- ``VSSLayer`` / ``VSSLayer_up``: one encoder / decoder stage

Class and attribute names follow the released implementation so its weights load.
"""

import math
import warnings
from collections.abc import Callable
from functools import partial

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from einops import rearrange
from timm.layers import DropPath

from .ss2d import SS2D


class PatchEmbed2D(nn.Module):
    """Image to patch embedding: ``(B, C, H, W) -> (B, H/p, W/p, embed_dim)``."""

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchMerging2D(nn.Module):
    """2x down-sampling: concatenate each 2x2 neighbourhood, normalise, project ``4C -> 2C``."""

    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, H, W, C = x.shape

        shape_fix = [-1, -1]
        if (W % 2 != 0) or (H % 2 != 0):
            warnings.warn(f"PatchMerging2D input {tuple(x.shape)} has odd spatial size; cropping", stacklevel=2)
            shape_fix = [H // 2, W // 2]

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        if shape_fix[0] > 0:
            x0 = x0[:, :shape_fix[0], :shape_fix[1], :]
            x1 = x1[:, :shape_fix[0], :shape_fix[1], :]
            x2 = x2[:, :shape_fix[0], :shape_fix[1], :]
            x3 = x3[:, :shape_fix[0], :shape_fix[1], :]

        x = torch.cat([x0, x1, x2, x3], -1).view(B, H // 2, W // 2, 4 * C)
        x = self.norm(x)
        return self.reduction(x)


class PatchExpand2D(nn.Module):
    """2x up-sampling by linear expansion and pixel rearrangement: ``(B, H, W, 2*dim) -> (B, 2H, 2W, dim)``."""

    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim * 2
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)
        x = rearrange(x, "b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=self.dim_scale, p2=self.dim_scale,
                      c=C // self.dim_scale)
        return self.norm(x)


class Final_PatchExpand2D(nn.Module):
    """Final 4x up-sampling back to the input resolution (inverse of the patch embedding)."""

    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)
        x = rearrange(x, "b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=self.dim_scale, p2=self.dim_scale,
                      c=C // self.dim_scale)
        return self.norm(x)


class ResBlock(nn.Module):
    """Pre-activation residual block: ``x + Conv1x1(ReLU(BN(Conv3x3(ReLU(x)))))``."""

    def __init__(self, in_channels, out_channels, mid_channels=None, bn=False):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        layers = [
            nn.ReLU(),
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0),
        ]
        if bn:
            layers.insert(2, nn.BatchNorm2d(out_channels))
        self.convs = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.convs(x)


class RC(nn.Module):
    """Non-negative Enhanced (NE) module: LayerNorm -> Linear -> pre-activation ResBlock -> BN."""

    def __init__(self, d_model, bias=False, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.conv_offset = nn.Sequential(ResBlock(self.d_inner, self.d_inner, bn=True), nn.BatchNorm2d(self.d_inner))

    def forward(self, inx: torch.Tensor):
        B, H, W, C = inx.shape
        x = self.in_proj(self.in_norm(inx))
        x_re = self.conv_offset(x.permute(0, 3, 1, 2).contiguous())
        # NB: a raw ``view`` from (B, C, H, W) memory into (B, H, W, C), as in the released code
        return x_re.contiguous().view(B, H, W, -1)


class VSSBlock(nn.Module):
    """NVSS block: ``x = x + DropPath(SS2D(LN(x)))``, then ``x = x + NE(x)``."""

    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),  # noqa: B008
        attn_drop_rate: float = 0,
        d_state: int = 16,
        **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.res_conv1 = RC(d_model=hidden_dim)

    def forward(self, input: torch.Tensor):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x + self.res_conv1(x)


def _consume_out_proj_init(module: nn.Module) -> None:
    """Replicates the released code's no-op ``out_proj`` re-initialisation.

    It initialises a detached clone (so the weights are untouched) but consumes random
    numbers, which keeps the initial weights identical to the reference for a given seed.
    """
    for name, p in module.named_parameters():
        if name in ["out_proj.weight"]:
            nn.init.kaiming_uniform_(p.clone().detach_(), a=math.sqrt(5))


class VSSLayer(nn.Module):
    """Encoder stage: ``depth`` NVSS blocks followed by optional patch merging."""

    def __init__(self, dim, depth, attn_drop=0.0, drop_path=0.0, norm_layer=nn.LayerNorm, downsample=None,
                 use_checkpoint=False, d_state=16, **kwargs):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)
        ])
        self.apply(_consume_out_proj_init)
        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x):
        for blk in self.blocks:
            x = checkpoint.checkpoint(blk, x, use_reentrant=False) if self.use_checkpoint else blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class VSSLayer_up(nn.Module):
    """Decoder stage: optional patch expanding followed by ``depth`` NVSS blocks."""

    def __init__(self, dim, depth, attn_drop=0.0, drop_path=0.0, norm_layer=nn.LayerNorm, upsample=None,
                 use_checkpoint=False, d_state=16, **kwargs):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)
        ])
        self.apply(_consume_out_proj_init)
        self.upsample = upsample(dim=dim, norm_layer=norm_layer) if upsample is not None else None

    def forward(self, x):
        if self.upsample is not None:
            x = self.upsample(x)
        for blk in self.blocks:
            x = checkpoint.checkpoint(blk, x, use_reentrant=False) if self.use_checkpoint else blk(x)
        return x


__all__ = [
    "Final_PatchExpand2D",
    "PatchEmbed2D",
    "PatchExpand2D",
    "PatchMerging2D",
    "RC",
    "ResBlock",
    "VSSBlock",
    "VSSLayer",
    "VSSLayer_up",
]
