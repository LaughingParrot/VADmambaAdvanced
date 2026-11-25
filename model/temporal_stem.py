"""Input stems of the TCG-Mamba extension: how the past frames enter the U-Net.

* ``ChannelStackStem`` -- the VADMamba baseline: every frame is stacked on the channel axis
  and one 4x4 convolution mixes them. In time this is a fixed linear filter
  ``y = sum_tau W_tau x_tau``, the same for empty road and for a passing cyclist.
* ``TemporalScanStem`` (extension B4) -- every frame is patch-embedded with shared
  weights, then a selective state-space scan runs *along time* for every 4x4 token. The
  step size ``Delta``, ``B`` and ``C`` depend on the input, so the recurrence is
  multiplicative in the input and can represent motion-energy terms that a linear filter
  cannot, at full token resolution (before patch merging mixes small objects with the
  background).

Options of the scan stem:
  * ``strides`` -- temporal sub-sampling of the dense context (extension A8 / B5). A stride
    ``s`` keeps frames ``t-1, t-1-s, t-1-2s, ...``; several strides run as parallel
    branches fused by learned softmax weights (multi-scale motion, B5).
  * ``use_diff`` -- feed the frame difference to the previous kept frame as an extra
    channel (extension B2 / Q6): a fixed temporal high-pass that removes the static scene.

The input of every stem is the dense context ``(B, T, C, H, W)``: ``T`` past frames in
chronological order, the last one being frame ``t-1`` (the frame before the target).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .selective_scan import selective_scan_fn


def subsample_context(frames: torch.Tensor, stride: int) -> torch.Tensor:
    """Frames ``T-1, T-1-s, ...`` of a ``(B, T, C, H, W)`` context, returned in chronological order."""
    t = frames.shape[1]
    idx = torch.arange(t - 1, -1, -stride, device=frames.device).flip(0)
    return frames.index_select(1, idx)


def frame_differences(frames: torch.Tensor) -> torch.Tensor:
    """``x_k - x_{k-1}`` along time, zero for the first frame: same shape as ``frames``."""
    diff = torch.zeros_like(frames)
    diff[:, 1:] = frames[:, 1:] - frames[:, :-1]
    return diff


class ChannelStackStem(nn.Module):
    """Baseline stem: ``(B, T, C, H, W) -> (B, H/4, W/4, dim)`` by one strided convolution."""

    def __init__(self, context: int, channels: int, dim: int, patch_size: int = 4) -> None:
        super().__init__()
        self.proj = nn.Conv2d(context * channels, dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        x = self.proj(frames.reshape(b, t * c, h, w)).permute(0, 2, 3, 1)
        return self.norm(x)


class TemporalSelectiveScan(nn.Module):
    """A Mamba-style selective scan over a short sequence; returns the output at the last step.

    ``x: (N, L, d) -> (N, d)``. Parameterisation and initialisation follow Mamba
    (S4D-real ``A``, ``Delta`` log-uniform in ``[dt_min, dt_max]`` through a softplus bias).
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 1,
                 dt_min: float = 1e-3, dt_max: float = 1e-1) -> None:
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = max(1, math.ceil(d_model / 16))
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner,
                                padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        a = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, length, _ = x.shape
        xs, z = self.in_proj(x).chunk(2, dim=-1)  # (N, L, d_inner) each
        xs = self.conv1d(xs.transpose(1, 2))[..., :length]  # causal depthwise conv
        xs = F.silu(xs)  # (N, d_inner, L)
        dbl = self.x_proj(xs.transpose(1, 2))  # (N, L, r + 2n)
        dt, b, c = torch.split(dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = (dt @ self.dt_proj.weight.t()).transpose(1, 2)  # (N, d_inner, L), bias added in the scan
        y = selective_scan_fn(
            xs.contiguous(), dt.contiguous(), -torch.exp(self.A_log.float()),
            b.transpose(1, 2).contiguous(), c.transpose(1, 2).contiguous(), self.D.float(),
            z=z.transpose(1, 2).contiguous(), delta_bias=self.dt_proj.bias.float(), delta_softplus=True,
        )  # (N, d_inner, L)
        return self.out_proj(y[..., -1])


class TemporalScanStem(nn.Module):
    """Extension stem: per-frame patch embedding + selective scan along time per token.

    ``(B, T, C, H, W) -> (B, H/4, W/4, dim)``.
    """

    def __init__(self, channels: int, dim: int, strides: Sequence[int] = (2,), use_diff: bool = True,
                 d_inner: int = 32, d_state: int = 16, patch_size: int = 4) -> None:
        super().__init__()
        if not strides or any(s < 1 for s in strides):
            raise ValueError(f"strides must be positive integers, got {list(strides)}")
        self.strides = list(strides)
        self.use_diff = use_diff
        in_ch = channels * (2 if use_diff else 1)
        self.embed = nn.ModuleList(
            nn.Conv2d(in_ch, d_inner, kernel_size=patch_size, stride=patch_size) for _ in self.strides)
        self.scan = nn.ModuleList(TemporalSelectiveScan(d_inner, d_state=d_state) for _ in self.strides)
        self.branch_logits = nn.Parameter(torch.zeros(len(self.strides)))
        self.proj = nn.Linear(d_inner, dim)
        self.norm = nn.LayerNorm(dim)

    def branch_weights(self) -> torch.Tensor:
        return torch.softmax(self.branch_logits, dim=0)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        fused = None
        weights = self.branch_weights()
        for k, stride in enumerate(self.strides):
            seq = subsample_context(frames, stride)  # (B, L, C, H, W)
            if self.use_diff:
                seq = torch.cat([seq, frame_differences(seq)], dim=2)
            b, length, c, h, w = seq.shape
            tokens = self.embed[k](seq.reshape(b * length, c, h, w))  # (B*L, d, h', w')
            hp, wp = tokens.shape[-2:]
            tokens = rearrange(tokens, "(b l) d h w -> (b h w) l d", b=b, l=length)
            out = self.scan[k](tokens)  # (B*h'*w', d)
            out = rearrange(out, "(b h w) d -> b h w d", b=b, h=hp, w=wp)
            fused = out * weights[k] if fused is None else fused + out * weights[k]
        return self.norm(self.proj(fused))


class PositionEncoding(nn.Module):
    """Absolute frame position of every token (extension D1).

    Tokens of a random crop and of the full frame both receive the position of the pixels
    they cover, so a network trained on crops still knows *where* in the scene it is.
    Fourier features of normalised ``(x, y)`` go through a zero-initialised linear layer,
    so training starts from the position-free network.
    """

    def __init__(self, dim: int, n_freqs: int = 4) -> None:
        super().__init__()
        self.n_freqs = n_freqs
        self.proj = nn.Linear(4 * n_freqs, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @staticmethod
    def token_coordinates(origin: torch.Tensor, grid_hw: tuple[int, int], stride: int,
                          frame_hw: tuple[int, int]) -> torch.Tensor:
        """Normalised centre ``(x, y)`` in [0, 1] of every token: ``(B, h, w, 2)``.

        ``origin: (B, 2)`` is the crop's top-left corner ``(x0, y0)`` in full-frame pixels.
        """
        h, w = grid_hw
        ys = (torch.arange(h, device=origin.device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(w, device=origin.device, dtype=torch.float32) + 0.5) * stride
        x = (origin[:, 0, None, None] + xs[None, None, :]) / frame_hw[1]
        y = (origin[:, 1, None, None] + ys[None, :, None]) / frame_hw[0]
        return torch.stack([x.expand(-1, h, w), y.expand(-1, h, w)], dim=-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        freqs = (2.0 ** torch.arange(self.n_freqs, device=coords.device, dtype=coords.dtype)) * math.pi
        angles = coords[..., None] * freqs  # (B, h, w, 2, F)
        feats = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)  # (B, h, w, 4F)
        return self.proj(feats)


__all__ = [
    "ChannelStackStem",
    "PositionEncoding",
    "TemporalScanStem",
    "TemporalSelectiveScan",
    "frame_differences",
    "subsample_context",
]
