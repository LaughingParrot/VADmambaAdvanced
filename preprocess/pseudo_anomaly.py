"""Pseudo-anomalies built from normal frames only (extension D5).

Two *disjoint* families, so a model trained on one is never selected with the same kind:

* **Training family** (LNTRA-style, Astrid et al. 2021, adapted to prediction):
  :func:`paste_moving_patch` overlays a foreign patch -- cut from another training frame --
  on the *input* frames, moving a few pixels per frame, with soft edges. The target stays the
  clean next frame, so the network learns *not* to carry foreign content forward.
* **Selection family** (never trained on; used only to choose checkpoints and scoring
  hyperparameters without test labels):
  * motion: :func:`skip_target_index` -- the target is replaced by a frame ``j in {3..6}``
    steps later, i.e. motion several times faster than normal;
  * appearance: :func:`invert_region` -- a region of the *target* frame has its contrast
    inverted (and, for colour targets, its colour channels permuted).

All functions work on float arrays in [-1, 1] with layout ``(T, C, H, W)`` or ``(C, H, W)``.
"""

from __future__ import annotations

import numpy as np


def _soft_mask(h: int, w: int, ph: int, pw: int, y0: int, x0: int, feather: int = 3) -> np.ndarray:
    """Rectangle mask with a linear ramp of ``feather`` pixels (SmoothMix-like edges)."""
    mask = np.zeros((h, w), dtype=np.float32)
    ys, xs = np.arange(ph, dtype=np.float32), np.arange(pw, dtype=np.float32)
    ry = np.minimum(np.minimum(ys + 1, ph - ys) / feather, 1.0)
    rx = np.minimum(np.minimum(xs + 1, pw - xs) / feather, 1.0)
    patch = np.outer(ry, rx)
    y1, x1 = min(h, y0 + ph), min(w, x0 + pw)
    if y1 > y0 and x1 > x0:
        mask[y0:y1, x0:x1] = patch[: y1 - y0, : x1 - x0]
    return mask


def paste_moving_patch(inputs: np.ndarray, donor: np.ndarray, rng: np.random.Generator,
                       max_frac: float = 0.5, max_step: int = 6) -> np.ndarray:
    """Overlay a moving patch of ``donor (C, H, W)`` on every frame of ``inputs (T, C, H, W)``."""
    t, _, h, w = inputs.shape
    ph = int(rng.integers(max(4, h // 16), max(5, int(max_frac * h))))
    pw = int(rng.integers(max(4, w // 16), max(5, int(max_frac * w))))
    sy, sx = int(rng.integers(0, h - ph + 1)), int(rng.integers(0, w - pw + 1))
    patch = donor[:, sy:sy + ph, sx:sx + pw]
    y, x = float(rng.integers(0, h - ph + 1)), float(rng.integers(0, w - pw + 1))
    vy, vx = rng.uniform(-max_step, max_step, size=2)
    out = inputs.copy()
    for k in range(t):
        y0, x0 = int(np.clip(round(y + vy * k), 0, h - ph)), int(np.clip(round(x + vx * k), 0, w - pw))
        m = _soft_mask(h, w, ph, pw, y0, x0)[None]
        canvas = np.zeros_like(out[k])
        canvas[:, y0:y0 + ph, x0:x0 + pw] = patch
        out[k] = out[k] * (1 - m) + canvas * m
    return out


def skip_target_index(target_index: int, video_length: int, rng: np.random.Generator,
                      jumps=(3, 4, 5, 6)) -> int | None:
    """Index of a frame ``j`` steps after the true target (``None`` when the video is too short)."""
    valid = [target_index + j for j in jumps if target_index + j < video_length]
    return int(rng.choice(valid)) if valid else None


def invert_region(target: np.ndarray, rng: np.random.Generator, min_frac: float = 0.08,
                  max_frac: float = 0.3) -> np.ndarray:
    """Invert the contrast of a random rectangle of ``target (C, H, W)`` (and permute colour channels)."""
    c, h, w = target.shape
    ph = int(rng.integers(max(2, int(min_frac * h)), max(3, int(max_frac * h))))
    pw = int(rng.integers(max(2, int(min_frac * w)), max(3, int(max_frac * w))))
    y0, x0 = int(rng.integers(0, h - ph + 1)), int(rng.integers(0, w - pw + 1))
    out = target.copy()
    region = -out[:, y0:y0 + ph, x0:x0 + pw]
    if c == 3:
        region = region[[1, 2, 0]]
    m = _soft_mask(h, w, ph, pw, y0, x0)[None]
    canvas = out.copy()
    canvas[:, y0:y0 + ph, x0:x0 + pw] = region
    return out * (1 - m) + canvas * m


__all__ = ["invert_region", "paste_moving_patch", "skip_target_index"]
