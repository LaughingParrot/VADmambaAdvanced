"""Selective scan: the S6 state-space recurrence at the core of SS2D.

For every channel ``d`` and time step ``l``::

    delta  = softplus(delta + delta_bias)                (if requested)
    h_l    = exp(delta_l * A) * h_{l-1} + delta_l * B_l * u_l
    y_l    = <h_l, C_l> + D * u_l

``selective_scan_fn`` uses the fused CUDA kernel from ``mamba_ssm`` when that package
is installed and the inputs live on a GPU. Otherwise it runs
:func:`selective_scan_chunked`, a memory-bounded PyTorch implementation of the same
recurrence. :func:`selective_scan_ref` is a direct implementation of
``mamba_ssm.ops.selective_scan_interface.selective_scan_ref`` kept as the reference.
The PyTorch paths work on any device but are much slower than the fused kernel,
because the recurrence is a Python loop over the sequence length.
"""

import torch
import torch.nn.functional as F
from einops import repeat
from torch.utils.checkpoint import checkpoint

try:  # fused kernel: needs a CUDA build of mamba-ssm (typically Linux)
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _mamba_selective_scan_fn
except ImportError:  # pragma: no cover - depends on the environment
    _mamba_selective_scan_fn = None

HAS_MAMBA_KERNEL = _mamba_selective_scan_fn is not None


def selective_scan_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
):
    """Reference selective scan.

    Shapes: ``u, delta: (b, d, l)``; ``A: (d, n)``; ``B, C: (d, n)``, ``(b, n, l)`` or
    grouped ``(b, g, n, l)``; ``D, delta_bias: (d,)``; ``z: (b, d, l)``.
    Returns ``(b, d, l)`` in the dtype of ``u`` (and the final state if requested).
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    A, B, C = A.float(), B.float(), C.float()
    if B.dim() == 4:  # grouped: channel index = group * (dim // groups) + h
        B = repeat(B, "b g n l -> b (g h) n l", h=dim // B.shape[1])
    if C.dim() == 4:
        C = repeat(C, "b g n l -> b (g h) n l", h=dim // C.shape[1])

    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    if B.dim() == 2:
        delta_b_u = torch.einsum("bdl,dn,bdl->bdln", delta, B, u)
    elif B.dim() == 3:
        delta_b_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    else:
        delta_b_u = torch.einsum("bdl,bdnl,bdl->bdln", delta, B, u)

    state = delta_a.new_zeros((batch, dim, dstate))
    states = []
    for i in range(u.shape[2]):
        state = delta_a[:, :, i] * state + delta_b_u[:, :, i]
        states.append(state)
    hidden = torch.stack(states, dim=2)  # (b, d, l, n)

    if C.dim() == 2:
        y = torch.einsum("bdln,dn->bdl", hidden, C)
    elif C.dim() == 3:
        y = torch.einsum("bdln,bnl->bdl", hidden, C)
    else:
        y = torch.einsum("bdln,bdnl->bdl", hidden, C)

    out = y if D is None else y + u * D.float()[:, None]
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return (out, state) if return_last_state else out


def _scan_chunk(u, delta, A, B, C, state):
    """Closed-form recurrence over one chunk of ``T`` steps; returns ``(y, last_state)``.

    With log-decay ``a_t = delta_t * A`` (<= 0), cumulative sums ``S_t`` and inputs
    ``x_s = delta_s * B_s * u_s``::

        h_t = exp(S_t) * h_0 + sum_{s <= t} exp(S_t - S_s) * x_s

    Every exponent is <= 0, so this is stable; it equals the step-by-step recurrence up to
    float32 rounding while needing a handful of tensor ops per chunk instead of per step.
    Shapes: ``u, delta: (b, d, T)``, ``A: (d, n)``, ``B, C: (b, d, n, T)``, ``state: (b, d, n)``.
    """
    steps = u.shape[2]
    cum_log_decay = torch.cumsum(torch.einsum("bdt,dn->bdnt", delta, A), dim=-1)  # S_t: (b, d, n, T)
    inputs = (delta * u).unsqueeze(2) * B  # x_s: (b, d, n, T)
    causal = torch.ones(steps, steps, dtype=torch.bool, device=u.device).tril()
    decay = torch.exp((cum_log_decay.unsqueeze(-1) - cum_log_decay.unsqueeze(-2)).masked_fill(~causal, float("-inf")))
    hidden = torch.einsum("bdnts,bdns->bdnt", decay, inputs) + torch.exp(cum_log_decay) * state.unsqueeze(-1)
    return (hidden * C).sum(dim=2), hidden[..., -1]


def selective_scan_chunked(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
    chunk_size: int = 32,
):
    """Chunked form of :func:`selective_scan_ref`: same recurrence, equal up to float32 rounding.

    The sequence is processed in chunks of ``chunk_size`` steps that carry the hidden state;
    each chunk is solved in closed form (:func:`_scan_chunk`) and gradient-checkpointed when
    gradients are needed, so memory grows with ``chunk_size`` instead of the sequence length
    (VQ-MaU at 256x256 fits a 4 GB GPU) and Python overhead drops by ``chunk_size``x.
    Supports input-dependent ``B``/``C`` of shape ``(b, n, l)`` or grouped ``(b, g, n, l)``.
    """
    dtype_in = u.dtype
    u, delta, A = u.float(), delta.float(), A.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    B, C = B.float(), C.float()
    if B.dim() == 3:
        B = B.unsqueeze(1)
    if C.dim() == 3:
        C = C.unsqueeze(1)
    if B.dim() != 4 or C.dim() != 4:
        raise ValueError("selective_scan_chunked expects input-dependent B and C")
    groups_b, groups_c = B.shape[1], C.shape[1]

    track_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (u, delta, A, B, C))
    state = u.new_zeros((batch, dim, dstate))
    outputs = []
    for start in range(0, u.shape[2], chunk_size):
        sl = slice(start, start + chunk_size)
        b_chunk = repeat(B[..., sl], "b g n l -> b (g h) n l", h=dim // groups_b)
        c_chunk = repeat(C[..., sl], "b g n l -> b (g h) n l", h=dim // groups_c)
        if track_grad:
            y, state = checkpoint(_scan_chunk, u[..., sl], delta[..., sl], A, b_chunk, c_chunk, state,
                                  use_reentrant=False)
        else:
            y, state = _scan_chunk(u[..., sl], delta[..., sl], A, b_chunk, c_chunk, state)
        outputs.append(y)
    y = torch.cat(outputs, dim=2)

    out = y if D is None else y + u * D.float()[:, None]
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return (out, state) if return_last_state else out


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    """Fused ``mamba_ssm`` kernel on GPU when installed; otherwise the memory-bounded PyTorch scan."""
    if HAS_MAMBA_KERNEL and u.is_cuda:
        return _mamba_selective_scan_fn(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)
    return selective_scan_chunked(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)


__all__ = ["HAS_MAMBA_KERNEL", "selective_scan_chunked", "selective_scan_fn", "selective_scan_ref"]
