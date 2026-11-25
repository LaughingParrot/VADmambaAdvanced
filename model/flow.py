"""Optical-flow targets for the reconstruction stream (FlowNet2-SD, frozen)."""

import torch


@torch.no_grad()
def consecutive_flows(flow_net, imgs: torch.Tensor, t_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Flows of the last two frame pairs of a ``(B, 3 * (t_length + 1), H, W)`` clip.

    Returns ``(prev_flow, true_flow)``: ``O_{t-1}`` between frames ``t-1 -> t`` and the
    target ``O_t`` between frames ``t -> t+1`` (the predicted frame), each ``(B, 2, H, W)``.
    Frames arrive in [-1, 1]; they are scaled by 255 for FlowNet2 and its output by
    1/255, exactly as in the released implementation. ``H`` and ``W`` must be multiples of 64.
    """
    flows = []
    for i in range(t_length - 2, t_length):
        fore = imgs[:, i * 3:(i + 1) * 3]
        back = imgs[:, (i + 1) * 3:(i + 2) * 3]
        pair = torch.stack([fore, back], dim=2)  # (B, 3, 2, H, W)
        flows.append(flow_net(pair * 255.0) / 255.0)
    return flows[0], flows[1]
