"""Optical-flow targets for the reconstruction stream."""

import torch


@torch.no_grad()
def consecutive_flows(flow_net, imgs: torch.Tensor, t_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(diff_flow, true_flow)`` from the last three frames of the clip.

    ``diff_flow`` is the flow between frames ``t-2 -> t-1`` and ``true_flow`` between
    ``t-1 -> t``; each has 2 channels. FlowNet2 expects inputs in [0, 255]
    (frames arrive in [-1, 1] and are rescaled exactly as upstream does).
    """
    flows = []
    for i in range(t_length - 2, t_length):
        fore = imgs[:, i * 3 : (i + 1) * 3]
        back = imgs[:, (i + 1) * 3 : (i + 2) * 3]
        pair = torch.cat([fore.unsqueeze(2), back.unsqueeze(2)], dim=2)
        flows.append((flow_net(pair * 255.0) / 255.0).detach())
    optical_flow = torch.cat(flows, dim=1)
    return optical_flow[:, 0:2], optical_flow[:, 2:4]
