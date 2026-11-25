"""Construction and checkpoint I/O for the VADMamba networks."""

import torch
from torch import nn

from model.vadm2 import vadm2

DEPTHS = [1, 1, 1, 1]
PRED_EMBEDDINGS = 50
RECON_EMBEDDINGS = 10


def build_pred_model(cfg) -> nn.Module:
    """Future-frame prediction stream: ``t_length`` RGB frames in, next RGB frame out."""
    return vadm2(cfg.t_length, cfg.c, depths=DEPTHS, depths_decoder=DEPTHS, num_embeddings=PRED_EMBEDDINGS)


def build_recon_model(cfg) -> nn.Module:
    """Optical-flow reconstruction stream: 2-channel flow in, 2-channel flow out."""
    return vadm2(1, cfg.c - 1, depths=DEPTHS, depths_decoder=DEPTHS, num_embeddings=RECON_EMBEDDINGS)


def build_flow_net(weights_path: str, device: torch.device) -> nn.Module:
    """FlowNet2-SD with frozen pretrained weights, in eval mode."""
    from model.flownet2.models import FlowNet2SD

    net = FlowNet2SD()
    net.load_state_dict(torch.load(weights_path, map_location="cpu")["state_dict"])
    return net.to(device).eval()


def save_checkpoint(model: nn.Module, path: str) -> None:
    torch.save(model.state_dict(), path)


def load_checkpoint(model: nn.Module, path: str, device: torch.device) -> nn.Module:
    """Load a checkpoint stored as a state dict or as a whole pickled model (upstream format)."""
    obj = torch.load(path, map_location=device, weights_only=False)
    state = obj.state_dict() if isinstance(obj, nn.Module) else obj
    model.load_state_dict(state, strict=False)
    return model.to(device)
