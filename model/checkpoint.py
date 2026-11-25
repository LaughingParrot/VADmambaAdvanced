"""Checkpoint I/O and the frozen FlowNet2-SD flow estimator.

Checkpoints written by this project are dictionaries (weights, optimiser, scheduler,
AMP scaler, epoch, best AUC, config) loaded with ``weights_only=True``.

The released VADMamba weights are whole pickled models whose classes lived in
``model.vadm2`` / ``model.VQMaUnet.*``. Loading those needs full unpickling (which can
run arbitrary code), so it is opt-in (``allow_pickle=True``); old module paths are then
mapped onto the current modules and only the state dict is kept.
"""

import importlib
import os
import pickle
import types
import warnings

import torch
from torch import nn

_LEGACY_MODULES = {
    "model.vadm2": ("model.vadmamba",),
    "model.VQMaUnet.VQMaU": ("model.vq_mau",),
    "model.VQMaUnet.vmamba": ("model.vq_mau", "model.blocks", "model.ss2d", "model.quantizer", "model.selective_scan"),
    "mamba_ssm.ops.selective_scan_interface": ("model.selective_scan",),
    "selective_scan": ("model.selective_scan",),
}


class _LegacyUnpickler(pickle.Unpickler):
    """Resolves classes of the released implementation to their current modules."""

    def find_class(self, module, name):
        if module in _LEGACY_MODULES:
            for candidate in _LEGACY_MODULES[module]:
                mod = importlib.import_module(candidate)
                if hasattr(mod, name):
                    return getattr(mod, name)
            raise pickle.UnpicklingError(f"Cannot map legacy {module}.{name} to the current code")
        if module.startswith("timm.models.layers"):
            module = "timm.layers" + module[len("timm.models.layers"):]
        return super().find_class(module, name)


_legacy_pickle = types.SimpleNamespace(Unpickler=_LegacyUnpickler, load=pickle.load, __name__="pickle")


def load_checkpoint_file(path: str, map_location="cpu", allow_pickle: bool = False):
    """Load a checkpoint file; full unpickling only when ``allow_pickle`` is set."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as err:
        if not allow_pickle:
            raise pickle.UnpicklingError(
                f"{path} is not a plain weights file (it pickles Python objects, e.g. an upstream whole-model "
                f"checkpoint). Re-run with allow_pickle enabled only if you trust its source."
            ) from err
        return torch.load(path, map_location=map_location, weights_only=False, pickle_module=_legacy_pickle)


def extract_state_dict(obj) -> dict[str, torch.Tensor]:
    """State dict from a project checkpoint, a plain state dict, or a pickled module."""
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Unrecognised checkpoint content: {type(obj).__name__}")


def load_model_weights(model: nn.Module, path: str, device: torch.device, allow_pickle: bool = False,
                       strict: bool = True) -> nn.Module:
    """Load weights from ``path`` into ``model`` (strict key matching by default) and move it to ``device``."""
    state = extract_state_dict(load_checkpoint_file(path, map_location="cpu", allow_pickle=allow_pickle))
    model.load_state_dict(state, strict=strict)
    return model.to(device)


def save_checkpoint(payload: dict, path: str) -> None:
    """Write ``payload`` atomically (temporary file + rename), so a crash never leaves a torn file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def build_flow_net(weights_path: str | None, device: torch.device, allow_pickle: bool = False) -> nn.Module:
    """Frozen FlowNet2-SD in eval mode.

    ``weights_path=None`` builds a randomly initialised network: useful only to exercise
    the pipeline, since its flow fields (and therefore the FR stream) are meaningless.
    """
    from .flownet2.models import FlowNet2SD

    net = FlowNet2SD()
    if weights_path is None:
        warnings.warn("FlowNet2-SD has no pretrained weights: optical flow is random (pipeline test only)",
                      stacklevel=2)
    else:
        state = extract_state_dict(load_checkpoint_file(weights_path, allow_pickle=allow_pickle))
        net.load_state_dict(state, strict=True)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(device).eval()


__all__ = [
    "build_flow_net",
    "extract_state_dict",
    "load_checkpoint_file",
    "load_model_weights",
    "save_checkpoint",
]
