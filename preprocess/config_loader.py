"""Dataset configuration loader with hierarchical inheritance.

Profiles in ``configs/dataset_configs.json`` may name a parent with ``"inherit"``;
values are merged root-first (nested dictionaries such as ``optimizer`` are merged
key by key) and command-line overrides that are not ``None`` win last. Relative data paths
(``dataset_path``, ``labels_path``, ``gt_dir``) are then resolved against the shared data
folder of the repository (see ``tools.core.data_root``).
"""

import copy
import json
import os
from types import SimpleNamespace
from typing import Any

from tools.core.data_root import CODE_ROOT, DATA_PATH_KEYS, resolve_data_path
from tools.core.parsing import str2bool

DEFAULT_CONFIG_PATH = os.path.join(CODE_ROOT, "configs", "dataset_configs.json")


class DatasetConfig(SimpleNamespace):
    """Attribute- and dictionary-accessible configuration."""

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(vars(self))


def _deep_merge(base: dict, update: dict) -> dict:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_config_path(config_path: str) -> str:
    if os.path.exists(config_path):
        return config_path
    template = config_path + ".template"
    if os.path.exists(template):
        return template
    raise FileNotFoundError(f"Configuration file not found: {config_path} (nor {template})")


def load_dataset_config(
    dataset_name: str,
    config_path: str = DEFAULT_CONFIG_PATH,
    cli_overrides: dict[str, Any] | None = None,
) -> DatasetConfig:
    """Resolve profile ``dataset_name`` (falls back to the tracked ``.template`` file)."""
    config_path = _resolve_config_path(config_path)
    with open(config_path, encoding="utf-8") as f:
        all_configs = json.load(f)
    if dataset_name not in all_configs:
        raise KeyError(f"Dataset '{dataset_name}' not defined in {config_path}. Available: {list(all_configs)}")

    chain: list[str] = []
    current: str | None = dataset_name
    while current:
        if current in chain:
            raise ValueError(f"Cyclic inheritance detected in dataset configs at '{current}'")
        if current not in all_configs:
            raise KeyError(f"Profile '{chain[-1]}' inherits from unknown profile '{current}'")
        chain.append(current)
        current = all_configs[current].get("inherit")

    merged: dict[str, Any] = {}
    for name in reversed(chain):
        profile = {k: v for k, v in all_configs[name].items() if k != "inherit"}
        merged = _deep_merge(merged, profile)
    merged.setdefault("dataset_type", dataset_name)

    for key, value in (cli_overrides or {}).items():
        if value is not None:
            merged[key] = _deep_merge(merged[key], value) if isinstance(value, dict) and isinstance(
                merged.get(key), dict) else value
    for key in DATA_PATH_KEYS:
        if merged.get(key):
            merged[key] = resolve_data_path(merged[key])
    return DatasetConfig(**merged)


__all__ = ["DEFAULT_CONFIG_PATH", "DatasetConfig", "load_dataset_config", "str2bool"]
