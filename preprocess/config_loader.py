"""Dataset configuration loader with hierarchical (``inherit``) resolution."""

import json
import os
from types import SimpleNamespace
from typing import Any

DEFAULT_CONFIG_PATH = os.path.join("dataset", "dataset_configs.json")
TEMPLATE_CONFIG_PATH = DEFAULT_CONFIG_PATH + ".template"


class DatasetConfig(SimpleNamespace):
    """Attribute- and dictionary-accessible configuration container."""

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))


def load_dataset_config(
    dataset_name: str,
    config_path: str = DEFAULT_CONFIG_PATH,
    cli_overrides: dict[str, Any] | None = None,
) -> DatasetConfig:
    """Resolve the profile ``dataset_name`` through its ``inherit`` chain.

    Falls back to the tracked ``.template`` when the local JSON does not exist.
    ``cli_overrides`` entries that are not ``None`` take precedence over the JSON.
    """
    if not os.path.exists(config_path):
        fallback = config_path + ".template"
        if not os.path.exists(fallback):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        config_path = fallback

    with open(config_path, encoding="utf-8") as f:
        all_configs = json.load(f)

    if dataset_name not in all_configs:
        raise KeyError(f"Dataset '{dataset_name}' not in {config_path}. Available: {list(all_configs)}")

    chain: list[str] = []
    current: str | None = dataset_name
    while current:
        if current in chain:
            raise ValueError(f"Cyclic inheritance detected at '{current}'")
        chain.append(current)
        current = all_configs.get(current, {}).get("inherit")

    merged: dict[str, Any] = {}
    for name in reversed(chain):
        profile = dict(all_configs.get(name, {}))
        profile.pop("inherit", None)
        merged.update(profile)

    for key, value in (cli_overrides or {}).items():
        if value is not None:
            merged[key] = value
    return DatasetConfig(**merged)
