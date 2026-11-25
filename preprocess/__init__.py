"""Data pipeline: configuration, path resolution, clip datasets and the VRAM frame cache."""

from .config_loader import DEFAULT_CONFIG_PATH, DatasetConfig, load_dataset_config, str2bool
from .dataset import VideoClipDataset, index_videos, load_frame_uint8, to_unit_range
from .resolver import resolve_dataset_paths, resolve_split_folders
from .sharding import VRAMBatchLoader, VRAMShardedDataset

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DatasetConfig",
    "VRAMBatchLoader",
    "VRAMShardedDataset",
    "VideoClipDataset",
    "index_videos",
    "load_dataset_config",
    "load_frame_uint8",
    "resolve_dataset_paths",
    "resolve_split_folders",
    "str2bool",
    "to_unit_range",
]
