"""In-VRAM frame cache and batch loader (zero disk I/O during training).

Every frame used by at least one training clip is decoded once, resized and stored as
``uint8`` in a single device tensor (4x smaller than float32). Batches are gathered by
index and converted to float in [-1, 1] on the fly, giving exactly the clips that
:class:`~preprocess.dataset.VideoClipDataset` would produce from disk.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from tools.core.checks import check_vram_allocation_safety
from tools.core.memory import bytes_to_mb, estimate_frame_buffer_bytes

from .dataset import VideoClipDataset, load_frame_uint8, to_unit_range


class VRAMShardedDataset:
    """All clip frames of a split, cached on ``device`` as one ``(N, 3, H, W)`` uint8 tensor."""

    def __init__(self, video_folder: str, height: int, width: int, time_step: int, device: torch.device,
                 num_pred: int = 1, safety_margin: float = 0.70, max_workers: int = 4) -> None:
        self.clips = VideoClipDataset(video_folder, height, width, time_step, num_pred)
        self.device = device
        self.height, self.width = height, width
        clip_len = time_step + num_pred

        frame_ids: dict[str, int] = {}
        clip_index = np.empty((len(self.clips), clip_len), dtype=np.int64)
        for i in range(len(self.clips)):
            for j, path in enumerate(self.clips.clip_paths(i)):
                clip_index[i, j] = frame_ids.setdefault(path, len(frame_ids))
        self.num_frames = len(frame_ids)

        required = estimate_frame_buffer_bytes(self.num_frames, height, width)
        is_safe, free_mb = check_vram_allocation_safety(device, required, safety_margin)
        if not is_safe:
            raise MemoryError(
                f"Frame cache needs {bytes_to_mb(required):.0f} MB but only {free_mb * safety_margin:.0f} MB "
                f"({safety_margin:.0%} of free) is available on {device}"
            )

        self.buffer = torch.empty((self.num_frames, 3, height, width), dtype=torch.uint8, device=device)
        paths = list(frame_ids)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for start in range(0, len(paths), 256):
                chunk = list(pool.map(lambda p: load_frame_uint8(p, height, width), paths[start:start + 256]))
                host = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2)
                self.buffer[start:start + len(chunk)].copy_(host)
        self.clip_index = torch.from_numpy(clip_index).to(device)
        print(f"[VRAM cache] {self.num_frames} frames ({bytes_to_mb(required):.1f} MB uint8) for "
              f"{len(self)} clips on {device}", flush=True)

    def __len__(self) -> int:
        return len(self.clips)

    def gather(self, indices: torch.Tensor) -> torch.Tensor:
        """Clips ``indices`` as float ``(B, 3 * clip_len, H, W)`` in [-1, 1]."""
        frames = self.buffer[self.clip_index[indices]]  # (B, T, 3, H, W)
        return to_unit_range(frames).reshape(len(indices), -1, self.height, self.width)


class VRAMBatchLoader:
    """Iterates mini-batches of a :class:`VRAMShardedDataset` (DataLoader-like interface)."""

    def __init__(self, dataset: VRAMShardedDataset, batch_size: int, shuffle: bool = True,
                 drop_last: bool = True) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self) -> Iterator[torch.Tensor]:
        n = len(self.dataset)
        device = self.dataset.device
        order = torch.randperm(n, device=device) if self.shuffle else torch.arange(n, device=device)
        for b in range(len(self)):
            yield self.dataset.gather(order[b * self.batch_size:(b + 1) * self.batch_size])


__all__ = ["VRAMBatchLoader", "VRAMShardedDataset"]
