"""Memory unit conversion and frame-buffer size estimates."""


def bytes_to_mb(num_bytes: float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def estimate_frame_buffer_bytes(num_frames: int, h: int, w: int, c: int = 3, bytes_per_value: int = 1) -> int:
    """Bytes needed to hold ``num_frames`` frames of ``c x h x w`` values."""
    return int(num_frames) * c * h * w * bytes_per_value


__all__ = ["bytes_to_mb", "estimate_frame_buffer_bytes"]
