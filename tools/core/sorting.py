"""Natural (human) ordering for frame and video names: ``frame_2`` sorts before ``frame_10``."""

import os
import re


def natural_sort_key(path: str) -> list[int | str]:
    """Sort key splitting the basename into integer and text chunks."""
    name = os.path.basename(os.path.normpath(str(path)))
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


__all__ = ["natural_sort_key"]
