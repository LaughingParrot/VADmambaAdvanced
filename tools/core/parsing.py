"""Command-line value parsing."""

from typing import Any


def str2bool(value: Any) -> bool:
    """Interpret ``true/1/yes/t/y`` (any case) and real booleans as ``True``; everything else is ``False``."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "t", "y")


__all__ = ["str2bool"]
