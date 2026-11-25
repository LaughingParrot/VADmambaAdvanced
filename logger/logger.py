"""Tee ``sys.stdout`` to the console and a log file."""

import os
import sys


class DualLogger:
    """Stream multiplexer writing to the terminal and a log file."""

    def __init__(self, filepath: str) -> None:
        log_dir = os.path.dirname(filepath)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        self.terminal = sys.stdout
        self.log_file = open(filepath, "a", encoding="utf-8")  # noqa: SIM115

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.log_file.write(message)
        self.flush()

    def flush(self) -> None:
        self.terminal.flush()
        self.log_file.flush()

    def close(self) -> None:
        if not self.log_file.closed:
            self.log_file.close()

    def __enter__(self) -> "DualLogger":
        sys.stdout = self
        return self

    def __exit__(self, *exc) -> None:
        sys.stdout = self.terminal
        self.close()
