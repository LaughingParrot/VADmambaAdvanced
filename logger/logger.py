"""Tee ``sys.stdout`` to the console and a log file, stamped with Git and environment metadata."""

import datetime
import os
import platform
import subprocess
import sys


class DualLogger:
    """Stream multiplexer writing every message to the terminal and a log file."""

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

    def isatty(self) -> bool:
        return False

    def close(self) -> None:
        if sys.stdout is self:
            sys.stdout = self.terminal
        if not self.log_file.closed:
            self.log_file.close()

    def __enter__(self) -> DualLogger:
        sys.stdout = self
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode("utf-8").strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def log_run_header(dataset_type: str | None = None) -> None:
    """Print timestamp, host, Python/PyTorch versions and Git state into the active streams."""
    import torch

    status = _git("status", "--porcelain")
    print("=" * 72)
    print(f"Timestamp   : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Host        : {platform.node()} ({platform.system()} {platform.release()})")
    print(f"Python      : {platform.python_version()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    if dataset_type:
        print(f"Dataset     : {dataset_type}")
    print(f"Git commit  : {_git('rev-parse', '--short', 'HEAD')} on {_git('rev-parse', '--abbrev-ref', 'HEAD')} "
          f"({'clean' if not status else 'uncommitted changes'})")
    print("=" * 72, flush=True)


def setup_logger(log_dir: str, filename: str = "log.txt", dataset_type: str | None = None) -> DualLogger:
    """Redirect ``sys.stdout`` through a :class:`DualLogger` and print the run header."""
    logger = DualLogger(os.path.join(log_dir, filename))
    sys.stdout = logger
    log_run_header(dataset_type)
    return logger


__all__ = ["DualLogger", "log_run_header", "setup_logger"]
