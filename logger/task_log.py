"""One record per task invocation (training, evaluation, export, sync), in one predictable place.

Every invocation of an entry point is a *task*. A task

* writes its console output to its own file, ``<run>/logs/<task>_<timestamp>[_job<id>].log``
  (never appended to an earlier task's log, so two runs can't interleave in one file);
* saves the resolved configuration next to it (``<same name>.config.json``);
* appends two lines to the shared task index ``<exp_dir>/index.jsonl``: one when it starts
  (``status: running``) and one when it ends (``ok`` or ``failed``, with its metrics, duration and
  error). A task killed by Slurm (timeout, out of memory) keeps only its ``running`` line; together
  with its job id that is enough to find what happened in ``<run>/jobs/``.

``tools.reporting.collect_runs`` turns the index into a table of every task of every run.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import platform
import sys
import time
import traceback
from collections.abc import Mapping
from typing import Any

from .logger import DualLogger, git_state, log_run_header, slurm_state


def _clean(value: Any) -> Any:
    """JSON-safe copy: non-finite floats become ``None``, unknown objects their ``str``."""
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    try:
        return _clean(float(value))
    except (TypeError, ValueError):
        return str(value)


def append_index(index_path: str, record: Mapping[str, Any]) -> None:
    """Append one JSON line to the task index (one ``write`` call per line)."""
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    line = json.dumps(_clean(record), sort_keys=True) + "\n"
    with open(index_path, "a", encoding="utf-8") as f:
        f.write(line)


class TaskLog:
    """Context manager around one task: per-task log file, config snapshot and index entries.

    Example::

        with TaskLog("train", dirs, cfg.dataset_type, run_name, cfg.to_dict()) as task:
            ...
            task.metrics.update(best_auc=0.97)
    """

    def __init__(self, task: str, dirs: Mapping[str, str], dataset_type: str, run_name: str,
                 config: Mapping[str, Any] | None = None, argv: list[str] | None = None) -> None:
        self.task, self.dirs, self.dataset_type, self.run_name = task, dirs, dataset_type, run_name
        self.config = dict(config or {})
        self.argv = list(sys.argv if argv is None else argv)
        self.slurm = slurm_state()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        job = f"_job{self.slurm['job_id']}" if "job_id" in self.slurm else ""
        self.task_id = f"{task}_{stamp}{job}"
        n = 2
        while os.path.exists(os.path.join(dirs["logs"], f"{self.task_id}.log")):  # same second, same task
            self.task_id = f"{task}_{stamp}{job}_{n}"
            n += 1
        self.log_path = os.path.join(dirs["logs"], f"{self.task_id}.log")
        self.config_path = os.path.join(dirs["logs"], f"{self.task_id}.config.json")
        self.metrics: dict[str, Any] = {}
        self.notes: dict[str, Any] = {}
        self._logger: DualLogger | None = None
        self._start = 0.0

    # ---------------------------------------------------------------- records
    def _base(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "task": self.task, "dataset": self.dataset_type, "run": self.run_name,
                "run_dir": self.dirs["root"], "log": self.log_path, "host": platform.node(), **self.slurm,
                **{f"git_{k}": v for k, v in git_state().items()}}

    def __enter__(self) -> TaskLog:
        for key in ("logs", "models", "results"):
            os.makedirs(self.dirs[key], exist_ok=True)
        self._logger = DualLogger(self.log_path)
        sys.stdout = self._logger
        log_run_header(self.dataset_type, {"Task": self.task_id, "Run folder": self.dirs["root"],
                                           "Command": " ".join(self.argv)})
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(_clean(self.config), f, indent=1, sort_keys=True)
        self._start = time.time()
        append_index(self.dirs["index"], {**self._base(), "event": "start", "status": "running",
                                          "time": datetime.datetime.now().isoformat(timespec="seconds"),
                                          "command": " ".join(self.argv)})
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        status = "ok" if exc_type is None else ("interrupted" if exc_type is KeyboardInterrupt else "failed")
        record = {**self._base(), "event": "end", "status": status,
                  "time": datetime.datetime.now().isoformat(timespec="seconds"),
                  "seconds": round(time.time() - self._start, 1), "metrics": self.metrics, **self.notes}
        if exc is not None:
            record["error"] = f"{exc_type.__name__}: {exc}"
            print("".join(traceback.format_exception(exc_type, exc, tb)), flush=True)
        try:
            append_index(self.dirs["index"], record)
            print(f"Task {self.task_id} {status}; log {self.log_path}; index {self.dirs['index']}", flush=True)
        finally:
            if self._logger is not None:
                self._logger.close()


def read_index(index_path: str) -> list[dict]:
    """All index lines; a malformed line (e.g. a write cut by a kill) is skipped."""
    if not os.path.isfile(index_path):
        return []
    rows = []
    with open(index_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def merge_tasks(rows: list[dict]) -> list[dict]:
    """One entry per task: the start line updated by its end line (if any), in start order."""
    tasks: dict[str, dict] = {}
    for row in rows:
        entry = tasks.setdefault(row["task_id"], {})
        if row.get("event") == "start":
            entry.update({**row, "started": row.get("time")})
        else:
            entry.update({**row, "ended": row.get("time")})
        entry.pop("event", None)
        entry.pop("time", None)
    return list(tasks.values())


__all__ = ["TaskLog", "append_index", "merge_tasks", "read_index"]
