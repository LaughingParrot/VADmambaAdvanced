"""Table of every task (train / eval / sync ...) of every run, from the task index.

Reads ``<exp_dir>/index.jsonl`` (written by ``logger.task_log.TaskLog``), joins each task's start
and end lines, and prints one row per task. A task with no end line is shown as ``running``; if it
ran under Slurm and is no longer in the queue, it was killed (timeout, out of memory), and its
Slurm output is in ``<run>/jobs/``. ``--csv`` writes the same table for spreadsheets.

Examples::

    uv run python -m tools.reporting.collect_runs
    uv run python -m tools.reporting.collect_runs --dataset ped2 --task eval
    uv run python -m tools.reporting.collect_runs --csv experiments/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import os

from logger.task_log import merge_tasks, read_index
from tools.core.paths import INDEX_NAME, experiments_root

COLUMNS = ("started", "dataset", "run", "task", "status", "seconds", "job_id", "git_commit", "git_dirty")


def collect(exp_dir: str = "experiments", dataset: str | None = None, run: str | None = None,
            task: str | None = None) -> list[dict]:
    rows = merge_tasks(read_index(os.path.join(experiments_root(exp_dir), INDEX_NAME)))
    return [r for r in rows if (dataset is None or r.get("dataset") == dataset)
            and (run is None or r.get("run") == run) and (task is None or r.get("task") == task)]


def flat_row(task: dict) -> dict:
    row = {c: task.get(c, "") for c in COLUMNS}
    for name, value in (task.get("metrics") or {}).items():
        row[name] = value
    row["log"] = task.get("log", "")
    row["error"] = task.get("error", "")
    return row


def format_table(tasks: list[dict]) -> str:
    if not tasks:
        return "No tasks recorded yet."
    rows = [flat_row(t) for t in tasks]
    metric_cols = sorted({k for r in rows for k in r} - set(COLUMNS) - {"log", "error"})
    cols = [*COLUMNS, *metric_cols]
    cells = [[_cell(r.get(c, "")) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(cols, widths, strict=True))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)) for row in cells]
    for r in rows:
        if r["error"]:
            lines.append(f"{r['run']} {r['task']} {r['started']}: {r['error']}  ({r['log']})")
    return "\n".join(lines)


def _cell(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return "" if value is None else str(value)


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description="Summarise every recorded task from the task index")
    p.add_argument("--exp_dir", default="experiments")
    p.add_argument("--dataset", default=None)
    p.add_argument("--run", default=None)
    p.add_argument("--task", default=None, help="train, eval, kaggle_sync, ...")
    p.add_argument("--csv", default=None, help="also write the table to this CSV file")
    args = p.parse_args(argv)
    tasks = collect(args.exp_dir, args.dataset, args.run, args.task)
    print(format_table(tasks))
    if args.csv and tasks:
        rows = [flat_row(t) for t in tasks]
        fields = list(dict.fromkeys(k for r in rows for k in r))
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.csv}")
    return tasks


if __name__ == "__main__":
    main()
