"""Upload a run's checkpoints and logs to a private Kaggle dataset, once or whenever they change.

What is uploaded, from ``<exp_dir>/<dataset>/<run_name>/``:

* ``models/*_best.pth`` (``--include_last`` adds ``*_last.pth`` for resuming elsewhere);
* ``logs/`` (every task log and config snapshot of the run);
* ``results/`` only with ``--include_results``;
* ``run_tasks.json``: this run's entries of the task index.

Credentials are read only from ``~/.kaggle/kaggle.json`` or the ``KAGGLE_USERNAME`` / ``KAGGLE_KEY``
environment variables. The script never looks for a key inside the repository, so one can't be
committed by accident. The ``kaggle`` package is not a project dependency; run with ``--with kaggle``::

    uv run --with kaggle python -m kaggle_sync.sync --dataset_type ped2 --run_name base --once
    uv run --with kaggle python -m kaggle_sync.sync --dataset_type ped2 --run_name base --interval 300
    uv run --with kaggle python -m kaggle_sync.sync --dataset_type ped2 --run_name base --dry_run

The dataset is created private (``--public`` to change that); its slug defaults to
``<kaggle user>/vadmamba-<dataset>-<run>``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import tempfile
import time

from logger.task_log import TaskLog, merge_tasks, read_index
from tools.core.paths import DEFAULT_RUN_NAME, run_directories


# ----------------------------------------------------------------------------- credentials / API
def credentials_available() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    config_dir = os.environ.get("KAGGLE_CONFIG_DIR", os.path.expanduser("~/.kaggle"))
    return os.path.isfile(os.path.join(config_dir, "kaggle.json"))


def kaggle_api():
    """Authenticated ``KaggleApi`` (raises with an actionable message when unavailable)."""
    if not credentials_available():
        raise RuntimeError("No Kaggle credentials: put kaggle.json in ~/.kaggle/ (chmod 600) or set "
                           "KAGGLE_USERNAME and KAGGLE_KEY. Never put the key inside the repository.")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as err:
        raise RuntimeError("The kaggle package is not installed; run with "
                           "'uv run --with kaggle python -m kaggle_sync.sync ...'") from err
    api = KaggleApi()
    api.authenticate()
    return api


def kaggle_username(api=None) -> str | None:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    if api is not None:
        try:
            return api.get_config_value("username")
        except Exception:  # noqa: BLE001 - API versions differ
            return None
    return None


def default_slug(username: str, dataset_type: str, run_name: str) -> str:
    """``<user>/vadmamba-<dataset>-<run>`` reduced to Kaggle's allowed characters (3-50, a-z 0-9 -)."""
    name = re.sub(r"[^a-z0-9-]+", "-", f"vadmamba-{dataset_type}-{run_name}".lower()).strip("-")
    name = re.sub(r"-{2,}", "-", name)[:50].rstrip("-")
    return f"{username}/{name}"


# ----------------------------------------------------------------------------- staging
def watched_files(dirs: dict, include_last: bool = False) -> list[str]:
    patterns = ["*_best.pth"] + (["*_last.pth"] if include_last else [])
    files = [p for pat in patterns for p in glob.glob(os.path.join(dirs["models"], pat))]
    return sorted(files)


def stage_run(dirs: dict, staging: str, slug: str, title: str, include_last: bool = False,
              include_results: bool = False, public: bool = False) -> dict:
    """Copy the run's files into ``staging`` with Kaggle's ``dataset-metadata.json``; return a manifest."""
    os.makedirs(staging, exist_ok=True)
    manifest: dict = {"models": [], "logs": [], "results": []}
    for path in watched_files(dirs, include_last):
        shutil.copy2(path, os.path.join(staging, os.path.basename(path)))
        manifest["models"].append(os.path.basename(path))
    for key, enabled in (("logs", True), ("results", include_results)):
        if enabled and os.path.isdir(dirs[key]):
            target = os.path.join(staging, key)
            shutil.copytree(dirs[key], target, dirs_exist_ok=True)
            manifest[key] = sorted(os.listdir(target))
    run_root = os.path.normcase(os.path.abspath(dirs["root"]))
    tasks = [t for t in merge_tasks(read_index(dirs["index"]))
             if os.path.normcase(os.path.abspath(t.get("run_dir", ""))) == run_root]
    with open(os.path.join(staging, "run_tasks.json"), "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=1)
    metadata = {"title": title, "id": slug, "licenses": [{"name": "CC0-1.0"}], "isPrivate": not public}
    with open(os.path.join(staging, "dataset-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=1)
    return manifest


def upload(api, staging: str, slug: str, note: str, public: bool = False) -> None:
    """Create the dataset on first use, otherwise add a version."""
    owner = slug.split("/", 1)[0]
    try:
        exists = any(d.ref.lower() == slug.lower() for d in api.dataset_list(user=owner, search=slug.split("/")[-1]))
    except Exception:  # noqa: BLE001 - listing can fail; creating then tells us
        exists = False
    if exists:
        api.dataset_create_version(folder=staging, version_notes=note, quiet=False, dir_mode="zip")
    else:
        api.dataset_create_new(folder=staging, public=public, quiet=False, dir_mode="zip")
    print(f"Uploaded -> https://www.kaggle.com/datasets/{slug}", flush=True)


def sync_once(dirs: dict, slug: str, title: str, args, api=None, note: str | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="vad_kaggle_") as staging:
        manifest = stage_run(dirs, staging, slug, title, args.include_last, args.include_results, args.public)
        if not manifest["models"]:
            raise FileNotFoundError(f"No checkpoint matching *_best.pth in {dirs['models']}")
        size = sum(os.path.getsize(os.path.join(staging, m)) for m in manifest["models"]) / 2 ** 20
        note = note or f"{', '.join(manifest['models'])} ({size:.1f} MB) {time.strftime('%Y-%m-%d %H:%M:%S')}"
        print(f"Staged {manifest['models']} + {len(manifest['logs'])} log file(s) for {slug}", flush=True)
        if args.dry_run:
            print("Dry run: nothing uploaded", flush=True)
        else:
            upload(api, staging, slug, note, args.public)
    return {"slug": slug, "models": manifest["models"], "size_mb": round(size, 1), "dry_run": bool(args.dry_run)}


# ----------------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sync a run's checkpoints and logs to a Kaggle dataset")
    p.add_argument("--dataset_type", required=True)
    p.add_argument("--run_name", default=DEFAULT_RUN_NAME)
    p.add_argument("--exp_dir", default="experiments")
    p.add_argument("--slug", default=None, help="owner/dataset-name (default <user>/vadmamba-<dataset>-<run>)")
    p.add_argument("--title", default=None)
    p.add_argument("--include_last", action="store_true", help="also upload *_last.pth (for resuming elsewhere)")
    p.add_argument("--include_results", action="store_true", help="also upload results/ (per-clip scores)")
    p.add_argument("--public", action="store_true", help="create the dataset public (default private)")
    p.add_argument("--once", action="store_true", help="upload once and exit (default: watch for new checkpoints)")
    p.add_argument("--interval", type=int, default=300, help="seconds between checks in watch mode")
    p.add_argument("--dry_run", action="store_true", help="stage files and print what would be uploaded")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dirs = run_directories(args.exp_dir, args.dataset_type, args.run_name)
    api = None if args.dry_run else kaggle_api()
    user = kaggle_username(api) or ("you" if args.dry_run else None)
    if args.slug is None and user is None:
        raise SystemExit("Could not read the Kaggle username; pass --slug owner/name")
    slug = args.slug or default_slug(user, args.dataset_type, args.run_name)
    title = args.title or f"VADMamba {args.dataset_type} {args.run_name}"[:50]

    if args.once or args.dry_run:
        with TaskLog("kaggle_sync", dirs, args.dataset_type, args.run_name, vars(args)) as task:
            task.notes.update(sync_once(dirs, slug, title, args, api))
        return

    print(f"Watching {dirs['models']} every {args.interval}s -> {slug} (Ctrl+C to stop)", flush=True)
    seen: dict[str, float] = {}
    while True:
        current = {p: os.path.getmtime(p) for p in watched_files(dirs, args.include_last)}
        if current and current != seen:
            time.sleep(5)  # let a checkpoint that is being written finish
            with TaskLog("kaggle_sync", dirs, args.dataset_type, args.run_name, vars(args)) as task:
                task.notes.update(sync_once(dirs, slug, title, args, api))
            seen = current
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
