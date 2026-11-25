"""One shared data folder for every checkout (branch) of this repository.

The branches (``main``, ``template``, ``extension``, ...) are worktrees of one repository. Datasets
and their archives are large, untracked and the same for every branch, so they are stored
**once**, in the ``dataset/`` folder of the repository's primary working tree, and every
worktree reads them from there::

    D:/Code/VADmamba/              <- primary working tree (branch ``main``) = data root
      .git | .bare                 <- the common git directory
      dataset/benchmark/...        <- frames and labels, ignored by git
      *.zip, *.tar.gz              <- raw archives, ignored by git
      template/  extension/        <- worktrees; they read ../dataset through this module

The data root is, in order:

1. the ``VAD_DATA_ROOT`` environment variable, when set (e.g. a cluster scratch disk);
2. the folder holding the repository's common git directory, found by following the
   ``.git`` file of a worktree (``gitdir:`` then ``commondir``), without running git;
3. the code root itself (a plain copy without git).

A relative data path from a config (``dataset/benchmark/ped2``) resolves to the first that
exists of ``<cwd>/<path>`` and ``<data root>/<path>``; absolute paths are kept as they are. A
path found nowhere is returned unchanged, so error messages still name what the config says.
"""

from __future__ import annotations

import os

ENV_VAR = "VAD_DATA_ROOT"
CODE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Config keys that name data on disk; they are resolved against the data root.
DATA_PATH_KEYS = ("dataset_path", "labels_path", "gt_dir")


def _read_gitdir(dotgit_file: str) -> str | None:
    with open(dotgit_file, encoding="utf-8") as f:
        line = f.read().strip()
    if not line.startswith("gitdir:"):
        return None
    target = line[len("gitdir:"):].strip()
    return os.path.normpath(os.path.join(os.path.dirname(dotgit_file), target))


def git_common_dir(code_root: str = CODE_ROOT) -> str | None:
    """The repository's common git directory for the checkout at ``code_root`` (None without git)."""
    dotgit = os.path.join(code_root, ".git")
    if os.path.isdir(dotgit):
        return dotgit
    if not os.path.isfile(dotgit):
        return None
    gitdir = _read_gitdir(dotgit)
    if gitdir is None:
        return None
    commondir = os.path.join(gitdir, "commondir")  # present in a linked worktree's private git dir
    if os.path.isfile(commondir):
        with open(commondir, encoding="utf-8") as f:
            return os.path.normpath(os.path.join(gitdir, f.read().strip()))
    return gitdir  # primary working tree with a separate git dir (``gitdir: ./.bare``)


def data_root(code_root: str = CODE_ROOT) -> str:
    """Folder whose ``dataset/`` holds the shared data (see the module docstring for the order)."""
    env = os.environ.get(ENV_VAR)
    if env:
        return os.path.abspath(env)
    common = git_common_dir(code_root)
    if common is not None:
        return os.path.dirname(common)
    return code_root


def resolve_data_path(path: str | None, code_root: str = CODE_ROOT) -> str | None:
    """Resolve a config data path: absolute as is, else ``<cwd>/path`` or ``<data root>/path``."""
    if not path or os.path.isabs(path) or os.path.exists(path):
        return path
    shared = os.path.normpath(os.path.join(data_root(code_root), path))
    return shared if os.path.exists(shared) else path


def data_output_path(path: str, code_root: str = CODE_ROOT) -> str:
    """Where a tool should *write* data: relative paths go under the data root."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(data_root(code_root), path))


__all__ = ["CODE_ROOT", "DATA_PATH_KEYS", "ENV_VAR", "data_output_path", "data_root", "git_common_dir",
           "resolve_data_path"]
