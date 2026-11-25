"""Shared data folder: found through the worktree's git files, overridable, checkout-first lookup."""

import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from tools.core.data_root import ENV_VAR, data_output_path, data_root, git_common_dir, resolve_data_path


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class TestDataRoot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.top = os.path.realpath(self.tmp.name)  # parent folder holding the git dir and the data
        git = os.path.join(self.top, ".bare")
        os.makedirs(os.path.join(git, "worktrees", "extension"))
        _write(os.path.join(git, "worktrees", "extension", "commondir"), "../..\n")
        _write(os.path.join(self.top, ".git"), "gitdir: ./.bare\n")
        self.tree = os.path.join(self.top, "extension")
        _write(os.path.join(self.tree, ".git"), f"gitdir: {os.path.join(git, 'worktrees', 'extension')}\n")
        os.makedirs(os.path.join(self.top, "dataset", "benchmark", "ped2"))
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop(ENV_VAR, None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_linked_worktree_finds_the_parent(self):
        self.assertEqual(git_common_dir(self.tree), os.path.join(self.top, ".bare"))
        self.assertEqual(data_root(self.tree), self.top)

    def test_primary_tree_with_separate_git_dir_and_plain_clone(self):
        self.assertEqual(data_root(self.top), self.top)
        clone = os.path.join(self.top, "clone")
        os.makedirs(os.path.join(clone, ".git"))
        self.assertEqual(data_root(clone), clone)
        self.assertEqual(data_root(os.path.join(self.top, "no_git")), os.path.join(self.top, "no_git"))

    def test_environment_variable_wins(self):
        os.environ[ENV_VAR] = os.path.join(self.top, "scratch")
        self.assertEqual(data_root(self.tree), os.path.join(self.top, "scratch"))

    def test_resolution_order(self):
        rel = os.path.join("dataset", "benchmark", "ped2")
        cwd = os.getcwd()
        try:
            os.chdir(self.tree)  # not in the checkout -> shared folder
            self.assertEqual(resolve_data_path(rel, self.tree), os.path.normpath(os.path.join(self.top, rel)))
            os.makedirs(os.path.join(self.tree, rel))  # present in the checkout -> kept as given
            self.assertEqual(resolve_data_path(rel, self.tree), rel)
        finally:
            os.chdir(cwd)
        self.assertEqual(resolve_data_path("dataset/missing", self.tree), "dataset/missing")
        self.assertIsNone(resolve_data_path(None, self.tree))
        absolute = os.path.join(self.top, "elsewhere")
        self.assertEqual(resolve_data_path(absolute, self.tree), absolute)
        self.assertEqual(data_output_path("dataset/out", self.tree), os.path.normpath(os.path.join(self.top, "dataset/out")))


if __name__ == "__main__":
    unittest.main()
