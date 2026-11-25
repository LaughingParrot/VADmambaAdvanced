"""Run layout, per-task logs, task index, run summary and Kaggle staging (no network)."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import torch

from kaggle_sync.sync import default_slug, stage_run, sync_once
from logger.task_log import TaskLog, merge_tasks, read_index
from tools.core.paths import run_directories
from tools.reporting.collect_runs import collect, format_table


class TestTaskLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dirs = run_directories(self.tmp, "ped2", "base")

    def _run(self, task="train", fail=False, job=None):
        env = {"SLURM_JOB_ID": job, "SLURM_JOB_NAME": "vad-train-ped2-base"} if job else {}
        with mock.patch.dict(os.environ, env), redirect_stdout(io.StringIO()):
            try:
                with TaskLog(task, self.dirs, "ped2", "base", {"lr": 2e-4, "nested": {"x": float("nan")}},
                             argv=["Train.py", "--dataset_type", "ped2"]) as t:
                    print("hello from the task")
                    t.metrics["best_auc_pred"] = 0.97
                    if fail:
                        raise RuntimeError("boom")
            except RuntimeError:
                pass
        return t

    def test_one_log_per_invocation_and_index(self):
        a = self._run()
        b = self._run(task="eval", fail=True, job="4242")
        self.assertNotEqual(a.log_path, b.log_path)
        self.assertTrue(b.log_path.endswith("_job4242.log"))
        with open(a.log_path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("hello from the task", text)
        self.assertIn("Run folder", text)
        with open(a.config_path, encoding="utf-8") as f:
            self.assertIsNone(json.load(f)["nested"]["x"])  # NaN stored as null, file stays valid JSON
        tasks = merge_tasks(read_index(self.dirs["index"]))
        self.assertEqual([t["status"] for t in tasks], ["ok", "failed"])
        self.assertEqual(tasks[0]["metrics"]["best_auc_pred"], 0.97)
        self.assertIn("RuntimeError: boom", tasks[1]["error"])
        self.assertEqual(tasks[1]["job_id"], "4242")
        self.assertIs(sys.stdout, sys.__stdout__)  # stdout restored even after a failure

    def test_killed_task_stays_running_and_bad_line_is_skipped(self):
        self._run()
        with open(self.dirs["index"], "a", encoding="utf-8") as f:
            f.write(json.dumps({"task_id": "train_x_job9", "event": "start", "status": "running",
                                "dataset": "ped2", "run": "base", "task": "train"}) + "\n")
            f.write('{"truncated": \n')  # a line cut by a kill
        tasks = collect(self.tmp)
        self.assertEqual(tasks[-1]["status"], "running")
        table = format_table(tasks)
        self.assertIn("best_auc_pred", table)
        self.assertIn("running", table)
        self.assertEqual(len(collect(self.tmp, task="eval")), 0)


class TestKaggleStaging(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(default_slug("me", "shanghai_tech", "Base Run"), "me/vadmamba-shanghai-tech-base-run")
        self.assertLessEqual(len(default_slug("me", "x" * 80, "y").split("/")[1]), 50)

    def test_stage_run_and_dry_run(self):
        tmp = tempfile.mkdtemp()
        dirs = run_directories(tmp, "ped2", "base")
        with redirect_stdout(io.StringIO()), TaskLog("train", dirs, "ped2", "base", {}, argv=["Train.py"]):
            pass
        torch.save({"w": torch.zeros(2)}, os.path.join(dirs["models"], "pred_best.pth"))
        torch.save({"w": torch.zeros(2)}, os.path.join(dirs["models"], "pred_last.pth"))
        staging = os.path.join(tmp, "stage")
        manifest = stage_run(dirs, staging, "me/vadmamba-ped2-base", "t")
        self.assertEqual(manifest["models"], ["pred_best.pth"])  # *_last.pth only on request
        self.assertTrue(any(n.endswith(".log") for n in manifest["logs"]))
        with open(os.path.join(staging, "run_tasks.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)[0]["task"], "train")
        with open(os.path.join(staging, "dataset-metadata.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["isPrivate"])
        args = SimpleNamespace(include_last=True, include_results=False, public=False, dry_run=True)
        with redirect_stdout(io.StringIO()):
            out = sync_once(dirs, "me/vadmamba-ped2-base", "t", args)
        self.assertEqual(out["models"], ["pred_best.pth", "pred_last.pth"])


if __name__ == "__main__":
    unittest.main()
