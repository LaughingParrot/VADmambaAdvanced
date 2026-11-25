"""Shared command-line handling of the TCG-Mamba entry points (``TrainTCG.py``, ``EvaluateTCG.py``)."""

import argparse
import json

from preprocess.config_loader import DEFAULT_CONFIG_PATH
from tools.core.parsing import str2bool


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset_type", required=True, help="profile name in the dataset config")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p.add_argument("--run_name", default="tcg", help="experiments/<dataset>/<run_name>/{models,logs,results}")
    p.add_argument("--set", dest="tcg_set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a tcg option, e.g. --set stem_strides=[1,2,4] --set scoring.use_regions=false "
                        "(VALUE is JSON; bare words are strings)")
    p.add_argument("--gpus", nargs="+", default=None)
    p.add_argument("--dataset_path", default=None)
    p.add_argument("--gt_dir", default=None)
    p.add_argument("--labels_path", default=None)
    p.add_argument("--exp_dir", default=None)
    p.add_argument("--h", type=int, default=None)
    p.add_argument("--w", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--amp", type=str2bool, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--num_workers_test", type=int, default=None)
    p.add_argument("--test_batch_size", type=int, default=None)
    p.add_argument("--flownet_weights", default=None)
    p.add_argument("--allow_pickle", type=str2bool, default=None)


def parse_tcg_overrides(items: list[str]) -> dict:
    """``["a=1", "scoring.topk=8"]`` -> ``{"a": 1, "scoring": {"topk": 8}}``."""
    out: dict = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


def overrides_from_args(args, skip: tuple[str, ...]) -> dict:
    overrides = {k: v for k, v in vars(args).items() if k not in skip and k not in ("tcg_set", "run_name")}
    tcg = parse_tcg_overrides(args.tcg_set)
    if tcg:
        overrides["tcg"] = tcg
    return overrides


__all__ = ["add_common_args", "overrides_from_args", "parse_tcg_overrides"]
