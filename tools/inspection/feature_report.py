"""Per-feature performance report from the feature ledger.

Reads ``<exp_dir>/<dataset>/feature_ledger.jsonl`` (written by ``TrainTCG.py`` and
``EvaluateTCG.py``), pools seeds of identical feature sets, and prints the effect of every
feature that was changed on its own between two feature sets.

Examples::

    uv run python -m tools.inspection.feature_report --dataset_type ped2
    uv run python -m tools.inspection.feature_report --dataset_type avenue --kind test
    uv run python -m tools.inspection.feature_report --dataset_type avenue --metrics pseudo_auc val_mse --json out.json
"""

import argparse
import json
import os

from logger.feature_ledger import LEDGER_NAME, attribute, format_report, load


def main(argv=None) -> str:
    p = argparse.ArgumentParser(description="Per-feature effects from the feature ledger")
    p.add_argument("--dataset_type", required=True)
    p.add_argument("--exp_dir", default="experiments")
    p.add_argument("--ledger", default=None, help=f"path of the ledger (default <exp_dir>/<dataset>/{LEDGER_NAME})")
    p.add_argument("--kind", default="train", choices=("train", "test", "eval"),
                   help="train: selected epoch of each run (label-free); test: EvaluateTCG reports")
    p.add_argument("--metrics", nargs="*", default=(), help="metric columns to show (default: headline metrics)")
    p.add_argument("--json", default=None, help="also write the one-feature effects to this JSON file")
    args = p.parse_args(argv)

    path = args.ledger or os.path.join(args.exp_dir, args.dataset_type, LEDGER_NAME)
    records = load(path)
    report = format_report(records, args.kind, tuple(args.metrics))
    print(f"Ledger: {path}\n{report}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(attribute([r for r in records if r.get("kind") == args.kind], args.kind), f,
                      indent=1, default=str)
    return report


if __name__ == "__main__":
    main()
