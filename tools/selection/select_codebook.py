"""Choose the codebook size by the rate-distortion rule (extension D10), without test labels.

Given TCG runs that differ only in ``tcg.codebook_size``, read the best normal-validation error
of each (``tcg_history.json``) and pick the **smallest** size whose error is within
``tolerance`` (default 2%) of the lowest one: the strongest compression of the bottleneck
(less capacity to represent anomalies) that does not underfit normal frames.

Example::

    uv run python -m tools.selection.select_codebook experiments/ped2/K16 experiments/ped2/K32 experiments/ped2/K50
"""

from __future__ import annotations

import argparse
import json
import os


def best_val_mse(run_dir: str) -> tuple[int, float]:
    with open(os.path.join(run_dir, "models", "tcg_history.json"), encoding="utf-8") as f:
        history = json.load(f)
    with open(os.path.join(run_dir, "logs", "train_log.txt"), encoding="utf-8") as f:
        log = f.read()
    marker = '"codebook_size": '
    size = int(log[log.index(marker) + len(marker):].split(",")[0].split("}")[0])
    errors = [h["val_mse"] for h in history if "val_mse" in h]
    if not errors:
        raise ValueError(f"{run_dir}: no evaluated epoch in the history")
    return size, min(errors)


def select_codebook_size(results: dict[int, float], tolerance: float = 0.02) -> int:
    """Smallest size whose error is within ``(1 + tolerance)`` of the minimum error."""
    floor = min(results.values())
    return min(k for k, err in results.items() if err <= floor * (1 + tolerance))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", help="run folders (experiments/<dataset>/<run_name>)")
    p.add_argument("--tolerance", type=float, default=0.02)
    args = p.parse_args(argv)
    results = dict(best_val_mse(r) for r in args.runs)
    for k in sorted(results):
        print(f"K={k:4d}  best normal-validation MSE {results[k]:.6f}")
    choice = select_codebook_size(results, args.tolerance)
    print(f"Selected codebook size: {choice} (smallest within {args.tolerance:.0%} of the best error)")
    return choice


if __name__ == "__main__":
    main()
