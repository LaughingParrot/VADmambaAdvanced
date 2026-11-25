"""TCG-Mamba evaluation: calibrated, label-free scoring of the test split.

Loads ``tcg_best.pth`` and the calibration saved with it (fitted on normal-validation data
and pseudo-anomalies only), scores the test videos and reports frame-level AUC:

* ``micro``  -- pooled over all frames, standard protocol (per-video min-max + Gaussian smoothing);
* ``macro``  -- mean of per-video AUCs (also common in the literature; never compare it to micro);
* ``causal`` -- calibrated scores with causal smoothing only (deployable online);
plus the same three for every scoring component, and the throughput (frames/s, scoring included).

Example::

    uv run python EvaluateTCG.py --dataset_type ped2
"""

import argparse
import datetime
import json
import os

from tools.core.environment import configure_cluster_threads

configure_cluster_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))  # before NumPy/PyTorch load

import numpy as np  # noqa: E402

from evaluate.calibrated_scoring import Calibration  # noqa: E402
from evaluate.labels import load_clip_labels  # noqa: E402
from evaluate.tcg_evaluator import TCGRunner, make_loader  # noqa: E402
from gpu_accelerator.device import describe_device, enable_hardware_acceleration, setup_device  # noqa: E402
from logger.feature_ledger import FeatureLedger  # noqa: E402
from logger.logger import setup_logger  # noqa: E402
from model.checkpoint import load_checkpoint_file  # noqa: E402
from model.tcg_mamba import build_tcg_model  # noqa: E402
from preprocess.config_loader import load_dataset_config  # noqa: E402
from preprocess.resolver import resolve_dataset_paths  # noqa: E402
from preprocess.tcg_dataset import TCGClipDataset  # noqa: E402
from tcg_cli import add_common_args, overrides_from_args  # noqa: E402
from tools.core.paths import ensure_directory, run_directories  # noqa: E402
from tools.core.reproducibility import set_seed  # noqa: E402
from train.tcg_trainer import BEST, CALIBRATION  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TCG-Mamba evaluation")
    add_common_args(p)
    p.add_argument("--ckpt", default=None, help=f"checkpoint (default: <run>/models/{BEST})")
    p.add_argument("--calibration", default=None, help=f"calibration JSON (default: <run>/models/{CALIBRATION})")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    cfg = load_dataset_config(args.dataset_type, args.config,
                              overrides_from_args(args, ("dataset_type", "config", "ckpt", "calibration")))
    dirs = run_directories(cfg.exp_dir, os.path.join(cfg.dataset_type, args.run_name))
    logger = setup_logger(dirs["logs"], "eval_log.txt", cfg.dataset_type)
    try:
        set_seed(cfg.seed)
        device = setup_device(cfg.get("gpus"))
        enable_hardware_acceleration(benchmark=True, tf32=bool(cfg.get("tf32", False)))
        print(f"Device: {describe_device(device)}", flush=True)
        ckpt_path = args.ckpt or os.path.join(dirs["models"], BEST)
        ckpt = load_checkpoint_file(ckpt_path, map_location="cpu")
        saved = ckpt.get("config", {})
        if "tcg" in saved:  # the architecture must match the trained model
            cfg.tcg = {**saved["tcg"], **{k: v for k, v in cfg.tcg.items() if k in ("scoring", "inference")}}
        model = build_tcg_model(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device).eval()
        cal_path = args.calibration or os.path.join(dirs["models"], CALIBRATION)
        with open(cal_path, encoding="utf-8") as f:
            calibration = Calibration.from_dict(json.load(f))
        print(f"Weights {ckpt_path} (epoch {ckpt['epoch']}); calibration {cal_path}; "
              f"components {calibration.admitted}, k {calibration.k}", flush=True)

        _, test_folder = resolve_dataset_paths(cfg)
        test_ds = TCGClipDataset(test_folder, cfg, train=False)
        labels = load_clip_labels(test_ds.video_lengths(), int(cfg.tcg["context"]), cfg.get("labels_path"),
                                  cfg.get("gt_dir"), cfg.get("gt_mismatch", "error"))
        report = TCGRunner(model, cfg, device).evaluate(make_loader(test_ds, cfg, device=device), labels,
                                                        calibration)
        print(f"The result of {cfg.dataset_type}: AUC micro {report['micro'] * 100:.2f}% | "
              f"macro {report['macro'] * 100:.2f}% | causal {report['causal'] * 100:.2f}% | "
              f"{report['fps']:.1f} frames/s (scoring included)", flush=True)
        for name, aucs in report["components"].items():
            tag = "admitted" if name in calibration.admitted else "not admitted"
            print(f"  {name:10s} micro {aucs['micro'] * 100:6.2f}% macro {aucs['macro'] * 100:6.2f}% ({tag})")
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(ensure_directory(dirs["results"]), f"tcg_scores_{stamp}.npz")
        names = list(test_ds.videos)
        np.savez(out, summary=json.dumps({k: v for k, v in report.items() if k != "scores"}, default=float),
                 **{f"scores/{names[i]}": s for i, s in report["scores"].items()})
        print(f"Per-video scores saved to {out}", flush=True)
        ledger = FeatureLedger(cfg, args.run_name)
        ledger.log("test", {"test_micro": report["micro"], "test_macro": report["macro"],
                            "test_causal": report["causal"], "fps": report["fps"],
                            "component": report["components"]},
                   epoch=ckpt["epoch"], admitted=list(calibration.admitted), checkpoint=ckpt_path)
        print(ledger.describe("test"), flush=True)
        print(f"Logged to {ledger.path}; per-feature summary: "
              f"uv run python -m tools.inspection.feature_report --dataset_type {cfg.dataset_type}", flush=True)
        return report
    finally:
        logger.close()


if __name__ == "__main__":
    main()
