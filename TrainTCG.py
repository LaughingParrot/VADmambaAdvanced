"""TCG-Mamba training entry point (grey-input extension of VADMamba).

Model selection is label-free (pseudo-anomaly AUC on held-out normal frames). With
``--report_test true`` the test AUC is printed after each evaluation for reporting only.

Examples::

    uv run python TrainTCG.py --dataset_type ped2
    uv run python TrainTCG.py --dataset_type avenue --set stem_strides=[1,2,4] --run_name multistride
    uv run python TrainTCG.py --dataset_type shanghaitech --set target_mode=grey --run_name grey2grey
"""

import argparse
import json
import os

from tools.core.environment import configure_cluster_threads

configure_cluster_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))  # before NumPy/PyTorch load

from evaluate.tcg_evaluator import make_loader  # noqa: E402
from gpu_accelerator.device import describe_device, enable_hardware_acceleration, setup_device  # noqa: E402
from logger.feature_ledger import FeatureLedger  # noqa: E402
from logger.logger import setup_logger  # noqa: E402
from model.tcg_mamba import required_divisor  # noqa: E402
from preprocess.config_loader import load_dataset_config  # noqa: E402
from preprocess.resolver import resolve_dataset_paths  # noqa: E402
from preprocess.tcg_data import build_tcg_datasets  # noqa: E402
from tcg_cli import add_common_args, overrides_from_args  # noqa: E402
from tools.core.parsing import str2bool  # noqa: E402
from tools.core.paths import run_directories  # noqa: E402
from tools.core.reproducibility import set_seed  # noqa: E402
from train.tcg_trainer import TCGTrainer  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TCG-Mamba training")
    add_common_args(p)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--eval_every", type=int, default=None)
    p.add_argument("--resume", type=str2bool, default=None)
    p.add_argument("--report_test", type=str2bool, default=False,
                   help="also print test AUC after each evaluation (reporting only, never used for selection)")
    return p.parse_args(argv)


def check_sizes(cfg) -> None:
    div = required_divisor(cfg)
    crop = cfg.tcg.get("crop_size")
    for name, size in (("h", cfg.h), ("w", cfg.w)) + ((("crop_size", crop),) if crop else ()):
        if size % div:
            raise ValueError(f"{name}={size} must be a multiple of {div} for {len(cfg.depths)} stages")
    if cfg.tcg["flow_teacher_weight"] > 0 and (crop or cfg.h) % 64:
        raise ValueError("The FlowNet2 teacher needs crop/frame sizes that are multiples of 64")


def main(argv=None):
    args = parse_args(argv)
    overrides = overrides_from_args(args, ("dataset_type", "config", "lr", "report_test"))
    if args.lr is not None:
        overrides["optimizer"] = {"lr": args.lr}
    cfg = load_dataset_config(args.dataset_type, args.config, overrides)
    check_sizes(cfg)
    dirs = run_directories(cfg.exp_dir, os.path.join(cfg.dataset_type, args.run_name))
    logger = setup_logger(dirs["logs"], "train_log.txt", cfg.dataset_type)
    try:
        set_seed(cfg.seed)
        device = setup_device(cfg.get("gpus"))
        enable_hardware_acceleration(benchmark=True, tf32=bool(cfg.get("tf32", False)))
        print(f"Device: {describe_device(device)}")
        print(f"Config: {json.dumps(cfg.to_dict(), default=str)}", flush=True)
        ledger = FeatureLedger(cfg, args.run_name)
        print(ledger.describe("train"), flush=True)
        train_folder, test_folder = resolve_dataset_paths(cfg)
        data = build_tcg_datasets(cfg, train_folder, test_folder if args.report_test else None)
        print(f"Splits: {data['split']}", flush=True)
        train_loader = make_loader(data["train"], cfg, shuffle=True, batch_size=cfg.batch_size, drop_last=True,
                                   device=device)
        if len(train_loader) == 0:
            raise ValueError("Training split yields no batch")
        trainer = TCGTrainer(cfg, device, train_loader, make_loader(data["calib"], cfg, device=device),
                             make_loader(data["select"], cfg, device=device), dirs["models"],
                             make_loader(data["test"], cfg, device=device) if "test" in data else None,
                             data.get("test_labels"), ledger=ledger)
        return trainer.fit()
    finally:
        logger.close()


if __name__ == "__main__":
    main()
