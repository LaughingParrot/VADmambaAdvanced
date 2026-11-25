"""Train VADMamba on any dataset profile from dataset/dataset_configs.json.

Example:  python Train.py --dataset ped2 --epochs 60
"""

import argparse
import os
import warnings

from preprocess.config_loader import DEFAULT_CONFIG_PATH, load_dataset_config
from tools import configure_gpus, ensure_directory, get_device, set_seed

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VADMamba training")
    p.add_argument("--dataset", required=True, help="profile name in the dataset config")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="dataset config JSON")
    p.add_argument("--gpus", nargs="+", type=str, default=None)
    p.add_argument("--task", type=int, choices=range(5), default=None, help="training stages (see train/trainer.py)")
    for name, typ in (("epochs", int), ("batch_size", int), ("t_length", int), ("num_workers", int),
                      ("h", int), ("w", int), ("seed", int), ("dataset_path", str), ("exp_dir", str),
                      ("flownet_weights", str), ("pretrained_pred", str), ("pretrained_recon", str)):
        p.add_argument(f"--{name}", type=typ, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {k: v for k, v in vars(args).items() if k not in ("dataset", "config")}
    cfg = load_dataset_config(args.dataset, args.config, overrides)

    configure_gpus(cfg.gpus)  # must precede any CUDA use
    from logger import DualLogger
    from train import Trainer

    set_seed(cfg.seed)
    run_dir = os.path.join(cfg.exp_dir, cfg.dataset_type, str(cfg.t_length))
    ensure_directory(run_dir)
    with DualLogger(os.path.join(run_dir, "log.txt")):
        print(f"Config: {cfg.to_dict()}")
        Trainer(cfg, get_device(), os.path.join(run_dir, "models")).fit()


if __name__ == "__main__":
    main()
