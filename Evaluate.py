"""Evaluate trained VADMamba checkpoints on the test split of a dataset profile.

Example:  python Evaluate.py --dataset ped2 --pred_ckpt best_pred.pth --recon_ckpt best_recon.pth
Give one checkpoint to score a single stream, or both for the mixed model.
"""

import argparse
import warnings

from preprocess.config_loader import DEFAULT_CONFIG_PATH, load_dataset_config
from tools import configure_gpus, get_device, set_seed

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VADMamba evaluation")
    p.add_argument("--dataset", required=True)
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p.add_argument("--gpus", nargs="+", type=str, default=None)
    p.add_argument("--pred_ckpt", default=None, help="prediction-stream checkpoint")
    p.add_argument("--recon_ckpt", default=None, help="reconstruction-stream checkpoint")
    for name, typ in (("t_length", int), ("test_batch_size", int), ("num_workers_test", int), ("seed", int),
                      ("dataset_path", str), ("flownet_weights", str)):
        p.add_argument(f"--{name}", type=typ, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.pred_ckpt or args.recon_ckpt):
        raise SystemExit("Provide --pred_ckpt and/or --recon_ckpt")
    overrides = {k: v for k, v in vars(args).items() if k not in ("dataset", "config", "pred_ckpt", "recon_ckpt")}
    cfg = load_dataset_config(args.dataset, args.config, overrides)

    configure_gpus(cfg.gpus)  # must precede any CUDA use
    from evaluate import Evaluator
    from model.builder import build_flow_net, build_pred_model, build_recon_model, load_checkpoint
    from preprocess.resolver import resolve_split_folders

    set_seed(cfg.seed)
    device = get_device()
    _, test_folder = resolve_split_folders(cfg.dataset_path)
    pred = load_checkpoint(build_pred_model(cfg), args.pred_ckpt, device) if args.pred_ckpt else None
    recon = load_checkpoint(build_recon_model(cfg), args.recon_ckpt, device) if args.recon_ckpt else None
    flow = build_flow_net(cfg.flownet_weights, device) if recon is not None else None

    print(f"Evaluation of {cfg.dataset_type}")
    for name, auc in Evaluator(test_folder, cfg, device).evaluate(pred, recon, flow).items():
        print(f"{name}: {auc * 100:.4f}%")


if __name__ == "__main__":
    main()
