"""VADMamba evaluation entry point.

Scores the test split with the FP stream, the FR stream or both (clip-level fusion).
Checkpoints default to ``<exp_dir>/<dataset_type>/<run_name>/models/{pred,recon}_best.pth``.

Examples::

    uv run python Evaluate.py --dataset_type ped2
    uv run python Evaluate.py --dataset_type ped2 --pred_ckpt ped2_FP.pth --recon_ckpt ped2_FR.pth --allow_pickle true
"""

import argparse
import datetime
import os

from tools.core.environment import configure_cluster_threads

configure_cluster_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))  # before NumPy/PyTorch load

from evaluate.evaluator import Evaluator  # noqa: E402
from gpu_accelerator.device import describe_device, enable_hardware_acceleration, setup_device  # noqa: E402
from logger.task_log import TaskLog  # noqa: E402
from model.checkpoint import build_flow_net, load_model_weights  # noqa: E402
from model.vadmamba import build_pred_model, build_recon_model  # noqa: E402
from preprocess.config_loader import DEFAULT_CONFIG_PATH, load_dataset_config  # noqa: E402
from preprocess.resolver import resolve_dataset_paths  # noqa: E402
from tools.core.parsing import str2bool  # noqa: E402
from tools.core.paths import DEFAULT_RUN_NAME, ensure_directory, run_directories, stage_checkpoint  # noqa: E402
from tools.core.reproducibility import set_seed  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VADMamba evaluation")
    p.add_argument("--dataset_type", required=True)
    p.add_argument("--run_name", default=DEFAULT_RUN_NAME, help="run folder under <exp_dir>/<dataset>/")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p.add_argument("--streams", nargs="+", choices=["pred", "recon"], default=["pred", "recon"])
    p.add_argument("--pred_ckpt", default=None, help="FP checkpoint (default: <exp>/<dataset>/<run>/models/pred_best.pth)")
    p.add_argument("--recon_ckpt", default=None, help="FR checkpoint (default: <exp>/<dataset>/<run>/models/recon_best.pth)")
    p.add_argument("--gpus", nargs="+", default=None)
    p.add_argument("--dataset_path", default=None)
    p.add_argument("--gt_dir", default=None)
    p.add_argument("--labels_path", default=None)
    p.add_argument("--exp_dir", default=None)
    p.add_argument("--t_length", type=int, default=None)
    p.add_argument("--h", type=int, default=None)
    p.add_argument("--w", type=int, default=None)
    p.add_argument("--test_batch_size", type=int, default=None)
    p.add_argument("--num_workers_test", type=int, default=None)
    p.add_argument("--amp", type=str2bool, default=None)
    p.add_argument("--flownet_weights", default=None)
    p.add_argument("--allow_pickle", type=str2bool, default=None,
                   help="allow fully pickled checkpoints (released VADMamba weights); trusted files only")
    p.add_argument("--save_scores", type=str2bool, default=True, help="write per-clip scores to results/")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    skip = ("dataset_type", "config", "streams", "pred_ckpt", "recon_ckpt", "save_scores", "run_name")
    cfg = load_dataset_config(args.dataset_type, args.config, {k: v for k, v in vars(args).items() if k not in skip})
    dirs = run_directories(cfg.exp_dir, cfg.dataset_type, args.run_name)
    with TaskLog("eval", dirs, cfg.dataset_type, args.run_name, cfg.to_dict()) as task:
        set_seed(cfg.seed)
        device = setup_device(cfg.get("gpus"))
        enable_hardware_acceleration(benchmark=True, tf32=bool(cfg.get("tf32", False)))
        print(f"Device: {describe_device(device)}", flush=True)
        allow_pickle = bool(cfg.get("allow_pickle", False))

        _, test_folder = resolve_dataset_paths(cfg)
        pred = recon = flow = None
        if "pred" in args.streams:
            path = args.pred_ckpt or stage_checkpoint(dirs["models"], "pred", "best")
            print(f"FP weights: {path}")
            pred = load_model_weights(build_pred_model(cfg), path, device, allow_pickle)
        if "recon" in args.streams:
            path = args.recon_ckpt or stage_checkpoint(dirs["models"], "recon", "best")
            print(f"FR weights: {path}")
            recon = load_model_weights(build_recon_model(cfg), path, device, allow_pickle)
            flow = build_flow_net(cfg.get("flownet_weights"), device, allow_pickle)

        evaluator = Evaluator(test_folder, cfg, device)
        print(f"Evaluation of {cfg.dataset_type}: {len(evaluator.dataset)} clips in {len(evaluator.windows)} videos",
              flush=True)
        result = evaluator.evaluate(pred, recon, flow)
        print(f"The result of {cfg.dataset_type}: {result.summary()}", flush=True)
        if args.save_scores:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(ensure_directory(dirs["results"]), f"scores_{stamp}.npz")
            result.save(path)
            print(f"Per-clip scores saved to {path}", flush=True)
            task.notes["scores"] = path
        task.metrics.update({k: v for k, v in (("auc", result.auc), ("auc_pred", result.auc_pred),
                                               ("auc_recon", result.auc_recon)) if v is not None})
        task.notes["streams"] = list(args.streams)
        return result


if __name__ == "__main__":
    main()
