"""VADMamba training entry point.

Examples::

    uv run python Train.py --dataset_type ped2
    uv run python Train.py --dataset_type avenue --stages pred --epochs 30
    uv run python Train.py --dataset_type ped2 --stages recon --pretrained_pred experiments/ped2/default/models/pred_best.pth
    uv run python Train.py --dataset_type ped2 --run_name amp16 --amp true    # a second run beside "default"

Everything a run produces goes to ``<exp_dir>/<dataset>/<run_name>/`` (see ``tools.core.paths.run_directories``);
each invocation also appends to the task index ``<exp_dir>/index.jsonl`` (``logger.task_log``).
"""

import argparse
import os

from tools.core.environment import configure_cluster_threads

configure_cluster_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))  # before NumPy/PyTorch load

import torch  # noqa: E402

from evaluate.evaluator import Evaluator  # noqa: E402
from gpu_accelerator.device import describe_device, enable_hardware_acceleration, setup_device  # noqa: E402
from logger.task_log import TaskLog  # noqa: E402
from preprocess.config_loader import DEFAULT_CONFIG_PATH, load_dataset_config  # noqa: E402
from preprocess.dataset import VideoClipDataset  # noqa: E402
from preprocess.resolver import resolve_dataset_paths  # noqa: E402
from preprocess.sharding import VRAMBatchLoader, VRAMShardedDataset  # noqa: E402
from tools.core.parsing import str2bool  # noqa: E402
from tools.core.paths import DEFAULT_RUN_NAME, run_directories  # noqa: E402
from tools.core.reproducibility import set_seed  # noqa: E402
from train.trainer import Trainer  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VADMamba training")
    p.add_argument("--dataset_type", required=True, help="profile name in the dataset config")
    p.add_argument("--run_name", default=DEFAULT_RUN_NAME,
                   help="run folder under <exp_dir>/<dataset>/ (one folder per experiment variant)")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="dataset config JSON (falls back to .template)")
    p.add_argument("--stages", nargs="+", choices=["pred", "recon"], default=None, help="stages to train, in order")
    p.add_argument("--gpus", nargs="+", default=None, help="GPU indices, or 'cpu'")
    p.add_argument("--dataset_path", default=None)
    p.add_argument("--gt_dir", default=None)
    p.add_argument("--labels_path", default=None)
    p.add_argument("--exp_dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None, help="overrides optimizer.lr")
    p.add_argument("--t_length", type=int, default=None)
    p.add_argument("--h", type=int, default=None)
    p.add_argument("--w", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--amp", type=str2bool, default=None, help="float16 autocast on CUDA")
    p.add_argument("--vram_cache", type=str2bool, default=None, help="cache training frames in GPU memory")
    p.add_argument("--resume", type=str2bool, default=None, help="continue from <stage>_last.pth")
    p.add_argument("--early_stop", type=str2bool, default=None)
    p.add_argument("--flownet_weights", default=None)
    p.add_argument("--pretrained_pred", default=None)
    p.add_argument("--pretrained_recon", default=None)
    p.add_argument("--allow_pickle", type=str2bool, default=None,
                   help="allow fully pickled checkpoints (e.g. released VADMamba weights); trusted files only")
    return p.parse_args(argv)


def build_train_loader(cfg, train_folder: str, device: torch.device):
    """VRAM-cached loader when requested and it fits, else a disk-streaming DataLoader."""
    if cfg.get("vram_cache") and device.type == "cuda":
        try:
            cache = VRAMShardedDataset(train_folder, cfg.h, cfg.w, cfg.t_length, device)
            return VRAMBatchLoader(cache, cfg.batch_size, shuffle=True, drop_last=True)
        except MemoryError as err:
            print(f"[VRAM cache] {err}; streaming frames from disk instead", flush=True)
    dataset = VideoClipDataset(train_folder, cfg.h, cfg.w, cfg.t_length)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )


def main(argv=None) -> dict[str, float]:
    args = parse_args(argv)
    overrides = {k: v for k, v in vars(args).items() if k not in ("dataset_type", "config", "lr", "run_name")}
    if args.lr is not None:
        overrides["optimizer"] = {"lr": args.lr}
    cfg = load_dataset_config(args.dataset_type, args.config, overrides)

    dirs = run_directories(cfg.exp_dir, cfg.dataset_type, args.run_name)
    with TaskLog("train", dirs, cfg.dataset_type, args.run_name, cfg.to_dict()) as task:
        set_seed(cfg.seed)
        device = setup_device(cfg.get("gpus"))
        enable_hardware_acceleration(benchmark=True, tf32=bool(cfg.get("tf32", False)))
        print(f"Device: {describe_device(device)}")
        print(f"Config: {cfg.to_dict()}", flush=True)

        train_folder, test_folder = resolve_dataset_paths(cfg)
        train_loader = build_train_loader(cfg, train_folder, device)
        if len(train_loader) == 0:
            raise ValueError("Training split yields no batch: videos shorter than t_length + 1 or batch too large")
        evaluator = Evaluator(test_folder, cfg, device)
        print(f"Train: {len(train_loader)} batches of {cfg.batch_size} clips | test: {len(evaluator.dataset)} clips in "
              f"{len(evaluator.windows)} videos", flush=True)

        trainer = Trainer(cfg, device, train_loader, evaluator, dirs["models"])
        best = trainer.fit()
        task.metrics.update({f"best_auc_{stage}": auc for stage, auc in best.items()})
        task.notes["epochs_logged"] = len(trainer.history)
        return best


if __name__ == "__main__":
    main()
