# Cluster execution

Scripts for running VADMamba on the Slurm cluster (A100 80 GB nodes). Everything a job produces goes into
the folder of the run it belongs to, so a run can be inspected, resumed, copied or deleted as one folder.

```
cluster/
├── submit.sh          # sbatch wrapper: names the job, sends its stdout/stderr to the run's jobs/ folder
├── monitor.sh         # follow a job (path asked from Slurm) or one of the latest task logs
├── common.sh          # Python selection (VAD_PYTHON / VAD_CONDA_ENV / uv / python), threads, job banner
├── slurm/
│   ├── train.slurm    # gpu-1day, 24 h, 8 CPUs, 1 × a100-80gb
│   └── eval.slurm     # gpu-short, 8 h, 4 CPUs, 1 × a100-80gb
└── remote/            # SSH keep-alive configuration and read-only connection diagnostics
```

## Where outputs go

```
experiments/                                    (git-ignored)
├── index.jsonl                                 # one start + one end line per task, every run, every dataset
└── <dataset>/<run_name>/                       # one folder per experiment variant
    ├── models/   pred_best.pth  pred_last.pth  recon_best.pth  recon_last.pth
    ├── logs/     train_20261126_101500_job12345.log  (+ .config.json, the resolved config)
    │             eval_20261126_180210_job12399.log
    ├── results/  scores_20261126_180955.npz
    └── jobs/     vad-train-ped2-base_12345.out / .err   (Slurm stdout/stderr)
```

* One log file **per invocation**: a resumed or repeated run never appends to an earlier log.
* Slurm output sits next to the run it belongs to, not loose in `experiments/`.
* `index.jsonl` answers "what ran, where, with which commit, did it finish, what did it score?":
  `uv run python -m tools.reporting.collect_runs [--dataset ped2] [--csv experiments/summary.csv]`.
  A task that has a start line but no end line was killed (timeout, out of memory); its Slurm `.err`
  in `<run>/jobs/` says why.

## Usage

```bash
# train in run folder experiments/ped2/base/, and stream the output
bash cluster/submit.sh train --follow --dataset_type ped2 --run_name base

# a variant in its own folder
bash cluster/submit.sh train --dataset_type ped2 --run_name amp --amp true

# resume after a timeout (same run folder)
bash cluster/submit.sh train --dataset_type ped2 --run_name base --resume true

# evaluate the run's best checkpoints
bash cluster/submit.sh eval --dataset_type ped2 --run_name base

# other resources
bash cluster/submit.sh train --sbatch "--time=12:00:00 --partition=gpu-short" --dataset_type ped2

# follow jobs and logs
bash cluster/monitor.sh            # menu
bash cluster/monitor.sh 12345      # one job
```

## Python environment on the nodes

`common.sh` picks the interpreter in this order:

1. `VAD_PYTHON`, an explicit command (`export VAD_PYTHON=~/venvs/vad/bin/python`);
2. `VAD_CONDA_ENV`, a conda environment to activate;
3. `uv run --locked python`, the project environment rebuilt from `uv.lock`;
4. `python` on `PATH`.

Data is read from the shared data folder (`tools/core/data_root.py`); set `VAD_DATA_ROOT` to a scratch disk
if the nodes see the data elsewhere. The cluster's SOP PDF is not tracked (`*.pdf` is ignored).
