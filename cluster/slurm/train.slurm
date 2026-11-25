#!/bin/bash
# VADMamba training job. Submit it with cluster/submit.sh, which names the job and sends its
# stdout/stderr to <exp_dir>/<dataset>/<run>/jobs/. Running sbatch on this file directly writes
# them to slurm-<id>.out in the current folder instead.
#SBATCH --job-name=vad-train
#SBATCH --partition=gpu-1day
#SBATCH --exclude=csis.mn1
#SBATCH --gres=gpu:a100-80gb:1
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail
# Inside a job, BASH_SOURCE is Slurm's spooled copy of this file, so the checkout is taken from
# VAD_REPO (set by submit.sh) or the folder sbatch was called from.
cd "${VAD_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck disable=SC1091
source cluster/common.sh
vad_threads
PY="$(vad_python)"
vad_job_banner "$PY"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# The full task log goes to <run>/logs/ and the task is recorded in <exp_dir>/index.jsonl.
$PY Train.py "$@"
echo "Job finished: $(date '+%Y-%m-%d %H:%M:%S')"
