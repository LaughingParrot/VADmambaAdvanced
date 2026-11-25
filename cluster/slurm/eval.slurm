#!/bin/bash
# VADMamba evaluation job. Submit it with cluster/submit.sh (see train.slurm for where outputs go).
#SBATCH --job-name=vad-eval
#SBATCH --partition=gpu-short
#SBATCH --exclude=csis.mn1
#SBATCH --gres=gpu:a100-80gb:1
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
cd "${VAD_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck disable=SC1091
source cluster/common.sh
vad_threads
PY="$(vad_python)"
vad_job_banner "$PY"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

$PY Evaluate.py "$@"
echo "Job finished: $(date '+%Y-%m-%d %H:%M:%S')"
