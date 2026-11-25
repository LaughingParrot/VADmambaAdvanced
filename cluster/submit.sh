#!/usr/bin/env bash
# Submit a training or evaluation job whose outputs land in the run's own folder.
#
#   bash cluster/submit.sh train --dataset_type ped2 [--run_name base] [other Train.py flags]
#   bash cluster/submit.sh eval  --dataset_type ped2 --run_name base
#   bash cluster/submit.sh train --follow --dataset_type avenue --run_name amp --amp true
#   bash cluster/submit.sh train --sbatch "--time=12:00:00" --dataset_type ped2
#
# --follow        stream the job's output after submission (Ctrl+C detaches; the job keeps running)
# --sbatch "..."  extra sbatch options
#
# Slurm output : <exp_dir>/<dataset>/<run>/jobs/vad-<task>-<dataset>-<run>_<jobid>.{out,err}
# Task log     : <exp_dir>/<dataset>/<run>/logs/<task>_<timestamp>_job<jobid>.log
# Task index   : <exp_dir>/index.jsonl   (uv run python -m tools.reporting.collect_runs)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

usage() { echo "usage: bash cluster/submit.sh {train|eval} [--follow] [--sbatch \"opts\"] --dataset_type NAME [flags]" >&2; exit 2; }

task="${1:-}"
case "$task" in train|eval) shift ;; *) usage ;; esac

follow=0
extra_sbatch=""
args=()
dataset=""
run="default"
exp_dir="experiments"
while [ $# -gt 0 ]; do
    case "$1" in
        --follow) follow=1; shift; continue ;;
        --sbatch) extra_sbatch="${2:-}"; shift 2; continue ;;
        --dataset_type) dataset="${2:-}" ;;
        --dataset_type=*) dataset="${1#*=}" ;;
        --run_name) run="${2:-}" ;;
        --run_name=*) run="${1#*=}" ;;
        --exp_dir) exp_dir="${2:-}" ;;
        --exp_dir=*) exp_dir="${1#*=}" ;;
    esac
    args+=("$1")
    shift
done
[ -n "$dataset" ] || { echo "--dataset_type is required" >&2; usage; }
case "$run" in */*|.*|"") echo "--run_name must be a plain folder name" >&2; exit 2 ;; esac

case "$exp_dir" in /*) base="$exp_dir" ;; *) base="$REPO/$exp_dir" ;; esac
jobs_dir="$base/$dataset/$run/jobs"
mkdir -p "$jobs_dir"
name="vad-$task-$dataset-$run"

# shellcheck disable=SC2086
out=$(VAD_REPO="$REPO" sbatch --parsable --job-name="$name" \
    --output="$jobs_dir/%x_%j.out" --error="$jobs_dir/%x_%j.err" $extra_sbatch \
    "cluster/slurm/$task.slurm" "${args[@]}")
job_id="${out%%;*}"
file="$jobs_dir/${name}_${job_id}.out"
echo "Submitted job $job_id ($name)"
echo "  Slurm output : $file"
echo "  Run folder   : $base/$dataset/$run"
echo "  Monitor      : bash cluster/monitor.sh $job_id"

if [ "$follow" -eq 1 ]; then
    echo "Waiting for the job to start ..."
    while [ ! -f "$file" ]; do sleep 2; done
    trap 'echo; echo "Detached; job $job_id keeps running. Re-attach: bash cluster/monitor.sh $job_id"; exit 0' INT
    tail -n 40 -f "$file"
fi
