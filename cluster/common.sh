#!/usr/bin/env bash
# Shared helpers for the Slurm job scripts. Sourced, not run.

# The Python command, in order of preference:
#   VAD_PYTHON      explicit command, e.g. "/path/to/venv/bin/python" or "conda run -n vad python"
#   VAD_CONDA_ENV   name of a conda environment to activate
#   uv              "uv run --locked python" (the project's own environment, rebuilt from uv.lock)
#   python          whatever python is on PATH
vad_python() {
    if [ -n "${VAD_PYTHON:-}" ]; then echo "$VAD_PYTHON"; return; fi
    if [ -n "${VAD_CONDA_ENV:-}" ]; then
        # shellcheck disable=SC1091
        source "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" 2>/dev/null || true
        if conda activate "$VAD_CONDA_ENV" >/dev/null 2>&1; then echo python; return; fi
        echo "conda environment '$VAD_CONDA_ENV' could not be activated" >&2
    fi
    if command -v uv >/dev/null 2>&1; then echo "uv run --locked python"; return; fi
    echo python
}

vad_threads() {
    local n="${SLURM_CPUS_PER_TASK:-8}"
    export OMP_NUM_THREADS="$n" MKL_NUM_THREADS="$n" OPENBLAS_NUM_THREADS="$n" PYTHONUNBUFFERED=1
}

vad_job_banner() {
    local state="clean"
    [ -n "$(git status --porcelain 2>/dev/null)" ] && state="uncommitted changes"
    echo "======================================================================"
    echo "Job     : ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-}) on $(hostname)"
    echo "Started : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "GPUs    : ${CUDA_VISIBLE_DEVICES:-none}   CPUs: ${SLURM_CPUS_PER_TASK:-?}"
    echo "Code    : $(git rev-parse --abbrev-ref HEAD 2>/dev/null) @ $(git rev-parse --short HEAD 2>/dev/null) ($state)"
    echo "Python  : $1"
    echo "======================================================================"
}
