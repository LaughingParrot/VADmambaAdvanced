"""Runtime environment safeguards (thread pools, cluster login nodes)."""

import os

_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def configure_cluster_threads(max_threads: int = 1) -> None:
    """Cap BLAS/OpenMP thread pools unless the user already set them.

    Must run before NumPy/PyTorch create their pools (i.e. before importing them).
    """
    for var in _THREAD_VARS:
        os.environ.setdefault(var, str(max_threads))


def is_login_node_environment() -> bool:
    """True on a Slurm login node (cluster configured but no job allocated)."""
    return "SLURM_CONF" in os.environ and "SLURM_JOB_ID" not in os.environ


__all__ = ["configure_cluster_threads", "is_login_node_environment"]
