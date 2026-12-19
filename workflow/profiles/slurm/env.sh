#!/usr/bin/env bash
# Shell preamble for a SLURM job. Sourced by the Snakefile via shell.prefix() inside every job,
# so it must work in a non-interactive shell and under `set -u`.
#
# Loading modules and activating the Python environment belong to the cluster: put those lines
# in site.sh beside this file (untracked). Two things worth knowing when writing it:
#   - A job may inherit nothing from the shell that submitted it, so activate the environment
#     here, by its path, not in your login shell.
#   - The JAX CUDA wheels carry their own CUDA libraries. A cluster's cuda module puts an older
#     CUDA on LD_LIBRARY_PATH, which hides them: load no cuda module, or put the environment's
#     own nvidia/*/lib directories first on LD_LIBRARY_PATH.

site="$(dirname "${BASH_SOURCE[0]}")/site.sh"
if [ -f "$site" ]; then source "$site"; fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${DPOT_PREALLOCATE:-false}"
export PYTHONUNBUFFERED=1
