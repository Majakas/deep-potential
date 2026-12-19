#!/usr/bin/env bash
# Shell preamble for local execution: one machine, one GPU, no scheduler.
#
# Sourced by the Snakefile via shell.prefix(), so it runs before every job. Keep it idempotent
# and quiet. How the Python environment is activated belongs to the machine, not to the
# workflow: put those lines in site.sh beside this file (untracked), or activate the
# environment in the shell that calls dpot-run and leave site.sh out.
#
# Choose the GPU with DPOT_GPU:
#
#     DPOT_GPU=1 ../../bin/dpot-run all_bestfit

site="$(dirname "${BASH_SOURCE[0]}")/site.sh"
if [ -f "$site" ]; then source "$site"; fi

# Pin one GPU. Without CUDA_VISIBLE_DEVICES a job takes every device it finds, which on a
# shared machine includes the ones someone else is using.
export CUDA_VISIBLE_DEVICES="${DPOT_GPU:-0}"

# Cap CPU threads: BLAS otherwise starts one thread per core.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

# JAX preallocates about 75% of GPU memory by default, which makes the card look full to
# everyone else even while idle. Grow on demand instead. Set DPOT_PREALLOCATE=true for the
# allocator's speed.
export XLA_PYTHON_CLIENT_PREALLOCATE="${DPOT_PREALLOCATE:-false}"

# Training writes progress to stdout; without this it block-buffers into the log file and
# `tail -f` shows nothing for minutes.
export PYTHONUNBUFFERED=1
