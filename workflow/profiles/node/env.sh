#!/usr/bin/env bash
# Shell preamble for a multi-GPU node without a scheduler: the machine's environment, then one
# GPU per rule. Sourced by the Snakefile via shell.prefix() for every rule. Do not source it by
# hand: the shell that sources it holds a GPU until it exits.
#
# How the Python environment is activated belongs to the machine: put those lines in site.sh
# beside this file (untracked), or activate the environment in the shell that calls dpot-run.

site="$(dirname "${BASH_SOURCE[0]}")/site.sh"
if [ -f "$site" ]; then source "$site"; fi

# Each rule takes the first free GPU of DPOT_GPUS (default: every GPU of the node). The lock is
# held by this shell and inherited by its children, so it is released when the rule ends,
# however it ends. The lock files are the node's, not a user's: they sit in the node's own
# /tmp, world-readable, and are opened for reading, so every user's rules see the same locks
# and two people cannot pin one GPU. A job started by hand takes no lock: give it GPUs outside
# DPOT_GPUS.
dpot_pinned=
for g in ${DPOT_GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader)}; do
    lock="/tmp/dpot_gpu_$g.lock"
    [ -e "$lock" ] || (umask 0; : > "$lock") 2>/dev/null || true
    exec {gpu_fd}<"$lock"
    if flock -n "$gpu_fd"; then export CUDA_VISIBLE_DEVICES=$g; dpot_pinned=1; break; fi
    exec {gpu_fd}<&-
done
[ -n "${dpot_pinned:-}" ] || { echo "env.sh: every GPU of DPOT_GPUS (${DPOT_GPUS:-all}) is taken" >&2; return 1 2>/dev/null || exit 1; }
echo "env.sh: pinned to GPU $CUDA_VISIBLE_DEVICES"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${DPOT_PREALLOCATE:-false}"
export PYTHONUNBUFFERED=1
