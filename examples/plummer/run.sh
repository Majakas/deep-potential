#!/usr/bin/env bash
# The whole example: the data, the workflow (flows, gradients, potentials), the comparison with
# the truth. Rerunning it resumes: each step skips what exists.
set -euo pipefail
cd "$(dirname "$0")"
[ -f data/plummer.h5 ] || python make_data.py
../../bin/dpot-run all_bestfit "$@"
python compare.py
