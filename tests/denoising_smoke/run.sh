#!/usr/bin/env bash
# End-to-end denoising smoke run: ~10 min on a GPU. Checks the plumbing, not the science.
#
#   ./run.sh [output-dir]        # with the environment active and a GPU pinned
#
# Writes only into the output directory (default ./_scratch), never into a real run.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-$PWD/_scratch}"
python -c "import deeppot" || { echo "deeppot does not import: activate the environment first" >&2; exit 1; }

python make_inputs.py --out "$OUT"
PYTHONUNBUFFERED=1 python -m deeppot.denoising.cli run --config "$OUT/config.yaml"
python -m deeppot.denoising.cli select --run "$OUT/run"
python -m deeppot.denoising.cli plot   --run "$OUT/run"
echo "smoke run OK -> $OUT/run"
