# Denoising smoke run

`./run.sh [output-dir]` — about 10 minutes on a GPU.

Takes 4,096 stars of a 6D mock (`tests/data/denoising_smoke/`), shrinks the flow to a 32-wide MLP, and runs three
EM iterations across all three chains, then selects an iteration and draws the figures. The
numbers it prints are meaningless; the point is that the E-step, the M-step, the
checkpointing, the resume path, the metrics, the selection and the plots all run and agree
on shapes.

It writes only into its output directory (default `_scratch/`), never into a real run.

To check the resume path, kill it partway and rerun the same command: it should continue at
the first missing E-step chunk or M-step, and reuse everything already on disk.

Unit tests for the arithmetic underneath are in `tests/test_denoising.py` and need no GPU.
