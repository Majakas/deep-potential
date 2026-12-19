# Denoising smoke test

```bash
./run.sh [output-dir]     # about 10 minutes on a GPU
```

The script takes 4,096 stars of a 6D mock (`tests/data/denoising_smoke/`), reduces the flow to
an MLP of width 32, runs three EM iterations, selects an iteration and
draws the figures. The resulting numbers have no scientific meaning. The test checks that the
E-step, the M-step, checkpointing, resuming, the metrics, the selection and the figures run
together.

The script writes only into its output directory (`_scratch/` by default).

To test resuming, interrupt the script and run the same command again. It continues at the first
missing E-step chunk or M-step and reuses the existing files.

Unit tests of the individual components are in `tests/test_denoising.py` and do not require a
GPU.
