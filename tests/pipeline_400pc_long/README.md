# 400 pc pipeline — full run

A realistic fit on the 400 pc dataset. One `fit_all` call does everything: trains the
conditional flow, benchmarks it, samples it and evaluates DF gradients, then trains
Φ(x), n(x) and Ω and benchmarks those.

The sibling `../pipeline_400pc` is the 3-minute smoke version with toy networks; this
one is meant to produce a fit you actually look at.

## How to run it

```bash
conda activate py312jax           # your environment
export CUDA_VISIBLE_DEVICES=0     # pin a GPU on a shared machine
cd tests/pipeline_400pc_long
./run.sh 2>&1 | tee run.log
```

`2>&1 | tee run.log` keeps a copy of the output while still showing it live. If the
progress bars stall in the log but the terminal looks fine, prefix with
`PYTHONUNBUFFERED=1` — Python block-buffers stdout when it is a pipe rather than a
terminal.

To leave it running after you disconnect:

```bash
nohup ./run.sh > run.log 2>&1 &
tail -f run.log                   # follow along; Ctrl-C stops watching, not the run
```

### Check it started on the GPU

```bash
nvidia-smi
```

Look at **memory**, not utilization: a healthy run holds ~61 GB (JAX preallocates
~75% of the card). Utilization swings between ~90% during training and 0% during the
plotting and benchmarking phases, so a single glance often catches an idle GPU on a
perfectly healthy run.

If `python` cannot import `deeppot`, `conda activate` did not take effect — that
happens when it runs from a script rather than an interactive shell. Check with:

```bash
which python                      # expect .../envs/py312jax/bin/python
python -c "import jax; print(jax.devices())"
```

## Runtime

**About a minute on an A100** for all 700 flow epochs and 140 potential epochs.

That is worth internalising, because the naive estimate is badly wrong. The smoke
version takes ~28 s for *6* flow epochs, which looks like ~4.6 s/epoch and predicts
hours here. It isn't: nearly all of those 28 s are JIT compilation, a fixed cost paid
once. The marginal cost per epoch is milliseconds.

Actual scale: 200k stars, 25% validation → 150k training, batch 8192 → ~18 steps per
epoch, so 700 epochs is ~12,600 steps at roughly 3 ms each.

**At this problem size the pipeline is compilation- and dispatch-bound, not
compute-bound.** Epochs are nearly free, so raise them rather than agonising over
them. The corollary matters more: timings measured here do not extrapolate to GDR3
scale, where the DF-gradient and denoising E-step passes over ~4×10⁶ stars are
genuinely compute-bound. Measure cost at the scale you care about.

## Outputs

All written into this directory, gitignored:

```
models/df/flow/          the conditional flow (spatial + velocity halves)
models/Phi/              Phi(x), n(x) and Omega
data/df_gradients.h5     sampled phase-space points and DF gradients
plots/df/members/flow_0/         flow diagnostics — sample densities, loss curves
plots/potential/members/Phi_0/  potential diagnostics — rho, accelerations, n_true,
                                non-stationarity marginals, parameter evolution
```

Start with `plots/potential/members/Phi_0/2d_rho_slices_x_y.png` and
`potential_param_evolution_combined.png` — the latter shows Ω converging, which this
config trains (`omega_trainable: true`, starting at −0.25).

To rerun from scratch, delete the outputs first — `fit_all` otherwise loads the
existing checkpoints instead of retraining:

```bash
rm -rf models data plots
```

## What this config does differently

Compared with the smoke version:

| | smoke | this |
|---|---|---|
| flow epochs | 6 | 700 |
| flow network | 32 × 2 | 64 × 4 |
| potential | MLP 32 × 2 | ResNet 64 × 4 |
| potential epochs | 10, no selfn | 140, with selfn |
| frame | at rest at the origin | r₀ = 8.277 kpc, Ω = −0.25 **trainable** |

`--potential-ignore-nobs` makes this the *conditional* method: observed counts are
ignored, and the trained selection-function network becomes a proxy for the true
tracer density, n(x) ∝ 1/selfn(x).
