# 400 pc pipeline with realistic settings

This directory runs a complete fit on the 400 pc test dataset with realistic hyperparameters. A
single `fit_all` call trains the conditional flow, benchmarks it, samples it and evaluates the
gradients of the distribution function, and then trains and benchmarks Φ(x), n(x) and the
rotation rate Ω.

`../pipeline_400pc` is a faster version with very small networks, which only checks that every
stage runs.

## Usage

```bash
conda activate py312jax           # or the name of your environment
export CUDA_VISIBLE_DEVICES=0     # select a GPU on a shared machine
cd tests/pipeline_400pc_long
PYTHONUNBUFFERED=1 ./run.sh 2>&1 | tee run.log
```

`PYTHONUNBUFFERED=1` keeps the progress output in the log up to date, because Python buffers
standard output when it is written to a pipe.

To keep the run going after disconnecting, start it inside tmux or screen, or use:

```bash
nohup ./run.sh > run.log 2>&1 &
tail -f run.log
```

## Runtime

The run takes about 9 minutes on one NVIDIA A100, for 700 flow epochs and 140 potential epochs.

The dataset is small (200,000 stars, of which 150,000 are used for training, in batches of
8,192), so one epoch has about 18 steps and takes a fraction of a second. A large part of the
runtime is JIT compilation, the evaluation of the gradients and plotting. Timings from this test
therefore cannot be extrapolated to large catalogues, where the gradient evaluation and the
training dominate.

## Outputs

The outputs are written into this directory and are ignored by git:

```
models/df/flow/                  the conditional flow (spatial and velocity parts)
models/Phi/                      Φ(x), n(x) and Ω
data/df_gradients.h5             the sampled phase-space points and their gradients
plots/df/members/flow_0/         flow diagnostics: sample densities, loss curves
plots/potential/members/Phi_0/   potential diagnostics: density, accelerations, tracer density,
                                 residuals, parameter evolution
```

Two figures give a first overview: `plots/potential/members/Phi_0/2d_rho_slices_x_y.png` shows
the density, and `potential_param_evolution_combined.png` shows the convergence of Ω, which is
trained in this configuration (`omega_trainable: true`, starting from −0.25).

`fit_all` loads existing checkpoints instead of retraining. To repeat the run from the start,
remove the outputs first:

```bash
rm -rf models data plots
```

## Differences from the short pipeline

| | `pipeline_400pc` | `pipeline_400pc_long` |
|---|---|---|
| Flow epochs | 6 | 700 |
| Flow network | 32 × 2 | 64 × 4 |
| Potential network | MLP 32 × 2 | ResNet 64 × 4 |
| Potential training | 10 epochs, no tracer-density network | 140 epochs, with the tracer-density network |
| Frame | at rest at the origin | r₀ = 8.277 kpc, Ω = −0.25, trainable |

The option `--potential-ignore-nobs` selects the conditional method. The observed star counts
are not used, and the trained network for the tracer density (called the selection-function
network in the code) represents the true tracer density, n(x) ∝ 1/selfn(x).
