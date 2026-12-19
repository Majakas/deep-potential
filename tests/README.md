# Tests

Two kinds, deliberately separate.

## 1. pytest suite — fast, no GPU

```bash
pytest tests/ -m "not slow"     # ~9 min on CPU
pytest tests/ -m slow -s        # + ~5 min on a GPU (the 4D mock EM)
```

| file | marker | what it covers |
|---|---|---|
| `test_package.py` | fast | packaging and import hygiene |
| `test_utils.py` | fast | unit tests for `deeppot.utils` |
| `test_smoke_4d.py` | slow | stochastic-EM denoising vs a recorded baseline |
| `test_denoising.py` | fast | the arithmetic under `deeppot.denoising` |
| `test_flow_search.py` | fast | trial choice, paired NLL differences, the trainer's timeout projection |
| `test_flow_resume.py` | slow (CPU, ~45 s) | a flow training cut off and resumed equals one run straight through, bit for bit |
| `test_differential_omega.py` | fast | the frame's Omega(R): u and w against autodiff of Omega(R) L_z, zero residual for f(H - Omega(R) L_z), rigid frames unchanged, checkpoints |
| `test_flow_sample_counts.py` | fast | the per-flow shares of an ensemble draw equal the sampler's old arithmetic and sum to the request; `sample_blocks` (the uniform rows and flow blocks a draw writes into its attributes) |
| `test_projections.py` | fast (~2 min) | `deeppot.projections`: display units and `cylRphi`, the epicycle J_R on exact orbits, velocity-error propagation, the limits presets, the three families on a synthetic cloud (files, one record, fresh folders, skipped inputs), no flow or potential import; the flow side: the significance panel equals the benchmark's third panel pixel for pixel and is unit-normal for equal densities, the flow-to-flow spread is calibrated on noise (mean R² 1) and sees a wider flow, three-panel figures with the data's colour range, the difference in sigmas of a median and of a 1.4826 MAD unit-normal for equal distributions and large for a shifted or wider flow, 3x3 dispersion figures and a vertical data-only stack, 1D histograms with a log y and a pull row, zooms with the flow unless `zoom_flow: false` (data-only when the draw has no row inside), a flow without θ or member index skipped with a reason; the df stage's `projections_*` suites (the saved plot draw read, the folder named by the draw's size, per-product freshness beside fit_all's per-flow folders, one stage `metadata.json`, no flow or potential import, a draw without `n_uniform`/`member_counts` or with uniform rows refused, the catalogue alone without a draw); a Snakemake dry run: `sample_for_plots` is a job of each source that shows the projections and of none otherwise (~40 s) |

**`test_package.py`** guards this repo's oldest failure mode. Before `deeppot` was a
package, everything reached the library via `sys.path.append(".../scripts")`, which
made code impossible to version — so it got copied instead: seven near-duplicate
`scripts*` trees and ten forks of `plot_utils.py`. It asserts the library imports
from any directory, contains no `sys.path` manipulation, and has no hardcoded
`/home/` paths.

**`test_utils.py`** covers the plumbing every run depends on — data loading,
train/val splitting, coordinate transforms, and the robust ensemble mean — where
breakage corrupts results rather than raising. The ensemble test asserts the
property the whole method rests on: one diverged flow out of sixteen must be
*rejected*, not averaged in.

**`test_smoke_4d.py`** is the only test with known ground truth.

**`test_denoising.py`** covers what a smoke run would not catch, because a wrong answer
there still produces plausible-looking output: the astrometry Jacobian against finite
differences, that the E-step proposal leaves it in the importance weight and draws one
parallax per equal-probability slice, that
the M-step's train/val split never puts a star's own draws on both sides, that the tuned
warm-up is rescaled rather than copied into a shorter M-step, and that the gradient
metrics behave: the heliocentric split loses nothing, an error reads as 2.0 when it is twice
the zero-noise floor's, and the sharpness monitor doubles when the score doubles.

It also covers the four selection rules, which is where a silent wrong answer would cost the
most: the two plateau rules fire when their series stop moving, `heldout_evidence` returns the
running maximum after its patience runs out, and `control_drift` fires on sharpening in the
components the E-step cannot move while ignoring the same sharpening in a blurred one. One
test pins the metric-name migration, because runs cost hours and their `metrics.json` is never
rewritten behind its owner's back.

It also pins the guards added after a real crash. An ODE solve capped by
`flow_vector_fields.with_solver_limits` returns NaN instead of raising, and the copy
shares the original's parameters. The E-step gives capped draws zero weight and stops
once they pass `max_fail_frac`. Resume refuses an E-step chunk written with a different
config. Only one process can hold a run directory's lock. For the DF figures, it checks
that the (v_los, v_l, v_b) split is orthonormal with the right signs, and that the quoted
residual rms does not depend on sample size.

## 2. Pipeline runs — shell scripts, not pytest

Each `pipeline_*/` directory holds a `run.sh` and an `options.json`. The script makes
**one** `fit_all` call that exercises every stage:

```
flow training -> flow benchmarking -> sampling + DF gradients
    -> potential training -> potential benchmarking
```

| directory | hyperparameters | runtime | for |
|---|---|---|---|
| `pipeline_400pc/` | 6 epochs, 32×2 | ~3.5 min | smoke test — does it run at all |
| `pipeline_400pc_long/` | 700 epochs, 64×4, trainable Ω | ~1 min | a fit worth looking at |
| `denoising_smoke/` | 3 EM iterations, 32×2 | ~10 min | the whole EM loop end to end |


The full run being *faster* than the smoke run is not a typo. Both pay the same JIT
compilation cost, and the smoke config spends far longer in benchmarking and plotting
than either spends training. At this data size epochs are nearly free — see
`pipeline_400pc_long/README.md`. (That comparison is between the two `pipeline_400pc*`
runs; `denoising_smoke/` is a different shape of test.)

`denoising_smoke/` differs from the other two: it builds its own inputs by subsetting the
6D test case, and it writes only into an output directory you name (default `_scratch/`).
It exercises the E-step, the M-step, checkpointing, resume, the metrics, the selection
rules and the figures. See its own README.

Run from the directory you want the outputs in:

```bash
conda activate py312jax           # your environment
export CUDA_VISIBLE_DEVICES=0     # pin a GPU on a shared machine
cd tests/pipeline_400pc
./run.sh
```

Outputs land in `fit_all`'s default layout relative to the current directory —
`models/df/flow/`, `models/Phi/`, `data/df_gradients.h5`, `plots/{df,potential}/members/`. All gitignored;
`run.sh` and `options.json` are not. `pipeline_400pc_long/README.md` has fuller
instructions, including how to background a long run.

Dataset for both: `tests/data/data_400pc_lite.h5` (200k stars, 5 MB), with its mask beside it.

To try a variant (analytic potential, a different mask, no selection function), copy
a directory, edit `options.json` and the flags in `run.sh`. `fit_all` reloads existing
checkpoints instead of retraining, so `rm -rf models data plots` before a fresh run.

### Why these are not pytest tests

They write real outputs to a real run directory, which is exactly how you would use
them by hand. Wrapping that in pytest forced a temp-directory parameter, an
interpreter override, and an output-buffering flag — all machinery serving the
harness rather than the task.

### Runtime and the GPU

For the smoke version, `fit_all`'s own timers report roughly:

| stage | time | GPU |
|---|---|---|
| flow training | ~28 s | 87% |
| sampling + gradients | ~36 s | 94% |
| potential training | ~13 s | 89% |
| loading, benchmarking, plotting | the rest | **0%** |

Only ~76 s of the ~200 s wall clock is GPU compute; the rest is CPU-bound plotting
and benchmarking. **An instantaneous `nvidia-smi` will usually show 0% utilization
even though the run is on the GPU.** Allocated memory no longer tells you either: `import
deeppot` turns off JAX's preallocation, so a run holds only what it uses (the denoising mock
peaks at ~2.5 GB). Look for your process in `nvidia-smi --query-compute-apps=pid,used_memory
--format=csv` instead.

Note also that most of that ~28 s of "flow training" is JIT compilation, not
training. Do not extrapolate per-epoch costs from it: 700 epochs takes about a
minute, not two hours.

If `conda activate` was run from a script rather than an interactive shell it
silently does nothing, leaving `python` as `/usr/bin/python`. The script checks
`import deeppot` up front and fails in a second with instructions, rather than four
minutes later.

## Two things to know before trusting a failure

**Training is not bit-reproducible.** Two identical runs on the same GPU differ by
~1e-3 in `test_ll` and ~4e-5 in `L_k`, from non-deterministic XLA reductions. The
tolerances in `test_smoke_4d.py` sit above the measured spread, recorded in
`baselines/smoke_4d.json`. This also matters scientifically: **differences below
~1e-3 in `test_ll` between EM hyperparameter variants are noise, not signal.**

**`truth_test_ll` is the canary.** It is computed analytically from the mock ground
truth with no network involved, so it *is* deterministic. If only that value moves,
the data generation or coordinate transforms changed — a real regression. If
everything else drifts but it holds, you are looking at GPU noise.

## Regenerating the 4D baseline

Only after an intentional change to the model or config:

```bash
cd tests/mock_4d
python run_experiment.py --smoke --outdir <a scratch directory>
```

Then copy the metrics into `baselines/smoke_4d.json`. The previous baseline went
stale unnoticed — it was written 2.5 hours before the config it supposedly described
— so record what produced a baseline when you replace it.

## Skips

Everything the suite reads is in `tests/` (`data/`, `mock_4d/`). A test whose input is absent
skips rather than fails, and `conftest.py` prints what is available in the pytest header, so a
skip is never mysterious. `denoising_smoke/` is the exception: it subsets a 6D test case that
is not in the repository, and says so when it cannot find it.
