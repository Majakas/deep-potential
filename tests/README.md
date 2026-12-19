# Tests

There are two kinds of tests: a pytest suite of unit and regression tests, and shell scripts
that run the pipeline end to end.

## pytest suite

```bash
pytest tests/ -m "not slow"     # 15 to 20 minutes on a CPU, no GPU required
pytest tests/ -m slow -s        # about 5 minutes on a GPU
```

Tests marked `slow` train small models: the 4D mock denoising regression test
(`test_smoke_4d.py`), the resume test for flow training (`test_flow_resume.py`) and three tests
of label conditioning (`test_theta.py`).

| Area | Files | Coverage |
|---|---|---|
| Packaging | `test_package.py` | The library imports from any directory, contains no `sys.path` manipulation and no absolute paths, the method does not import an application, and tracked files do not name a machine. |
| Utilities and data | `test_utils.py`, `test_volumes.py`, `test_fit_all_options.py` | Data loading and splitting, coordinate transforms, the robust ensemble mean, volume definitions and masks, and option handling. |
| Flows | `test_flow_arch.py`, `test_film_restriction.py`, `test_fourier_buffers.py`, `test_flow_resume.py`, `test_flow_sample_counts.py`, `test_score_quality.py` | Network architectures and their saved versions, untrained buffers, resuming an interrupted training, the share of each flow in an ensemble draw, and the score-quality estimator. |
| Velocity models | `test_velocity_frame.py`, `test_velocity_mixture.py`, `test_velocity_whitening.py` | The velocity frame of the conditional flow, mixture base distributions, and the locally whitened base. |
| Potential fit | `test_core_rows.py`, `test_count_term.py`, `test_n_only.py`, `test_nobs_prior.py`, `test_potential_scoring.py`, `test_parametric_potential.py` | The loss terms, the fit of the tracer density alone, priors on the tracer density, the residual of the collisionless Boltzmann equation, and analytic potentials. |
| Frame | `test_differential_omega.py`, `test_frame_tilt.py`, `test_disequilibrium.py` | A radially varying rotation rate, in-plane components of the angular velocity, and the experimental disequilibrium terms, each checked against automatic differentiation. |
| Labels and populations | `test_theta.py`, `test_populations.py` | Conditioning on per-star labels, and mixtures of discrete populations. |
| Denoising | `test_denoising.py`, `test_realisations.py`, `test_smoke_4d.py` | The components of the EM stage, noise-added realisations of a catalogue, and an end-to-end regression test on a 4D mock. |
| Hyperparameter search | `test_flow_search.py` | Trial selection, paired differences of the loss, and the time limit of the trainer. |
| Diagnostics | `test_diagnostic_suites.py`, `test_cuboid_scales.py`, `test_projections.py`, `test_paper_projections.py` | The reductions behind the figures, colour scales, and the projection figures on synthetic data. |
| Milky Way application | `test_gaia_dataset.py`, `test_selection_function.py`, `test_literature.py`, `test_galactic_context.py`, `test_reference_potentials.py`, `test_mw2022_comparison.py` | The Gaia catalogue builder, masks, the table of published values, and the reference potentials. |

All inputs of the suite are in `tests/` (`data/`, `mock_4d/`, `baselines/`). A test whose input
is missing is skipped, and `conftest.py` lists the available inputs in the pytest header.

### Reproducibility

Training on a GPU is not bit-reproducible. Two identical runs of the 4D mock differ by about
1e-3 in `test_ll` and 4e-5 in `L_k`. The tolerances of `test_smoke_4d.py` are set above this
spread, which is recorded in `baselines/smoke_4d.json`. Differences of this size between two
variants of a model are therefore not significant.

`truth_test_ll` is computed analytically from the mock, without a network, and is
deterministic. A change in this value indicates a change in the data generation or the
coordinate transforms. If it is unchanged and the other values have moved within the
tolerances, the difference is due to GPU non-determinism.

### Updating the 4D baseline

The baseline is regenerated only after an intentional change to the model or its configuration:

```bash
cd tests/mock_4d
python run_experiment.py --smoke --outdir <a scratch directory>
```

Copy the resulting metrics into `baselines/smoke_4d.json`, and record in its `_note` field how
the baseline was produced.

## Pipeline scripts

Each of the following directories contains a `run.sh` that runs a complete pipeline:

| Directory | Settings | Runtime on one GPU | Purpose |
|---|---|---|---|
| `pipeline_400pc/` | 6 epochs, 32 × 2 networks | about 5 minutes | checks that every stage runs |
| `pipeline_400pc_long/` | 700 epochs, 64 × 4 networks, trainable rotation rate | see its README | a fit with realistic settings |
| `denoising_smoke/` | 3 EM iterations, 32 × 2 networks | about 10 minutes | the denoising stage end to end |

The two `pipeline_400pc*` scripts make a single `fit_all` call that runs all stages:

```
flow training -> flow benchmarking -> sampling and gradients
    -> potential training -> potential benchmarking
```

Both use `tests/data/data_400pc_lite.h5` (200,000 stars, 5 MB) and the mask
`tests/data/mask_sph_400pc.h5`.

To run one of them:

```bash
conda activate py312jax           # or the name of your environment
export CUDA_VISIBLE_DEVICES=0     # select a GPU on a shared machine
cd tests/pipeline_400pc
./run.sh
```

The outputs are written to the directory of the script in the default layout of `fit_all`
(`models/df/flow/`, `models/Phi/`, `data/df_gradients.h5`, `plots/{df,potential}/members/`).
These outputs are ignored by git. `fit_all` loads existing checkpoints instead of retraining, so
the outputs have to be removed before a new run (`rm -rf models data plots`).

To test a variant, such as an analytic potential or a different mask, copy one of the
directories and edit `options.json` and the options in `run.sh`.

`denoising_smoke/` is described in its own README. It writes only into the output directory
given on the command line (`_scratch/` by default).

### GPU usage

In the short pipeline, most of the wall-clock time is spent on JIT compilation, benchmarking and
plotting, which run on the CPU. `nvidia-smi` can therefore show 0% utilisation while the run is
healthy. `import deeppot` disables the memory preallocation of JAX, so a process holds only the
memory it uses. To confirm that a run is on the GPU, check for its process:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

Because of the compilation overhead, the time per epoch of the short pipeline cannot be
extrapolated to longer trainings.

If a script fails because `deeppot` or one of its dependencies cannot be imported, the
environment is not active. This happens, for example, when `conda activate` is called from a
non-interactive script.
