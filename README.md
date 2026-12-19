# deep-potential

Deep learning for gravitational potentials, from a snapshot of well-mixed tracer particles in
phase space.

The idea: model the distribution function of the tracers with a normalizing flow, so that its
gradients can be evaluated at a large number of points in phase space; then find the potential
that renders the DF stationary at those points. The potential is a feed-forward neural
network — flexible, and easily differentiable, which matters because the collisionless
Boltzmann equation contains gradients of both the potential and the DF.

**Conditional Deep Potential** decomposes `f(x, v) = n(x) · p(v | x)` and models only
`p(v | x)`. A purely spatial selection function leaves `p(v | x)` unchanged, so this avoids
having to model the selection function at all — while still recovering `Φ(x)`, the underlying
tracer density `n(x)` including unobserved stars, and the frame rotation `Ω`.

## Install

```bash
mamba env create -f env/environment.yml -n py312jax
conda activate py312jax
pip install -r env/jax-cuda.txt          # or env/jax-rocm.txt on AMD GPUs
pip install -e '.[workflow,optuna,dev]'
```

Verify from an unrelated directory — if this works, the install is real:

```bash
cd /tmp && python -c "import deeppot; print(deeppot.provenance())"
```

See [env/README.md](env/README.md) for the CUDA/ROCm split.

Then run the example, a Plummer sphere recovered from its own stars in about 20 minutes on one
GPU:

```bash
cd examples/plummer && ./run.sh
```

## Layout

```
src/deeppot/             the method: flows, sampling, the potential fit, denoising, search
src/deeppot/milkyway/    the Milky Way application: Gaia samples, dust, published values
workflow/                one Snakemake workflow; machine settings in workflow/profiles/
docs/                    how to run, the input format, applying it to another system
examples/plummer/        one small complete run
env/  tests/  bin/       environments, tests, the dpot-run wrapper
runs/<name>/             your runs: config.yaml + options.json -> outputs/   (not tracked)
```

Git tracks the library and its scaffolding only. Runs, data and paper material are untracked
and published per paper as a Zenodo archive; each run records its own provenance under
`outputs/provenance/`, and every saved model stamps the `deeppot` version and git SHA into
its `metadata.json`.

## Documentation

- [docs/running.md](docs/running.md): what a run is, how to start one, hyperparameter
  searches, error sources, how a project of many runs is kept readable.
- [docs/data_format.md](docs/data_format.md): the catalogue and mask files.
- [docs/new_system.md](docs/new_system.md): applying the method to a system other than the
  Milky Way, and what the code assumes today.
- [docs/contributing.md](docs/contributing.md): conventions.
- [workflow/profiles/README.md](workflow/profiles/README.md): running on your machine or
  cluster.

## Applications

The method is general; what is specific to one system lives in a subpackage.
`deeppot.milkyway` holds the Milky Way application (the Gaia sample builder, selection
masks, dust maps, published values and reference potentials). Another system gets a
subpackage of its own beside it, see [docs/new_system.md](docs/new_system.md).

## Running

A run is a directory with a config. Dev and production runs have the same shape and differ
only in the target rule and the profile:

```bash
cd runs/<name>
../../bin/dpot-run --profile local all_bestfit    # one machine, one GPU
../../bin/dpot-run --profile node  all_bestfit    # one machine, several GPUs
../../bin/dpot-run --profile <yours> all_bestfit  # your cluster's profile
```

[docs/running.md](docs/running.md) is the guide.

## A run's structure

A run is two inputs and one output tree. Nothing outside `runs/<name>/` is written.

```
runs/<name>/
  config.yaml          orchestration: dataset, ensemble sizes, which sources, plots
  options.json         model hyperparameters (flow, potential, sampling)
  NOTES.md             status and history of the run
  outputs/
    provenance/        the config and options as run, and a manifest
    <source>/          one tree per realisation: bestfit, bootstrap_<i>, resample_<i>, realization_<i>, x0v0_<i>
      models/          df/flow_<k>/ and Phi_n<N>/Phi_<j>/, the checkpoints
      data/            df_samples, df_gradients_individual/ (per flow), df_gradients_n<N>.h5 (combined), df_plot_samples
      logs/
      plots/           below
```

Every source is an ensemble. `n_flows` conditional flows are trained and sampled, their values and
gradients are combined into one master sample, and `n_potentials` potentials are trained on it.
The bootstrap, resample, realization and x0v0 sources repeat that for each error source.

The plots of a source are written by one program, `python -m deeppot.diagnostics` (the workflow rules
`plot_df_suites` and `plot_potential_suites`), into `plots.output_dir` (default `outputs/{source}/plots`):

```
plots/
  df/                  from the saved gradients and draws; no model is loaded
  potential/           from the trained potentials
    metadata.json      one manifest per stage: inputs with hashes, limits, files, what was skipped
    ensemble/          the figures of the whole ensemble, one folder per suite (`plots.suites`)
      basic/ cuboids/ label_coverage/ projections_<n>/{spatial,6d,feh}/     df
      basic/ cuboids/ clearpotential_projections/ mw2022_comparison/ tomography/ feh/    potential
    members/           one flow or one potential on its own; not drawn unless asked
```

- `<n>` in `projections_<n>` is the size of the dedicated draw the figures use (`projections_1M`), so a larger
  draw gets a folder of its own.
- Plot height `z` is measured from the Galactic plane. `plots.z_sun` sets the Sun's height in kpc (0.0208 by
  default in physical runs). Survey radii and masks remain Sun-centered, and tomography labels its slices
  `z - z_sun` so the slice at the Sun is still zero.
- The potential stage adds `feh/gifs/` automatically when the fitted tracer density is conditioned on [Fe/H]
  and the run uses kpc. Each frame shows the ensemble median at a DF metallicity window's midpoint. The
  projections average over azimuth in `R, z` and over `|z| < 50, 200, 500 pc` in `x, y`. Each member is
  normalized at that metallicity with the same `plots.n_normalization` reference volume as the other density figures.
- Member figures are off by default. `plots.member_plots: true`, or `--member-plots`, draws each potential into
  `members/Phi_<i>/`. A flow's own figures come from `fit_all --basic-flow-benchmarking-dir`, which the
  workflow never runs.
- A stage refuses to write into a product that already exists (its `metadata.json`, a suite folder, a member
  folder), so a re-render goes to a fresh `plots.output_dir`, or after the old folder is removed.

## Tests

```bash
pytest tests/ -m "not slow"          # about 20 min on CPU, no GPU
pytest tests/ -m slow -s             # ~5 min on GPU: the 4D mock EM end-to-end

cd tests/pipeline_400pc && ./run.sh  # ~3.5 min: whole pipeline in one fit_all call
```

The pipeline check is a shell script rather than a pytest test: one `fit_all` call on
a 200k-star, 5 MB dataset covering flow training, sampling, potential training and
both sets of diagnostic plots, writing its outputs into the directory you run it
from. Training is not bit-reproducible run-to-run; see
[tests/README.md](tests/README.md).

## Papers

| Paper | Status | Archive |
|---|---|---|
| Method validation on an N-body simulation | published | — |
| 1 kpc solar sphere, Gaia DR3 | published | `paper_gaia_202511/` |
| Conditional Deep Potential on a dusty mock | published | `paper_mock_202512/` ([10.5281/zenodo.16422931](https://doi.org/10.5281/zenodo.16422931)) |
| Gaia DR4 giants, with DF denoising | in progress | `paper_gdr4/` |

## License

See [LICENSE](LICENSE).
