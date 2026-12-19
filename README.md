# deep-potential

Deep Potential infers the gravitational potential of a stellar system from a snapshot of the
positions and velocities of its stars. It assumes that the phase-space distribution function of
the stars is stationary in some rotating frame, and it does not assume a functional form for the
potential.

The method has two steps:

1. A normalizing flow is fitted to the distribution function of the tracer stars. The flow
   provides the gradients of the distribution function at any point in phase space.
2. A neural network for the potential is fitted by minimising the residual of the collisionless
   Boltzmann equation at points sampled from the flow.

The current formulation, Conditional Deep Potential, writes the distribution function as
f(x, v) = n(x) p(v | x) and uses only the conditional velocity distribution p(v | x). A selection
function that depends on position alone leaves p(v | x) unchanged, so the selection function
does not have to be modelled. The fit returns the potential Φ(x), the underlying density of the
tracer population n(x), and the rotation rate Ω of the frame in which the system is stationary.

## Features

- Conditional normalizing flows trained by flow matching, and neural-network models of the
  potential and the tracer density, written in JAX and Equinox.
- Ensembles of flows and potentials, and repeated fits on bootstrap and measurement-error
  realisations of the catalogue, for uncertainty estimates.
- A rotating frame with a constant rotation rate or one that varies with radius.
- A Snakemake workflow that runs a complete analysis from a catalogue file, on a workstation or
  on a cluster.
- Hyperparameter search for the flows and the potential, based on Optuna.
- Denoising of the distribution function. Given per-star astrometric uncertainties, the flows
  can be trained on the error-deconvolved distribution by stochastic expectation-maximisation
  (`deeppot.denoising`).
- Conditioning on additional per-star labels, such as metallicity or absolute magnitude. This is
  experimental: the library supports it, but it has been tested only to a limited extent and has
  not yet been shown to improve the recovered potential.

## Installation

```bash
mamba env create -f env/environment.yml -n py312jax
conda activate py312jax
pip install -r env/jax-cuda.txt          # NVIDIA GPUs; use env/jax-rocm.txt for AMD GPUs
pip install -e '.[workflow,optuna,dev]'
```

To check the installation:

```bash
python -c "import deeppot; print(deeppot.provenance())"
```

[env/README.md](env/README.md) describes the environment in more detail.

## Quick start

The example in [examples/plummer/](examples/plummer/) draws stars from a Plummer sphere, fits
the method to them and compares the fitted potential with the true one. It takes about
20 minutes on one GPU:

```bash
cd examples/plummer
./run.sh
```

## Running an analysis

An analysis is organised as a run: a directory that holds a `config.yaml` (the dataset, the
ensemble sizes and the sources of uncertainty to evaluate) and an `options.json` (the model
hyperparameters). The workflow writes all of its results into the `outputs/` subdirectory of the
run.

```bash
cd runs/<name>
../../bin/dpot-run -n all_bestfit                 # dry run
../../bin/dpot-run --profile local all_bestfit    # one machine, one GPU
../../bin/dpot-run --profile node  all_bestfit    # one machine, several GPUs
```

A profile holds the settings of one machine or cluster. See
[docs/running.md](docs/running.md) for the run directory, the available targets and the output
layout, and [workflow/profiles/README.md](workflow/profiles/README.md) for profiles.

## Repository layout

```
src/deeppot/             the method: flows, sampling, the potential fit, denoising, search
src/deeppot/milkyway/    the Milky Way application: Gaia samples, dust maps, published values
workflow/                the Snakemake workflow and its machine profiles
docs/                    user documentation
examples/plummer/        a small complete run
env/  tests/  bin/       environment files, tests, the dpot-run wrapper
```

Code that is specific to one stellar system is kept in a subpackage of its own, so that the
method can be applied to other systems. `deeppot.milkyway` is the Milky Way application.

The repository contains the library only. Runs, data and paper material are not tracked. Each
run records the configuration, package version and git commit that produced it under
`outputs/provenance/`.

## Documentation

- [docs/running.md](docs/running.md): runs, workflow targets, the output layout, hyperparameter
  search and the denoising stage.
- [docs/data_format.md](docs/data_format.md): the catalogue and mask file formats.
- [docs/new_system.md](docs/new_system.md): applying the method to a system other than the
  Milky Way, and the assumptions the code currently makes.
- [docs/contributing.md](docs/contributing.md): conventions for contributions.
- [workflow/profiles/README.md](workflow/profiles/README.md): running on a workstation or a
  cluster.

## Testing

```bash
pytest tests/ -m "not slow"          # 15 to 20 minutes on CPU, no GPU required
pytest tests/ -m slow -s             # about 5 minutes on a GPU
cd tests/pipeline_400pc && ./run.sh  # about 5 minutes on a GPU: the whole pipeline on a small dataset
```

See [tests/README.md](tests/README.md) for details.

## Publications

| Paper | Status | Data |
|---|---|---|
| Method validation on an N-body simulation | published | |
| The potential within 1 kpc of the Sun from Gaia DR3 | published | |
| Conditional Deep Potential on a mock catalogue with dust | published | [10.5281/zenodo.16422931](https://doi.org/10.5281/zenodo.16422931) |
| Gaia DR4 giants, with denoising of the distribution function | in preparation | |

## License

See [LICENSE](LICENSE).
