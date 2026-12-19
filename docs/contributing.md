# Contributing

This page lists the conventions that the code follows, with the reason for each.

## Code organisation

| Topic | Convention | Reason |
|---|---|---|
| Library code | All library code is in `src/deeppot/`. Check `utils.py` before adding a helper. Code needed in two places goes in the library and is not copied. | A fix is made in one place. |
| Applications | Code for one system is in `deeppot/<system>/` (for example `deeppot/milkyway/`). The method does not import an application. | The method remains usable for other systems ([new_system.md](new_system.md)). |
| Published values | Every number taken from a paper is stored in one table together with its source (`deeppot.milkyway.literature` for the Milky Way), and code reads it from there. | A value is corrected in one place, and figures cannot use different values. |
| Machines | Settings that differ between machines are in `workflow/profiles/<name>/`. Scheduler commands, module names and machine-specific paths do not appear elsewhere, and tracked files do not name a machine or an institute. A site's own profile and its `site.sh` are not tracked. | The same workflow runs on every machine, and the repository is the same for every user. |
| Paths | Paths are relative to the run directory or obtained through `deeppot` imports. Absolute paths are not used. | A clone works in any location. |
| Ensemble sizes | Ensemble sizes are configuration values and do not appear in file names or constants. | The ensemble size can be changed in the configuration alone. |
| Runs and data | `runs/`, `experiments/`, `data/` and paper material are not tracked. Each run records its own provenance. | The repository stays small, and results are reproduced from the inputs and a commit. |

## Docstrings and comments

Docstrings and comments describe what the code does and why, in terms that a reader of the
released code can verify. They do not refer to the history of the code: no dates, no paths into
working directories, no names of particular runs and no timings from a particular day. A comment
may explain why an alternative approach fails. The study that showed it is documented in the
notes of that study.

## Physical conventions (Milky Way)

- Units: positions in kpc and velocities in 100 km/s, in heliocentric Galactic Cartesian
  coordinates.
- Azimuth: φ is the right-handed Galactocentric azimuth atan2(Y, X) about +z (towards the north
  Galactic pole). The Sun is at φ = 180°, and the disc rotates towards decreasing φ. a_φ is the
  component along +φ̂, which is the −y direction at the Sun. An azimuth defined differently in
  another paper is given its own symbol and its relation to φ, so that signs are consistent
  across all figures.
- Heights: figures show z above the Galactic plane, with the height of the Sun set by
  `plots.z_sun`. Samples, masks and model inputs remain heliocentric.
- The name `omega` has two meanings: the rotation rate of the frame in `potential.py`, and the
  astrometry of a star in `astrometry.py` and `denoising/`.

## Hyperparameters

- A hyperparameter should not be tuned on an objective that is insensitive to its effect.
  `Phi.loss_opts.lambda_`, the penalty on negative density, is kept at 1, and
  `lambda_selection_function` at 0. The held-out residual is not sensitive to negative density,
  so a search would reduce the penalty to its lower bound.
- Among trials that agree within the paired standard error, the cheapest is selected, and the
  nominally best trial and its margin are reported. The cost of a model is multiplied by the
  size of the ensemble.
- `df.train_fourier_freqs` is false. The frequencies are fixed by construction.

## Tests

```bash
pytest tests/ -m "not slow"          # no GPU required
pytest tests/ -m slow -s             # GPU: a 4D mock through the denoising stage
cd tests/pipeline_400pc && ./run.sh  # the complete pipeline
```

Training is not bit-reproducible. Identical runs differ at the level of 1e-3 in the test
likelihood, so smaller differences between variants are not significant. This applies to any
fitted quantity: its scatter between repeated runs should be measured before a difference is
interpreted. The tolerances are listed in [tests/README.md](../tests/README.md).

Test output should be written to a new scratch directory and not into a run directory.

## Protecting outputs

A directory under `runs/` can represent days of GPU time and is not stored in any repository.
Tests, trial runs and commands with an `--overwrite` option should not be directed at a run
directory. For the same reason, the plotting stage does not write into an existing figure tree;
figures are redrawn into a new directory.
