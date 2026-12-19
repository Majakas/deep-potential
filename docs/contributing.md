# Conventions

The rules the code is written under. They are few, and each has a reason.

## Where code goes

| Concern | Rule | Why |
|---|---|---|
| Library code | Only in `src/deeppot/`. Look in `utils.py` before writing a helper; if two places need something, it goes in the library, never copied. | One copy to fix. |
| Applications | Code for one system lives in `deeppot/<system>/` (`deeppot/milkyway/`). The method never imports an application. | The method stays usable on the next system ([new_system.md](new_system.md)). |
| Published values | Every number taken from a paper lives in one table with its source (`deeppot.milkyway.literature` for the Milky Way), and code reads it from there. | A misread number is corrected once, and two figures cannot disagree. |
| Machines | Everything that differs between machines is in `workflow/profiles/<name>/`. No scheduler dialect, module name or path of a particular machine anywhere else, and no machine or institute named in a tracked file. A site's own profile and its `site.sh` stay untracked. | One workflow runs everywhere, and the repository is the same for every user. |
| Paths | Relative to the run directory, or found through `deeppot` imports. No absolute paths. | A clone works wherever it is put. |
| Ensemble sizes | Config values. Never in a filename or a constant. | A larger ensemble is a config edit. |
| Runs and data | `runs/`, `experiments/`, `data/` and paper material are not tracked. A run records its own provenance. | The repository stays small; results are reproduced from inputs and a commit. |

## Code text

The library stands alone. Docstrings and comments say what the code does and why, in terms
a reader of the release can check. They do not refer to the code's history: no dates, no
paths into someone's working directories, no names of particular runs, no timings from a
particular day. A reason may say what an alternative does wrong. Which study showed it, and
when, belongs in that study's notes.

## Physical conventions (Milky Way)

- **Units.** Positions in kpc, velocities in 100 km/s, in heliocentric Galactic Cartesian
  coordinates.
- **Azimuth.** φ is the right-handed Galactocentric azimuth atan2(Y, X) about +z (towards
  the north Galactic pole). The Sun is at φ = 180° and the disc turns towards decreasing
  φ. a_φ is the component along +φ̂, which is −y at the Sun. Another paper's azimuth gets
  its own symbol and its relation to φ. One convention, so that a sign read off one
  figure holds in every other.
- **Heights.** Figures plot z above the Galactic plane; the Sun's height is `plots.z_sun`.
  Samples, masks and model inputs stay heliocentric.
- **`omega` is overloaded.** It is the frame's rotation rate in `potential.py` and a
  star's astrometry in `astrometry.py` and `denoising/`.

## Hyperparameters

- Never tune or select on an objective that cannot see what you care about.
  `Phi.loss_opts.lambda_` (the penalty on negative density) stays 1 and
  `lambda_selection_function` stays 0: the held-out residual cannot see negative density,
  so a search drives the penalty to its floor.
- Among trials tied within the paired standard error, take the cheapest, and say which was
  nominally best and by how much. Cost multiplies across every member of an ensemble.
- `df.train_fourier_freqs` is false: the frequencies are fixed by construction.

## Tests

```bash
pytest tests/ -m "not slow"          # no GPU
pytest tests/ -m slow -s             # GPU: a 4D mock through the EM stage
cd tests/pipeline_400pc && ./run.sh  # the whole pipeline in one call
```

Training is not bit-reproducible: identical runs differ at the 1e-3 level in the test
likelihood, and smaller differences between variants are noise. The same holds for any
fitted number; measure its rerun scatter before reading a difference in it.
[tests/README.md](../tests/README.md) has the tolerances.

Write test output to a fresh scratch directory, never into a run.

## Outputs are expensive

A directory under `runs/` may hold days of GPU time and is in no repository. Do not point
a test, a smoke run or an `--overwrite` flag at one. The plotting stage refuses to write
into a figure tree that exists, for this reason: redraw into a new directory.
