# Running Deep Potential

Everything is organised around one unit, the **run**: a directory with two input files and
one output tree. This page says what a run is, how to start one, and how a project built
from many runs stays readable. [examples/plummer/](../examples/plummer/) is a complete run
that takes about 20 minutes on one GPU; read it alongside this page.

## A run

```
runs/<name>/
  config.yaml     orchestration: the dataset, ensemble sizes, error sources, plots
  options.json    model hyperparameters: the flows, the sampling, the potential
  NOTES.md        what the run is for, the command that started it, what happened
  outputs/        everything the workflow writes
```

The split between the two input files is the point. `config.yaml` says *what is fitted
and how many times*; `options.json` says *with which model*. Changing the number of
potentials is a config edit; changing a network's width is an options edit.

Nothing outside the run directory is written, and paths inside `config.yaml` are relative
to it. A run is therefore movable and self-describing: `outputs/provenance/` holds the
config and options as they were run, the package version and the git commit.

`runs/` is not tracked by git. The library is versioned; a run is reproduced from its two
input files, its data and the commit recorded in its provenance.

## Starting one

```bash
cd runs/<name>
../../bin/dpot-run -n all_bestfit     # dry run: what would be done
../../bin/dpot-run all_bestfit        # do it
```

`dpot-run` is a thin wrapper around `snakemake`. It picks a profile (`--profile <name>`,
else `$DPOT_CLUSTER`, else `local`) and passes every other argument through. The profile
is the only place where machines differ, see
[workflow/profiles/README.md](../workflow/profiles/README.md).

The workflow is resumable. A step whose output exists and is newer than its inputs is
skipped, so the same command restarts a run that was interrupted, and a dry run that
prints "Nothing to be done" means the run is complete.

Targets:

| Target | What it makes |
|---|---|
| `all_flows` | the flow ensemble only |
| `all_df_diagnostics` | flows, the shared sample, gradients and the DF figures |
| `all_bestfit` | the main fit: flows, gradients, the potential ensemble, figures |
| `all_potential` | the potential ensemble on gradients that already exist (`gradients_file`) |
| `all_bootstrap`, `all_resample`, `all_x0v0`, `all_realization` | one error source each |
| `all` | the main fit and every enabled error source |
| `all_em` | the EM chains of a run with an `em:` block (below) |

## What a run does

```
train_flows            n_flows conditional flows, each its own job
sample_from_flows      one shared sample of phase-space points from all flows
calculate_gradients    each flow's ln f and its gradients at those points
combine_gradients      a robust mean across the flows, per point
train_potential        n_potentials fits of Phi(x), n(x) and the frame to those gradients
plot_*                 diagnostic figures (python -m deeppot.diagnostics)
```

Nothing is a single fit. The flows are an ensemble because one flow's gradient error is
not known from that flow alone; the sample is shared so that the flows can be compared and
combined point by point; the potentials are an ensemble for the same reason as the flows.
The ensemble sizes are config values (`n_flows`, `n_potentials`), never part of a name.

The output tree mirrors this:

```
outputs/
  provenance/        the inputs as run, and a manifest
  <source>/
    models/          df/flow_<k>/ and Phi_n<N>/Phi_<j>/, the checkpoints
    data/            df_samples, df_gradients_individual/, df_gradients_n<N>.h5
    logs/            one .out and .err per job
    plots/           df/ and potential/, see the README's "A run's structure"
```

### Sources: the error budget

`<source>` is `bestfit` for the main fit. Each further source repeats the pipeline on a
variation of the input, so the spread across sources is one term of the error budget:

| Source | Varies | Reads |
|---|---|---|
| `bootstrap_<i>` | which stars (shot noise) | `<input_dir>/bootstrap/<input_basename>_bootstrap_<i>.h5` |
| `resample_<i>` | each star within its measurement error | `<input_dir>/resample/…_resample_<i>.h5` |
| `realization_<i>` | an independent draw of the same population (a mock) | `<input_dir>/realization/…_realization_<i>.h5` |
| `x0v0_<i>` | the assumed position and velocity of the system's centre | nothing new: it refits the potential on the bestfit gradients |

Sources are switched on in `config.yaml` (`enable_bootstrap: true`, `n_bootstrap: 8`, …).
You make the input files; the workflow only reads them.

## config.yaml

The keys a first run needs:

```yaml
input_data: "../../data/my_sample.h5"   # the catalogue, see data_format.md
params_file: options.json
n_flows: 4
n_potentials: 4
gaia_units: true        # the data are in kpc and 100 km/s
mask_file: "../../data/my_mask.h5"      # optional: where the sample is trusted
```

Further keys, all optional: `potential_mask_file` (fit the potential inside a smaller mask
than the one the sample was drawn in), `fraction_sampled_spatially_uniformly` (part of the
sample at positions uniform in the mask), `samples_file` and `gradients_file` (reuse
another run's sample or gradients), `suffix`, the `enable_*` and `n_*` keys of the error
sources, an `x0v0:` block with the centre's values and errors, a `plots:` block, and an
`em:` block. `workflow/rules/common.smk` reads them all and says what each does.

## options.json

Three blocks, each read by one stage:

- `df`: the flows. `spatial_flow_opts` for n(x), `conditional_velocity_flow_opts` for
  p(v | x): network (`vector_field_opts`), learning-rate schedule, epochs, batch size.
- `flow_sampling`: the size of the shared sample and the batch sizes of the evaluation.
- `Phi`: the potential fit. `potential_nn_opts` for Phi, `selection_function_opts` for
  ln n, `loss_opts` for the weights of the loss terms, and `frameshift_opts` for the frame
  in which the distribution is assumed stationary: the centre's distance `r0`, its velocity
  `v0_*`, the rotation rate `omega`, each with a `_trainable` flag.

The workflow splits the file into its three blocks and each stage depends on its own
block only, so editing `Phi` does not retrain the flows.

Two settings are fixed by convention and should not be searched: `lambda_` (the penalty on
negative density) stays 1 and `lambda_selection_function` stays 0, because the objective a
search would use cannot see what they protect.

## Choosing hyperparameters

Flow and potential hyperparameters come from a search, `python -m deeppot.flow_search`
(one optuna study per component: `spatial`, `velocity`, `potential`). The usual sequence
inside a run directory:

```bash
# 1. search the two flow components on the catalogue
python -m deeppot.flow_search launch --data <catalogue> --options options.json \
    --search search_space_flows.json --study-dir studies/<site> --total-trials 32
# 2. write the picked trials into an options file
python -m deeppot.flow_search pick --study-dirs studies/<site> --component spatial  --options options.json --out picked.json
python -m deeppot.flow_search pick --study-dirs studies/<site> --component velocity --options picked.json
# 3. train the flows and make the gradients with them, then search the potential on the gradients
../../bin/dpot-run outputs/bestfit/data/df_gradients_n4.h5
python -m deeppot.flow_search launch --data outputs/bestfit/data/df_gradients_n4.h5 \
    --options picked.json --search search_space_potential.json --components potential \
    --study-dir studies/<site> --total-trials 32
python -m deeppot.flow_search pick --study-dirs studies/<site> --component potential --options picked.json
# 4. the fit
../../bin/dpot-run all_bestfit
```

`pick` does not take the nominally best trial. Every trial is scored on the same held-out
rows, so the error of a difference between two trials is known; among the trials tied with
the best within that error, `pick` takes the cheapest. The module docstring of
`deeppot.flow_search` describes the study layout, resuming and the search-space file.

`<site>` is a label of your choice for the machines that share one filesystem. The studies
are SQLite files: never let two machines that do not share a filesystem's locks write to
one study.

## Measurement errors: the EM stage

With per-star astrometric errors in the catalogue, the flows can be trained on the
distribution before the errors, by stochastic EM (`deeppot.denoising`, command
`dpot-denoise`). In a run it is an `em:` block in `config.yaml`; `all_em` runs the chains,
you choose the iterations to keep from their histories (`dpot-denoise select`), list them
as `em.members`, and `all_bestfit` then uses them in place of freshly trained flows. The
docstring of `workflow/rules/denoising.smk` has the block's keys, and
`tests/denoising_smoke/` is a ten-minute end-to-end run of the stage.

## Many runs: names, notes and comparisons

A project is dozens of runs, so three habits keep it readable.

**Names say what was fitted.** `<data>_<sample>_<case>`: the dataset, the volume or
observation, then the model and its modifiers, for example `lmc_5kpc_plain`,
`lmc_5kpc_plain_em`. No ensemble size, machine name, `_old` or `_v2` in a name. To rename,
`mv old new && ln -s new old`, so configs that point at the old name still resolve.

**Each run keeps a `NOTES.md`.** What the run is for, the exact command that started it,
decisions made along the way and why, and its status. A run whose notes are current can be
picked up by someone else, or by you in three months.

**A variation is a new run, not an edit.** To test another frame, mask or prior, make a
sibling directory with its own config and options. Siblings can share the expensive parts:
`gradients_file: ../<parent>/outputs/bestfit/data/df_gradients_n4.h5` with the target
`all_potential` fits new potentials on the parent's gradients and trains no flows. Never
edit a finished run to try something: the outputs would no longer match the inputs beside
them.

A development run and a production run have the same shape and use the same workflow. They
differ in the target, the ensemble sizes and the profile.

## Long jobs

Training writes progress bars to stdout, which Python block-buffers when it is not a
terminal. Run a long command as `PYTHONUNBUFFERED=1 <command> 2>&1 | tee <log>` inside
tmux or screen. The workflow's own jobs log to `outputs/<source>/logs/`.

Identical runs are not bit-identical: GPU training is not deterministic. Before reading a
difference between two fits, measure the difference between two reruns of one.
