# Running Deep Potential

This page describes how an analysis is organised and run: the run directory, the workflow and
its targets, the output layout, the configuration files, hyperparameter search and the denoising
stage. [examples/plummer/](../examples/plummer/) is a complete run that takes about 20 minutes
on one GPU and can be read alongside this page.

## The run directory

An analysis is organised as a run, which is a directory with two input files and one output
tree:

```
runs/<name>/
  config.yaml     the dataset, ensemble sizes, sources of uncertainty, plots
  options.json    model hyperparameters: the flows, the sampling, the potential
  NOTES.md        purpose of the run, the command that started it, its status
  outputs/        everything the workflow writes
```

`config.yaml` specifies what is fitted and how many times. `options.json` specifies the models.
For example, the number of potentials in the ensemble is set in `config.yaml`, and the width of
a network in `options.json`.

The workflow writes only inside the run directory, and paths in `config.yaml` are relative to
it. `outputs/provenance/` records the configuration and options as they were used, the package
version and the git commit.

The `runs/` directory is not tracked by git. A run can be reproduced from its two input files,
its data and the commit recorded in its provenance.

## Starting a run

```bash
cd runs/<name>
../../bin/dpot-run -n all_bestfit     # dry run: list the jobs that would be executed
../../bin/dpot-run all_bestfit        # execute them
```

`dpot-run` is a wrapper around `snakemake`. It selects a profile (`--profile <name>`, otherwise
`$DPOT_CLUSTER`, otherwise `local`) and passes all other arguments to Snakemake. Profiles hold
the machine-specific settings and are described in
[workflow/profiles/README.md](../workflow/profiles/README.md).

The workflow can be resumed. A step whose output exists and is newer than its inputs is skipped,
so repeating the command continues an interrupted run. A dry run that reports "Nothing to be
done" indicates that the run is complete.

### Targets

| Target | Result |
|---|---|
| `all_flows` | the flow ensemble |
| `all_df_diagnostics` | the flows, the shared sample, the gradients and the distribution-function figures |
| `all_bestfit` | the main fit: flows, gradients, the potential ensemble and figures |
| `all_potential` | the potential ensemble, fitted to existing gradients (`gradients_file`) |
| `all_bootstrap`, `all_resample`, `all_x0v0`, `all_realization` | one source of uncertainty each (see below) |
| `all` | the main fit and every enabled source of uncertainty |
| `all_em` | the EM chains of a run with an `em:` block (see "Denoising") |

## Pipeline stages

```
train_flows            n_flows conditional flows, one job each
sample_from_flows      one shared sample of phase-space points drawn from all flows
calculate_gradients    ln f and its gradients at those points, for each flow
combine_gradients      a robust mean over the flows at each point
train_potential        n_potentials fits of Phi(x), n(x) and the frame to the combined gradients
plot_*                 diagnostic figures (python -m deeppot.diagnostics)
```

Both the flows and the potentials are trained as ensembles. The error of a single flow's
gradients cannot be estimated from that flow alone, so several flows are evaluated at one shared
sample and combined point by point. The potentials are an ensemble for the same reason. The
ensemble sizes are set by `n_flows` and `n_potentials` in `config.yaml`.

## Output layout

```
outputs/
  provenance/        the inputs as used, and a manifest
  <source>/          bestfit, bootstrap_<i>, resample_<i>, realization_<i>, x0v0_<i>
    models/          checkpoints: df/flow_<k>/ and Phi_n<N>/Phi_<j>/
    data/            df_samples, df_gradients_individual/ (per flow), df_gradients_n<N>.h5 (combined)
    logs/            one .out and one .err file per job
    plots/           diagnostic figures
```

The figures of a source are written by `python -m deeppot.diagnostics` (workflow rules
`plot_df_suites` and `plot_potential_suites`) into `plots.output_dir`, which defaults to
`outputs/<source>/plots`:

```
plots/
  df/                  figures made from the saved gradients and samples
  potential/           figures made from the trained potentials
    metadata.json      inputs with hashes, axis limits, the files written, what was skipped
    ensemble/          figures of the whole ensemble, one folder per suite (`plots.suites`)
    members/           figures of single flows or potentials
```

- Member figures are not drawn by default. Set `plots.member_plots: true` or pass
  `--member-plots` to draw each potential into `members/Phi_<i>/`.
- A plotting stage does not overwrite existing figures. To draw a set again, set
  `plots.output_dir` to a new directory or remove the old one first.
- Several suites are specific to the Milky Way (`clearpotential_projections`,
  `mw2022_comparison`, `tomography`, `projections_*`). In these, heights are measured from the
  Galactic plane, with the height of the Sun set by `plots.z_sun`.

## Sources of uncertainty

`<source>` is `bestfit` for the main fit. Each further source repeats the pipeline on a
variation of the input. The spread over the members of a source estimates one contribution to
the uncertainty:

| Source | What varies | Input |
|---|---|---|
| `bootstrap_<i>` | the stars in the sample (sampling noise) | `<input_dir>/bootstrap/<input_basename>_bootstrap_<i>.h5` |
| `resample_<i>` | each star, within its measurement uncertainty | `<input_dir>/resample/…_resample_<i>.h5` |
| `realization_<i>` | an independent draw of the same population (mocks) | `<input_dir>/realization/…_realization_<i>.h5` |
| `x0v0_<i>` | the assumed position and velocity of the system's centre | none: the potential is refitted to the bestfit gradients |

Sources are enabled in `config.yaml` (`enable_bootstrap: true`, `n_bootstrap: 8`, and so on).
The input files of a source are prepared by the user; the workflow only reads them.

## config.yaml

A minimal configuration:

```yaml
input_data: "../../data/my_sample.h5"   # the catalogue, see data_format.md
params_file: options.json
n_flows: 4
n_potentials: 4
gaia_units: true                        # the data are in kpc and 100 km/s
mask_file: "../../data/my_mask.h5"      # optional: the region where the sample is used
```

Optional keys include:

- `potential_mask_file`: fit the potential inside a smaller mask than the one used for sampling.
- `fraction_sampled_spatially_uniformly`: draw part of the sample at positions uniform in the
  mask.
- `samples_file`, `gradients_file`: reuse the sample or the gradients of another run.
- `suffix`: a label appended to the names of the output files.
- `enable_*` and `n_*` for the sources of uncertainty, and an `x0v0:` block with the values and
  uncertainties of the centre.
- `plots:` for the diagnostic figures and `em:` for the denoising stage.

All keys are read in `workflow/rules/common.smk`, which documents each of them.

## options.json

The file has three blocks, each read by one stage:

- `df`: the flows. `spatial_flow_opts` describes the flow for n(x) and
  `conditional_velocity_flow_opts` the flow for p(v | x). Each holds the network
  (`vector_field_opts`), the learning-rate schedule, the number of epochs and the batch size.
- `flow_sampling`: the size of the shared sample and the batch sizes used to evaluate it.
- `Phi`: the potential fit. `potential_nn_opts` describes the network for Φ,
  `selection_function_opts` the network for ln n, and `loss_opts` the weights of the loss terms.
  `frameshift_opts` sets the frame in which the distribution is assumed to be stationary: the
  distance of the centre `r0`, its velocity `v0_*` and the rotation rate `omega`, each with a
  `_trainable` flag.

The workflow splits the file into these blocks, and each stage depends only on its own block.
Editing `Phi` therefore does not cause the flows to be retrained.

Two loss weights should be left at their defaults and not included in a search: `lambda_`, the
penalty on negative density, at 1, and `lambda_selection_function` at 0. The validation loss
used in a search is not sensitive to negative densities, so a search would reduce the penalty
without any visible cost.

## Hyperparameter search

Flow and potential hyperparameters are selected with `python -m deeppot.flow_search`, which runs
one Optuna study per component (`spatial`, `velocity`, `potential`). A typical sequence, from
inside a run directory:

```bash
# 1. Search the two flow components on the catalogue.
python -m deeppot.flow_search launch --data <catalogue> --options options.json \
    --search search_space_flows.json --study-dir studies/<site> --total-trials 32

# 2. Write the selected trials into an options file.
python -m deeppot.flow_search pick --study-dirs studies/<site> --component spatial  --options options.json --out picked.json
python -m deeppot.flow_search pick --study-dirs studies/<site> --component velocity --options picked.json

# 3. Train the flows and compute the gradients, then search the potential on the gradients.
../../bin/dpot-run outputs/bestfit/data/df_gradients_n4.h5
python -m deeppot.flow_search launch --data outputs/bestfit/data/df_gradients_n4.h5 \
    --options picked.json --search search_space_potential.json --components potential \
    --study-dir studies/<site> --total-trials 32
python -m deeppot.flow_search pick --study-dirs studies/<site> --component potential --options picked.json

# 4. Run the fit.
../../bin/dpot-run all_bestfit
```

`pick` does not necessarily select the trial with the lowest loss. All trials are scored on the
same held-out rows, which gives the uncertainty of the difference between two trials. Among the
trials that are consistent with the best one within that uncertainty, `pick` selects the
cheapest. The module docstring of `deeppot.flow_search` describes the study layout, resuming a
search and the search-space file.

`<site>` is a label for a set of machines that share a filesystem. The studies are stored as
SQLite files, so a study must not be written from machines that do not share file locking.

## Denoising

If the catalogue contains per-star astrometric uncertainties, the flows can be trained on the
distribution before measurement errors, using stochastic expectation-maximisation
(`deeppot.denoising`, command `dpot-denoise`). In a run this is configured by an `em:` block in
`config.yaml`:

1. `dpot-run all_em` runs the EM chains.
2. `dpot-denoise select` reports the iteration to keep for each chain, based on the chain
   histories.
3. The selected iterations are listed under `em.members`, and `all_bestfit` then uses them in
   place of newly trained flows.

The keys of the `em:` block are documented in `workflow/rules/denoising.smk`, and the required
catalogue columns in [data_format.md](data_format.md). `tests/denoising_smoke/` runs the stage
end to end in about ten minutes.

## Conditioning on labels

The flows and the tracer density can be conditioned on additional per-star labels, for example
metallicity. The labels are stored in the catalogue (see [data_format.md](data_format.md)) and
selected with `df.theta_names` in `options.json`. This feature is experimental: it is covered by
unit tests, but it has not been shown to improve the recovered potential.

## Organising a project

A project usually consists of many runs. The following conventions keep them manageable.

- Run names follow `<data>_<sample>_<case>`: the dataset, the volume or observation, then the
  model and its modifiers, for example `lmc_5kpc_plain` and `lmc_5kpc_plain_em`. Names do not
  contain ensemble sizes, machine names or version suffixes. To rename a run, use
  `mv old new && ln -s new old`, so that configurations which refer to the old name still
  resolve.
- Each run has a `NOTES.md` with its purpose, the command that started it, the decisions taken
  and its status.
- A variation is a new run. To test another frame, mask or prior, create a sibling directory
  with its own configuration and options instead of editing a finished run, so that the outputs
  of every run remain consistent with its inputs. A sibling can reuse the expensive stages of
  its parent: with `gradients_file: ../<parent>/outputs/bestfit/data/df_gradients_n4.h5` and the
  target `all_potential`, new potentials are fitted to the parent's gradients and no flows are
  trained.

Development and production runs have the same structure and use the same workflow. They differ
in the target, the ensemble sizes and the profile.

## Practical notes

- Training prints progress bars to standard output, which Python buffers when the output is not
  a terminal. For long commands use `PYTHONUNBUFFERED=1 <command> 2>&1 | tee <log>` inside tmux
  or screen. Jobs started by the workflow write their logs to `outputs/<source>/logs/`.
- Training on a GPU is not deterministic, so two identical runs do not give identical numbers.
  The difference between two repeats of the same fit should be measured before a difference
  between two variants is interpreted.
