# Workflow profiles

A profile contains the settings of one machine. The Snakefile declares only generic resources
(`threads`, `mem_mb`, `runtime`, `slurm_jobname`). A profile translates them into the terms of
its machine and provides the shell commands that are run before each rule. The same workflow
therefore runs on every machine.

```
profiles/
├── local/    one machine, one GPU, no scheduler: rules run one after another
├── node/     one machine, several GPUs, no scheduler: one rule per GPU
└── slurm/    a SLURM cluster, one job per rule: a template to copy and complete
```

Each profile consists of two files:

- `config.yaml`: the executor, job limits, `default-resources` and per-rule `set-resources`. It
  also sets `cluster=<name>` to the name of the profile directory, which the Snakefile uses to
  locate `env.sh`.
- `env.sh`: shell commands that are sourced before every rule (through `shell.prefix`).

## Usage

```bash
cd runs/<name>
../../bin/dpot-run --profile local  all_bestfit
../../bin/dpot-run --profile node   all_bestfit
```

`dpot-run` uses the profile given by `--profile`, otherwise `$DPOT_CLUSTER`, otherwise `local`.
It is equivalent to `snakemake --snakefile ../../workflow/Snakefile --workflow-profile
../../workflow/profiles/<name> <target>`.

## Environment activation: site.sh

The way the Python environment is activated (a conda command, a module, a path) depends on the
machine and is not stored in a tracked file. Every `env.sh` sources a file `site.sh` in the same
directory, if it exists. For example:

```bash
# workflow/profiles/local/site.sh
source ~/miniforge3/etc/profile.d/conda.sh
conda activate py312jax
```

`site.sh` is ignored by git. Without it, the environment has to be active in the shell that
calls `dpot-run`. With a scheduler this is not sufficient, because a job does not necessarily
inherit the environment of the shell that submitted it.

## Adding a profile for another machine

Copy the most similar profile to `profiles/<name>/`, set `cluster=<name>` in its `config.yaml`,
adjust the partitions and GPU options, and put the environment activation in `site.sh`.
Directories under `profiles/` other than the three listed above are ignored by git, so a site
profile is not committed. A dry run checks the profile without executing any job:

```bash
cd runs/<name>
../../bin/dpot-run --profile <name> -n all_bestfit
```

## Resources

Rules declare generic resources, and profiles can override them. Most rules require a GPU, so
`default-resources` assigns one and `set-resources` removes it for the exceptions:

| Rule | Resources |
|---|---|
| `train_flows`, `sample_from_flows`, `sample_for_plots`, `calculate_gradients` | GPU, long runtime |
| `train_potential`, `train_analytic_potential`, `em_estep_shard`, `em_iteration` | GPU, long runtime |
| `plot_*` | GPU, short runtime |
| `combine_gradients` | CPU only, 8 GB, 20 min |
| `split_params`, `generate_x0v0_*`, `snapshot_provenance`, `em_chain_config`, `em_export` | run locally, never submitted |

Notes:

- A new CPU-only rule has to be added to `set-resources` in every scheduler profile. Otherwise
  it is assigned a GPU.
- A `runtime` in a profile needs a unit (`"20m"`). Snakemake interprets a number without a unit
  in a profile as seconds. A `runtime=` in a rule of the Snakefile is in minutes and takes
  precedence over `default-resources`.
- GPU options belong in the `constraint` and `gres` resources, not in `slurm_extra`. The SLURM
  plugin rejects `--constraint`, `--gres` and `--gpus` in `slurm_extra` without an error message
  in the log, and the workflow then waits with no job in the queue.

## The node profile on shared machines

On a machine without a scheduler, several users can start jobs on the same GPU. The `node`
profile therefore uses one lock per GPU. Each rule takes the first free GPU listed in
`DPOT_GPUS` (by default all GPUs of the machine) and holds its lock until the rule finishes. The
locks are per machine and not per user, so they are respected by everyone who runs through this
profile. A job started outside the workflow takes no lock and should use a GPU that is not
listed in `DPOT_GPUS`.

`max-threads: 1` makes every rule occupy one slot, so `--cores` is the number of rules that run
at the same time. It should equal the number of GPUs in `DPOT_GPUS`.

The workflow should be started inside tmux or screen, because the rules are child processes of
the Snakemake process and end with it. Only one Snakemake process may run in a run directory at
a time. Snakemake stores its state in the run directory, and two processes in the same
directory, including processes on two machines that share the filesystem, corrupt this state.
