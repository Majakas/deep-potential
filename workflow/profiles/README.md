# Workflow profiles

**All differences between machines live here and nowhere else.** The Snakefile declares only
logical resources (`threads`, `mem_mb`, `runtime`, `slurm_jobname`); a profile translates those
into its machine's terms and supplies the shell preamble. One workflow and a few small profiles
mean a rule added once works everywhere.

```
profiles/
├── local/    one machine, one GPU, no scheduler: the rules run one after another
├── node/     one machine, several GPUs, no scheduler: one rule per GPU
└── slurm/    a SLURM cluster, one job per rule: a template to copy and fill in
```

Each profile is two files:

- `config.yaml`: executor, job limits, `default-resources`, and per-rule `set-resources`
  overrides. It also sets `cluster=<name>`, the directory name, which the Snakefile uses to
  find the matching `env.sh`.
- `env.sh`: the shell preamble, sourced before every rule by `shell.prefix`.

## Usage

```bash
cd runs/<name>
../../bin/dpot-run --profile local  all_bestfit
../../bin/dpot-run --profile node   all_bestfit
```

`dpot-run` takes the profile from `--profile`, else from `$DPOT_CLUSTER`, else `local`. It is a
thin wrapper: `snakemake --snakefile ../../workflow/Snakefile --workflow-profile
../../workflow/profiles/<name> <target>` is the same call.

## site.sh: your machine's environment

How the Python environment is activated (a conda line, a module, a path) belongs to a machine,
not to the workflow, so no tracked file contains it. Every `env.sh` here sources a file `site.sh`
beside it when one exists. Put your activation there:

```bash
# workflow/profiles/local/site.sh
source ~/miniforge3/etc/profile.d/conda.sh
conda activate py312jax
```

`site.sh` is ignored by git. Without one, activate the environment in the shell that calls
`dpot-run`; with a scheduler that is not enough, because a job may inherit nothing from the
shell that submitted it.

## Your own cluster

Copy the closest profile to `profiles/<name>/`, set `cluster=<name>` in its `config.yaml`,
adjust partitions and GPU flags there and the environment in `site.sh`. A directory under
`profiles/` other than the three above is ignored by git, so a site's profile stays out of the
shared history. Then check that the translation resolves without running anything:

```bash
cd runs/<name>
../../bin/dpot-run --profile <name> -n all_bestfit
```

## Resource contract

Rules declare generic resources; profiles override. Almost every rule wants a GPU, so
`default-resources` grants one and `set-resources` takes it away from the exceptions:

| Rule | Needs |
|---|---|
| `train_flows`, `sample_from_flows`, `sample_for_plots`, `calculate_gradients` | GPU, long runtime |
| `train_potential`, `train_analytic_potential`, `em_estep_shard`, `em_iteration` | GPU, long runtime |
| `plot_*` | GPU, short runtime |
| `combine_gradients` | **CPU only**, 8 GB, 20 min |
| `split_params`, `generate_x0v0_*`, `snapshot_provenance`, `em_chain_config`, `em_export` | local, never submitted |

When adding a CPU-only rule, add it to `set-resources` in every scheduler profile; otherwise
it occupies a GPU.

Give a profile's `runtime` a unit (`"20m"`). Snakemake reads a bare number there as seconds,
and `runtime: 20` becomes a one-minute limit. A rule's own `runtime=` in a Snakefile is in
minutes, and it beats `default-resources`.

GPU flags go in the `constraint` and `gres` resources, not `slurm_extra`. The SLURM plugin
refuses `--constraint`, `--gres` and `--gpus` there, and the refusal does not reach the log:
the controller waits with nothing in the queue.

## The node profile and shared machines

On a node without a scheduler nothing stops two people from using one GPU, so the `node`
profile takes a lock per GPU: each rule pins the first free GPU of `DPOT_GPUS` (default: all of
the node's) and holds its lock until the rule's shell exits. The locks are per node, not per
user, so everyone who runs through this profile sees them. A job started by hand takes no
lock; give it GPUs outside `DPOT_GPUS`.

`max-threads: 1` makes every rule one slot, so `--cores` is the number of rules that run at
once. Keep it equal to the number of GPUs in `DPOT_GPUS`.

Start the controller inside tmux or screen: the rules are its children and end with it. Run
one controller per run directory. Snakemake keeps its state in the run directory, and two
controllers there, or one on each of two machines that share the disk, corrupt it.
