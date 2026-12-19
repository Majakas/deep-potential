"""Shared configuration, source resolution and target assembly.

Everything here is pure Python evaluated at parse time -- no rules. The two ideas
worth knowing:

1. **`{source}` is the error-budget axis.** A source is `bestfit`, `bootstrap_{i}`,
   `resample_{i}`, `realization_{i}` or `x0v0_{i}`. Each gets its own input data file
   and its own subtree under `outputs/`. `realization_{i}` is an independent training set
   of the same population (a mock's), read like `bootstrap_{i}`. `x0v0_*` is special: it perturbs the assumed Galactic
   centre, which does not change the DF, so it reuses the bestfit gradients and
   trains only a potential.

2. **`ancient()` on the split option files.** Editing the `Phi` block of
   `options.json` must not retrain flows. `split_params` writes the three component
   files only when their content actually changes (`write_if_different`), and the
   flow rules consume them as `ancient()`, so a touched-but-unchanged file never
   triggers a rerun.
"""

import copy
import os

import yaml


# =============================================================================
# HELPERS
# =============================================================================

def write_if_different(obj, fname):
    """Write JSON only when the content changes, so mtimes stay stable.

    Snakemake triggers on mtime. Rewriting an identical options file would retrain
    a 16-flow ensemble for nothing.
    """
    path = Path(fname)
    content = json.dumps(obj, indent=4, sort_keys=False)
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Updating {fname}")
    path.write_text(content)


def sample_1sigma_surface(mean, cov, rng):
    """Draw a point uniformly on the 1-sigma surface of a multivariate Gaussian."""
    L = np.linalg.cholesky(cov)
    x = rng.normal(size=len(mean))
    x /= np.linalg.norm(x)
    return mean + L @ x


def generate_x0v0_params(base_params, x0v0_idx, x0v0_config):
    """Perturb the assumed Galactic-centre position/velocity.

    Indices 0-7 walk each of (x_0, v_0_x, mu_l, mu_b) to +/-1 sigma individually;
    indices >= 8 draw from the 1-sigma surface of the joint ellipsoid. The RNG is
    seeded by the index, so member i is always the same perturbation.
    """
    params = copy.deepcopy(base_params)

    theta = np.array([
        x0v0_config["x_0"], x0v0_config["v_0_x"],
        x0v0_config["mu_l"], x0v0_config["mu_b"],
    ])
    theta_err = np.array([
        x0v0_config["x_0_err"], x0v0_config["v_0_x_err"],
        x0v0_config["mu_l_err"], x0v0_config["mu_b_err"],
    ])

    rng = np.random.default_rng(x0v0_idx)
    if x0v0_idx < 8:
        footprint = np.zeros(4)
        footprint[x0v0_idx // 2] = [1, -1][x0v0_idx % 2]
        theta_new = theta + footprint * theta_err
    else:
        theta_new = sample_1sigma_surface(theta, np.diag(theta_err**2), rng)

    x_0_new, v_0_x_new, mu_l_new, mu_b_new = theta_new

    # ((mas).to(rad) / yr * kpc).to(100 km/s)
    coef = 0.004740470463533349

    params["Phi"]["frameshift_opts"]["r0"] = float(x_0_new)
    params["Phi"]["frameshift_opts"]["v0_x"] = float(v_0_x_new)
    params["Phi"]["frameshift_opts"]["v0_y"] = float(coef * x_0_new * mu_l_new)
    params["Phi"]["frameshift_opts"]["v0_z"] = float(coef * x_0_new * mu_b_new)

    return params


# =============================================================================
# CONFIGURATION
# =============================================================================

SUFFIX = config.get("suffix", "")
if SUFFIX:
    SUFFIX = f"_{SUFFIX}"

N_FLOWS = config["n_flows"]
N_POTENTIALS = config["n_potentials"]
TRAIN_ANALYTIC = config.get("train_analytic", False)
GAIA_UNITS = config.get("gaia_units", False)
FLOW_SEEDS = list(range(N_FLOWS))
POTENTIAL_SEEDS = list(range(N_POTENTIALS))

INPUT_DATA = config["input_data"]
MASK_FILE = config.get("mask_file")
# train_potential keeps the samples inside potential_mask_file, so one sample set serves any
# mask inside mask_file. Changing mask_file itself reruns sampling and everything after it.
POTENTIAL_MASK_FILE = config.get("potential_mask_file", MASK_FILE)
# A mask inside potential_mask_file, the core volume: Phi and n train on every sample inside
# potential_mask_file, the frame on the samples inside this one alone, so the rest is a buffer.
POTENTIAL_CORE_MASK_FILE = config.get("potential_core_mask_file")

# The share of the sample points with positions uniform in mask_file; the rest are drawn
# from the flows (and ignore mask_file). Production uses 0.0. A higher value is a check that
# the halo, where few stars are, comes out right.
FRACTION_UNIFORM = config.get("fraction_sampled_spatially_uniformly", 0.0)

# Resource defaults. Rules declare these; the profile overrides per cluster via
# `set-resources`, and a run can tune them in its own config.yaml.
MEM_MB = config.get("mem_mb", 125000)
RUNTIME = config.get("runtime", 1439)
THREADS = config.get("threads", 8)

ENABLE_BOOTSTRAP = config.get("enable_bootstrap", False)
N_BOOTSTRAP = config.get("n_bootstrap", 0)
BOOTSTRAP_INDICES = list(range(N_BOOTSTRAP)) if ENABLE_BOOTSTRAP else []
N_FLOWS_BOOTSTRAP = config.get("n_flows_per_bootstrap", N_FLOWS)
N_POTENTIALS_BOOTSTRAP = config.get("n_potentials_per_bootstrap", N_POTENTIALS)
FLOW_SEEDS_BOOTSTRAP = list(range(N_FLOWS_BOOTSTRAP))
POTENTIAL_SEEDS_BOOTSTRAP = list(range(N_POTENTIALS_BOOTSTRAP))

ENABLE_RESAMPLE = config.get("enable_resample", False)
N_RESAMPLE = config.get("n_resample", 0)
RESAMPLE_INDICES = list(range(N_RESAMPLE)) if ENABLE_RESAMPLE else []
N_FLOWS_RESAMPLE = config.get("n_flows_per_resample", N_FLOWS)
N_POTENTIALS_RESAMPLE = config.get("n_potentials_per_resample", N_POTENTIALS)
FLOW_SEEDS_RESAMPLE = list(range(N_FLOWS_RESAMPLE))
POTENTIAL_SEEDS_RESAMPLE = list(range(N_POTENTIALS_RESAMPLE))

# Independent training sets of the same population, e.g. a mock's realizations, read as
# {input_dir}/{realization_subdir}/{input_basename}_realization_{i}.h5.
ENABLE_REALIZATION = config.get("enable_realization", False)
N_REALIZATION = config.get("n_realization", 0)
REALIZATION_INDICES = list(range(N_REALIZATION)) if ENABLE_REALIZATION else []
N_FLOWS_REALIZATION = config.get("n_flows_per_realization", N_FLOWS)
N_POTENTIALS_REALIZATION = config.get("n_potentials_per_realization", N_POTENTIALS)
FLOW_SEEDS_REALIZATION = list(range(N_FLOWS_REALIZATION))
POTENTIAL_SEEDS_REALIZATION = list(range(N_POTENTIALS_REALIZATION))

# A fixed sample set in place of sample_from_flows: every source's flows are evaluated
# at these points, so the fits of different sources compare point by point.
SAMPLES_FILE = config.get("samples_file")

# A parent run's combined gradients: this run fits Phi alone on them (target all_potential), inside its own
# potential_mask_file, and trains, samples and plots no flows. It is how one draw serves a ladder of potential
# masks, each rung a sibling run with its own Phi search, without the parent's fits being replaced.
GRADIENTS_FILE = config.get("gradients_file")

# The n-only fit: the force known at each sample (force_file: q and acc row for row with
# the gradients' points), only ln n trained (fit_all --potential-force). On a mock with the
# true force its residual is the gradient error no n removes. Its own options file.
FORCE_FILE = config.get("force_file")
PARAMS_N_ONLY_FILE = config.get("params_n_only_file", f"options_n_only{SUFFIX}.json")
N_ONLY_SEEDS = list(range(config.get("n_n_only", 1))) if FORCE_FILE else []

ENABLE_X0V0 = config.get("enable_x0v0", False)
N_X0V0 = config.get("n_x0v0", 0)
X0V0_INDICES = list(range(N_X0V0)) if ENABLE_X0V0 else []

ENABLE_PLOT_SUITES = config.get("plots", {}).get("enabled", bool(config.get("plots")))

# The projection figures (plots.suites: projections_spatial / _6d / _feh) compare the data with a draw of the flows
# of their own, `sample_for_plots`: not the master sample, whose uniform-position rows are unmarked. Seeded apart
# from the master's (0), so its points are independent of the gradients' points.
PLOT_PROJECTIONS = config.get("plots", {}).get("projections", {})
PLOT_N_SAMPLES = PLOT_PROJECTIONS.get("n_samples", 1048576)
PLOT_SAMPLE_SEED = PLOT_PROJECTIONS.get("seed", 1)

PARAMS_FILE = config.get("params_file", f"options{SUFFIX}.json")
PARAMS_ANALYTIC_FILE = config.get("params_analytic_file", f"options_analytic{SUFFIX}.json")
PARAMS_STEM = PARAMS_FILE[:-5]
PARAMS_ANALYTIC_STEM = PARAMS_ANALYTIC_FILE[:-5]

SOURCE_PATTERN = "bestfit|bootstrap_[0-9]+|resample_[0-9]+|realization_[0-9]+|x0v0_[0-9]+"
FULL_PIPELINE_PATTERN = "bestfit|bootstrap_[0-9]+|resample_[0-9]+|realization_[0-9]+"

PROVENANCE = "outputs/provenance/manifest.json"

# A mixture of discrete populations (`deeppot.populations`): `populations: {<name>: <run dir>}` names one flow-only
# run per population, and this run stacks their bestfit samples, gradients and plot draw (rules stack_populations,
# stack_population_draws) with a one-hot population θ, for one potential. It trains and samples no flows itself:
# their rules match no source here (FLOW_SOURCE_PATTERN), so a population file that is missing stops the workflow
# instead of starting flows on the whole mixture. Member i of the stack is member i of every population, so the
# populations share n_flows and suffix.
POPULATIONS = dict(config.get("populations") or {})
POPULATION_CATALOGUES = {}
for _name, _dir in POPULATIONS.items():
    _pop = yaml.safe_load((Path(_dir) / "config.yaml").read_text())
    _suffix = f"_{_pop['suffix']}" if _pop.get("suffix") else ""
    if _pop["n_flows"] != N_FLOWS or _suffix != SUFFIX:
        raise WorkflowError(f"population {_name} ({_dir}) has n_flows {_pop['n_flows']} and suffix {_suffix!r}, "
                            f"this run {N_FLOWS} and {SUFFIX!r}")
    POPULATION_CATALOGUES[_name] = os.path.normpath(f"{_dir}/{_pop['input_data']}")
if POPULATIONS and (BOOTSTRAP_INDICES or RESAMPLE_INDICES or REALIZATION_INDICES or SAMPLES_FILE):
    raise WorkflowError("a population mixture stacks the bestfit files only; bootstrap, resample, realization and "
                        "samples_file are not implemented for it")
FLOW_SOURCE_PATTERN = "(?!)" if POPULATIONS else FULL_PIPELINE_PATTERN


# =============================================================================
# SOURCE RESOLUTION
# =============================================================================

def get_input_data_file(source):
    """The training data for a source."""
    if source == "bestfit" or source.startswith("x0v0_"):
        # x0v0 perturbs the assumed frame, not the data.
        return config["input_data"]
    kind, idx = source.rsplit("_", 1)
    subdir = config.get(f"{kind}_subdir", kind)
    return f"{config['input_dir']}/{subdir}/{config['input_basename']}_{kind}_{idx}.h5"


def get_source_input_data(wildcards):
    return get_input_data_file(wildcards.source)


def get_flow_seeds_for_source(source):
    if source.startswith("bootstrap_"):
        return FLOW_SEEDS_BOOTSTRAP
    if source.startswith("resample_"):
        return FLOW_SEEDS_RESAMPLE
    if source.startswith("realization_"):
        return FLOW_SEEDS_REALIZATION
    return FLOW_SEEDS


def get_n_flows_for_source(source):
    if source.startswith("bootstrap_"):
        return N_FLOWS_BOOTSTRAP
    if source.startswith("resample_"):
        return N_FLOWS_RESAMPLE
    if source.startswith("realization_"):
        return N_FLOWS_REALIZATION
    return N_FLOWS


def get_samples_for_source(source):
    """The points a source's flows are evaluated at: the fixed set, or the source's own draw."""
    return SAMPLES_FILE or f"outputs/{source}/data/df_samples{SUFFIX}_n{get_n_flows_for_source(source)}.h5"


def get_source_params_df(wildcards):
    return ancient(f"outputs/__options/__{PARAMS_STEM}_df.json")


def get_source_params_flow_sampling(wildcards):
    return ancient(f"outputs/__options/__{PARAMS_STEM}_flow_sampling.json")


def get_source_params_phi(wildcards):
    if wildcards.source.startswith("x0v0_"):
        idx = wildcards.source.split("_")[1]
        return f"outputs/x0v0_{idx}/options.json"
    return ancient(f"outputs/__options/__{PARAMS_STEM}_Phi.json")


def get_source_params_phi_analytic(wildcards):
    if wildcards.source.startswith("x0v0_"):
        idx = wildcards.source.split("_")[1]
        return f"outputs/x0v0_{idx}/options_analytic.json"
    return ancient(f"outputs/__options/__{PARAMS_ANALYTIC_STEM}_Phi.json")


def get_gradients_for_potential(wildcards):
    """x0v0 members reuse the bestfit gradients -- they never retrain flows. `gradients_file` names a parent's."""
    if GRADIENTS_FILE:
        return GRADIENTS_FILE
    if wildcards.source.startswith("x0v0_"):
        return f"outputs/bestfit/data/df_gradients{SUFFIX}_n{N_FLOWS}.h5"
    n_flows = get_n_flows_for_source(wildcards.source)
    return f"outputs/{wildcards.source}/data/df_gradients{SUFFIX}_n{n_flows}.h5"


# =============================================================================
# TARGET ASSEMBLY
# =============================================================================

def get_all_flow_targets():
    if POPULATIONS:
        return []           # a mixture's flows are its populations' (POPULATIONS)
    targets = expand(
        "outputs/bestfit/models/df/flow{suffix}_{seed}", suffix=SUFFIX, seed=FLOW_SEEDS
    )
    if ENABLE_BOOTSTRAP:
        targets += expand(
            "outputs/bootstrap_{bi}/models/df/flow{suffix}_{seed}",
            bi=BOOTSTRAP_INDICES, suffix=SUFFIX, seed=FLOW_SEEDS_BOOTSTRAP,
        )
    if ENABLE_RESAMPLE:
        targets += expand(
            "outputs/resample_{ri}/models/df/flow{suffix}_{seed}",
            ri=RESAMPLE_INDICES, suffix=SUFFIX, seed=FLOW_SEEDS_RESAMPLE,
        )
    if ENABLE_REALIZATION:
        targets += expand(
            "outputs/realization_{ri}/models/df/flow{suffix}_{seed}",
            ri=REALIZATION_INDICES, suffix=SUFFIX, seed=FLOW_SEEDS_REALIZATION,
        )
    return targets


def get_n_only_targets(sources=None):
    """The n-only fits of `sources` (default: bestfit and every realization). None without a force file."""
    if sources is None:
        sources = ["bestfit"] + [f"realization_{i}" for i in REALIZATION_INDICES]
    return [f"outputs/{src}/models/n_only{SUFFIX}_n{get_n_flows_for_source(src)}/n_{s}"
            for src in sources for s in N_ONLY_SEEDS]


def _potential_targets(prefix, indices, n_flows, seeds, kind):
    """Potential targets for one source family, for both NN and analytic potentials."""
    out = []
    for phi in (["Phi", "Phi_analytic"] if TRAIN_ANALYTIC else ["Phi"]):
        if indices is None:
            out += expand(
                f"outputs/{prefix}/models/{phi}{{suffix}}_n{{n_flows}}/Phi_{{seed}}",
                suffix=SUFFIX, n_flows=n_flows, seed=seeds,
            )
        else:
            out += expand(
                f"outputs/{prefix}_{{idx}}/models/{phi}{{suffix}}_n{{n_flows}}/Phi_{{seed}}",
                idx=indices, suffix=SUFFIX, n_flows=n_flows, seed=seeds,
            )
    return out


def get_all_targets():
    # n_potentials == 0 degrades cleanly to a flows-only run.
    if N_POTENTIALS == 0:
        return get_all_flow_targets() + get_plot_suite_targets(stages=("df",))

    targets = _potential_targets("bestfit", None, N_FLOWS, POTENTIAL_SEEDS, "bestfit")

    if ENABLE_BOOTSTRAP:
        targets += _potential_targets(
            "bootstrap", BOOTSTRAP_INDICES, N_FLOWS_BOOTSTRAP, POTENTIAL_SEEDS_BOOTSTRAP, "bootstrap"
        )
    if ENABLE_RESAMPLE:
        targets += _potential_targets(
            "resample", RESAMPLE_INDICES, N_FLOWS_RESAMPLE, POTENTIAL_SEEDS_RESAMPLE, "resample"
        )
    if ENABLE_REALIZATION:
        targets += _potential_targets(
            "realization", REALIZATION_INDICES, N_FLOWS_REALIZATION, POTENTIAL_SEEDS_REALIZATION, "realization"
        )
    targets += get_n_only_targets()
    if ENABLE_X0V0:
        # One potential per x0v0 member -- the perturbation is the variable, not the seed.
        targets += _potential_targets("x0v0", X0V0_INDICES, N_FLOWS, [0], "x0v0")

    return targets + get_plot_suite_targets()


def plot_source_paths(source):
    from deeppot.diagnostics import source_paths
    return source_paths(config, source)


def plot_gradient_dependencies(source):
    from deeppot.diagnostics import gradient_dependencies
    return gradient_dependencies(plot_source_paths(source)["combined"])


def plot_members(source, stage):
    from deeppot.diagnostics import select_members
    spec = plot_source_paths(source)
    key = "flow_members" if stage == "df" else "potential_members"
    return select_members(config.get("plots", {}).get(key, "all"),
                          spec["n_flows" if stage == "df" else "n_potentials"])


PLOT_OUTPUT_ROOT = config.get("plots", {}).get("output_dir", "outputs/{source}/plots")


def plot_saved_samples(source):
    """The master sample, for the DF figures: not required (a run may have deleted it), but listed when it is there
    or when this invocation makes it, i.e. while the gradients are still to come. Listing it only when it already
    exists changed the set of inputs between a call that made it and the next, and Snakemake reruns a job whose
    inputs changed: the DF stage then failed, as it refuses to overwrite its figures."""
    samples = plot_source_paths(source)["samples"]
    pending = not all(Path(p).is_file() for p in plot_gradient_dependencies(source))
    return [samples] if pending or Path(samples).is_file() else []


def plot_draw_inputs(source):
    """The draw the projection figures read: its file when the `projections_*` suites run for `source`."""
    from deeppot.diagnostics import wants_projections
    return [plot_source_paths(source)["plot_samples"]] if wants_projections(config, source) else []


def get_plot_suite_targets(sources=None, stages=("df", "potential")):
    if not ENABLE_PLOT_SUITES:
        return []
    if sources is None:
        sources = (["bestfit"] + [f"bootstrap_{i}" for i in BOOTSTRAP_INDICES]
                   + [f"resample_{i}" for i in RESAMPLE_INDICES]
                   + [f"realization_{i}" for i in REALIZATION_INDICES]
                   + [f"x0v0_{i}" for i in X0V0_INDICES])
    result = []
    for source in sources:
        spec = plot_source_paths(source)
        for stage in stages:
            if stage == "df" and source.startswith("x0v0_"):
                continue
            if stage == "potential" and spec["n_potentials"] == 0:
                continue
            result.append(PLOT_OUTPUT_ROOT.format(source=source) + f"/{stage}/metadata.json")
    return result
