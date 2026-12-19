"""Hyperparameter search for the two components of the compound flow f(x, v) = n(x) p(v | x).

One optuna study per component. A trial trains ONE component; the best spatial and the
best velocity trial are stitched afterwards into one `ConditionalPhaseSpaceFlow`. The two
are trained independently and log f = log n(x) + log p(v | x), so the best of each is the
best pair.

    python -m deeppot.flow_search show   --search S --options O
    python -m deeppot.flow_search launch --data D --options O --search S --study-dir studies/site_a
    python -m deeppot.flow_search launch ... --study-dir studies/site_b2 --warm-start studies/site_b
    python -m deeppot.flow_search trial  --component velocity --data D --options O --search S --study-dir ...
    python -m deeppot.flow_search report --study-dirs studies/site_a studies/site_b
    python -m deeppot.flow_search stitch --study-dirs studies/site_a studies/site_b [--within 0.002]
    python -m deeppot.flow_search seed   --source studies/site_b --study-dir studies/site_a --data D --search S
    python -m deeppot.flow_search pick   --study-dirs studies/site_a --component spatial --options O [--out O2]
    python -m deeppot.flow_search score  --study-dirs studies/site_a --data D --tied --rows 65536
    python -m deeppot.flow_search pick   ... --component velocity --select cbe_ref --reference-potential P
    python -m deeppot.flow_search combine --spatial A.json --velocity B.json --out O.json

`combine` joins two `pick --out` files, each picked from its own study, so two nodes can search one
component each and never open the other's sqlite study (which breaks across nodes on a shared disk).

`launch` runs on one node: one worker per visible GPU, one trial per GPU at a time, each
trial a fresh process (JAX memory). It runs until the job ends, `--max-trials` (per worker) or
`--total-trials` (per study, the count of scored, running and queued trials, read before each
start). A total lets a search stopped by hand be relaunched on more GPUs and still end where it
would have; workers that check at the same moment can each start one trial past it.

WARM START. A new study queues the base configuration (options.json) as its first trial.
With `launch --warm-start studies/site_b` it queues instead the `--warm-top` best trials of
that study, to train anew here: the way to carry a search across a flow arch_version, whose
old scores belong to another architecture and so must not be copied in (`seed` copies), or
across a rebuilt dataset, whose old scores were taken on other rows. Each queued trial
records `warm_start_from` and its old score, `warm_start_value`, which is then on the other
data; every score in the new study is still its own. A study
at a new version needs a new directory, and a new site name keeps its trial ids and stitch
names apart from the old ones (site_b2 next to site_b).

A study directory holds the studies of one filesystem; its name is the SITE, a label of
your choice for the machines that share that filesystem:

    <site>/<component>/study.db                 the sqlite optuna study
    <site>/<component>/trials/<n>/options.json  full options of trial n
    <site>/<component>/trials/<n>/flow/         checkpoints (+ train_state_*.npz while training)
    <site>/<component>/trials/<n>/trial.json    everything recorded about the trial
    <site>/<component>/trials/<n>/nll_eval.npz  per-star log p and weight on the evaluation rows
    <site>/<component>/trials/<n>/score_eval.npz  per-star ln p and its gradient (velocity trials)
    <site>/logs/                                one log per worker

RESUME. A trial saves its training state every `state_every_minutes`. A job that hits its
time limit leaves its trial RUNNING, and the trial's heartbeat stops. The next trial that
any worker starts marks it failed (after `grace_period`), and optuna's retry callback
queues a copy with the same parameters. Queued trials are served first. The copy finds
the dead trial's directory through the retry history and continues from the saved state.
Ctrl-C does the same: a trial exits at once and stays RUNNING (optuna would mark it FAIL,
which is never retried), and the launch starts no other trial and exits non-zero.
Every sweep for dead trials runs under `claim_lock`. Unlocked, workers that swept at the same
moment each failed the same dead trial and each queued a copy, which then trained together in
one directory. A copy that starts while
an earlier trial of its root is running, or one has finished, is dropped (`duplicate_of`).
Jobs never talk to each other; they share only the study file and the trial directories.

OBJECTIVE. Weighted NLL of the component on a fixed evaluation set: the first `eval_frac`
of the rows, which lie inside the trainer's validation split (`utils.split_data` takes the
first rows). Every trial sees the same rows, so `paired_delta` gives the error of a
difference between two trials. With `max_distance_kpc`, only the evaluation rows within
that distance of the origin are scored (`eval_selection`); training uses every row.

SCORE QUALITY is recorded, not optimised: a velocity trial also saves ln p and its gradient
at the first `score_eval.rows` of its scored evaluation rows (`score_eval.npz`). NLL cannot
see score errors; the CBE residual of those gradients under a fixed reference potential
can (`deeppot.score_quality`). With `score_eval.reference_potential` the trial records it
as `cbe_ref` (and `cbe_rel`, the same over the size of the force term, which a smaller score
does not lower); else `report`/`stitch --reference-potential P` compute them from the saved
gradients, and `stitch --select cbe_rel --nll-within X` picks on one inside an NLL band.
`score` fills in `score_eval.npz` for trials that finished without one (`--tied`: those tied
on NLL within one paired SE), and `pick --select cbe_ref` takes the lowest mean |R| among them.
`stitch --paired-se --tied` stitches each of them with the spatial pick, the ensemble whose
combined gradients fit a reference potential that favours none of the candidates.
`score_eval: {"rows": 0}` in the search file turns it off.

TIME is recorded, not optimised: training seconds over all jobs, compile, median epoch,
the log-prob rate of the evaluation, device, host and job. A trial whose projected
training time exceeds the component's `timeout` stops, scores inf, and keeps its projection.

BROKEN FLOWS score inf too, early. Training stops when the loss diverges (outcome
`diverged`; DIVERGENCE_FACTOR). The evaluation caps each ODE solve (`utils.two_pass_logp`) and
stops once more than `max_slow_frac` of the stars need more steps than the E-step allows,
or when a star needs more than `utils.FULL_MAX_STEPS` (outcome `ode_stall`). An unscored FAIL
would be worse than inf: the sampler ignores it and proposes its like again.

Search-space JSON, per component: `max_params` (cap on 2 width^2 depth), `timeout`
({"hours", "minutes"}) and `params`, each {"type": "int"|"float"|"categorical", "low",
"high", ["log"], ["step"] | "choices"}. Top level: `nll` (eval_frac, batch_size,
max_slow_frac, max_distance_kpc) and `study` (heartbeat_interval, grace_period, max_retry,
state_every_minutes).

THE POTENTIAL. A third component, `potential`, searches the `Phi` block of the options on
a gradient file (`flow_sampling`'s combined output: eta and dlnp_deta) instead of a
catalogue: `launch --components potential --data <gradients>`. A trial is one
`fit_all.train_potential` (conditional path, dlnp_deta only) followed by the score, the
mean |R| of the CBE residual (`potential.cbe_residual`) on the first `eval_frac` of the
rows after a fixed permutation (`perm_seed` in the component's spec), computed after
training and so independent of the trial's `alpha` and penalties. With `truth_grid` in
the spec (a path relative to the search file; q, phi, acc, rho at random points) every
trial also records its errors against it, and the report plots objective against truth
error. No resume mid-fit, no stitch: the best trial's options.json is used as it is.

THE N-ONLY FIT. A fourth component, `n_only`, is the potential's search with the force
known: the spec's `force` (a path relative to the search file; q and acc at the gradient
file's rows, e.g. a mock's true force) replaces Phi, and only ln n (and any trainable frame
parameter) is fitted (`potential.get_phi_loss`). Its score is the mean |R| with that force:
on a mock, the gradient error that no n removes. The searchable names are the Phi block's,
of which the n network's (`n_width`, `n_depth`), `n_epochs_selfn`, the l2 and learning rate
matter; `n_epochs_noselfn` and Phi's own are ignored.
"""
import argparse
import copy
import fcntl
import itertools
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

# Where each searchable name lives inside a component's options block.
PATHS = {
    "n_epochs": ("n_epochs",), "batch_size": ("batch_size",),
    "init": ("lr_opts", "init"), "warmup_epochs": ("lr_opts", "warmup_epochs"),
    "kinetic_reg": ("loss_opts", "kinetic_reg"), "jacobian_reg": ("loss_opts", "jacobian_reg"),
    "sb_constant": ("loss_opts", "sb_constant"),
    "width": ("vector_field_opts", "width"), "depth": ("vector_field_opts", "depth"),
    "time_embedding_dim": ("vector_field_opts", "time_embedding_dim"),
    "sh_max_l": ("vector_field_opts", "sh_max_l"),
    "pos_embedding_dim": ("vector_field_opts", "pos_embedding_dim"),
    "pos_max_freq": ("vector_field_opts", "pos_max_freq"),
    "film_width": ("vector_field_opts", "film_width"), "film_depth": ("vector_field_opts", "film_depth"),
    "time_scheduler_param": ("time_scheduler_param",),
    # The potential component: paths inside the "Phi" block. init, warmup_epochs and
    # batch_size above sit at the same relative paths there and are shared.
    "phi_type": ("potential_nn_opts", "type"), "phi_width": ("potential_nn_opts", "width"),
    "phi_depth": ("potential_nn_opts", "depth"),
    "n_width": ("selection_function_opts", "width"), "n_depth": ("selection_function_opts", "depth"),
    "alpha": ("loss_opts", "alpha"), "beta": ("loss_opts", "beta"), "lambda_": ("loss_opts", "lambda_"),
    "l2_potential": ("loss_opts", "l2_potential"), "l2_selection_function": ("loss_opts", "l2_selection_function"),
    "lambda_selection_function": ("loss_opts", "lambda_selection_function"),
    "n_epochs_noselfn": ("n_epochs_noselfn",), "n_epochs_selfn": ("n_epochs_selfn",),
}
FLOW_COMPONENTS = ("spatial", "velocity")
# `potential` and `n_only` search the Phi block on a gradient file: potential_trial below. No stitch.
FIT_COMPONENTS = ("potential", "n_only")
COMPONENTS = FLOW_COMPONENTS + FIT_COMPONENTS
BLOCK = {"spatial": "spatial_flow_opts", "velocity": "conditional_velocity_flow_opts", "potential": "Phi",
         "n_only": "Phi"}
WHICH = {"spatial": "spatial", "velocity": "conditional_velocity"}
PREFIX = {"spatial": "flow_pos_only", "velocity": "flow", "potential": "potential",
          "n_only": "potential"}                                                    # checkpoint names, see fit_all
OBJECTIVE = {"spatial": "NLL", "velocity": "NLL", "potential": "mean |R|", "n_only": "mean |R|"}  # what `value` is
STUDY_DEFAULTS = {"heartbeat_interval": 60, "grace_period": 600, "max_retry": 3, "state_every_minutes": 15.0}
NLL_DEFAULTS = {"eval_frac": 0.10, "batch_size": 8192, "max_slow_frac": 1e-3, "max_distance_kpc": None}
# A trial stops training when its loss diverges: not finite, or the validation loss above
# this factor times its lowest so far (flow_matching_conditional.train_flow_matching_model).
DIVERGENCE_FACTOR = 10.0


# ----------------------------------------------------------------------------------------
# Search space
# ----------------------------------------------------------------------------------------
def timeout_hours(spec, override=None):
    """Per-trial limit on projected training time, in hours; None means no limit."""
    if override is not None:
        return override
    t = spec.get("timeout")
    if t is None:
        return None
    return t.get("hours", 0) + t.get("minutes", 0) / 60.0


def suggest(trial, name, spec):
    kind = spec["type"]
    if kind == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False), step=spec.get("step", 1))
    if kind == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"unknown parameter type {kind!r} for {name}")


def _block(options, component):
    """The options block a component's searchable names live in."""
    return options["Phi"] if component in FIT_COMPONENTS else options["df"][BLOCK[component]]


def estimate_params(options, component):
    """2 width^2 depth of the component's main network, before it is built."""
    b = _block(options, component)
    net = {"potential": b.get("potential_nn_opts"), "n_only": b.get("selection_function_opts")}.get(
        component, b.get("vector_field_opts"))
    return int(2 * net["width"] ** 2 * net["depth"])


def apply(options, component, values):
    """Write searched values into the component's block of `options` (in place)."""
    block = _block(options, component)
    for name, v in values.items():
        d = block
        for key in PATHS[name][:-1]:
            d = d[key]
        d[PATHS[name][-1]] = v
    return options


def base_value(options, component, name):
    """Value of a searchable name in `options`. The scheduler power falls back to the df level."""
    d = _block(options, component)
    for key in PATHS[name]:
        if not isinstance(d, dict) or key not in d:
            return options["df"].get(name) if name == "time_scheduler_param" else None
        d = d[key]
    return d


def into_range(v, sp):
    """`v` clipped into the range of the parameter spec `sp` and snapped to its step; None
    for a categorical value that is not among the choices."""
    if sp["type"] == "categorical":
        return v if v in sp["choices"] else None
    v = min(max(v, sp["low"]), sp["high"])
    if sp["type"] == "int":
        step = sp.get("step", 1)
        v = min(int(sp["low"] + round((v - sp["low"]) / step) * step), sp["high"])
    return v


def base_values(options, component, params):
    """Base values of all searched names, moved into their ranges. None if one cannot be.

    Used to queue the base configuration as the first trial of a study: a baseline, and a
    timing reference.
    """
    out = {}
    for name, sp in params.items():
        v = base_value(options, component, name)
        v = None if v is None else into_range(v, sp)
        if v is None:
            return None
        out[name] = v
    return out


def warm_start_trials(source_dir, component, params, top):
    """The `top` best finished trials of another study, as (params, user_attrs) to queue.

    For a study that cannot take the other's trials as they are, one at another flow
    arch_version: the trials are queued anew and trained here, so every score in the study
    is its own, and each one's score at its old version is kept beside it. Values are moved
    into this study's ranges; a parameter the other study did not search is left to the
    sampler. Also returns the other study's data fingerprint and flow arch_version.
    """
    import optuna
    from optuna.trial import TrialState
    _quiet_optuna()
    db = Path(source_dir) / component / "study.db"
    if not db.exists():   # sqlite would create an empty one
        sys.exit(f"--warm-start: no study at {db}")
    source = optuna.load_study(study_name=component, storage=f"sqlite:///{db}")
    done = sorted((t for t in source.trials if t.state == TrialState.COMPLETE and t.value is not None
                   and np.isfinite(t.value)), key=lambda t: t.value)[:top]
    out = []
    for t in done:
        values = {name: into_range(t.params[name], sp) for name, sp in params.items() if name in t.params}
        root = t.user_attrs.get("root_trial", t.number)
        out.append(({k: v for k, v in values.items() if v is not None},
                    {"warm_start_from": f"{Path(source_dir).name}-{component[0]}{root}",
                     "warm_start_value": t.value}))
    had_trials = bool(source.trials)
    version = source.user_attrs.get("flow_arch_version", 1 if had_trials else None)
    return out, source.user_attrs.get("data_fingerprint"), version


# ----------------------------------------------------------------------------------------
# Studies and trials
# ----------------------------------------------------------------------------------------
def _quiet_optuna():
    import optuna
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


def open_study(study_dir, component, data_fname, study_cfg):
    """Create or resume the study of one component (sqlite, heartbeat, retries, fingerprint)."""
    import optuna
    from deeppot import optuna_utils
    _quiet_optuna()
    comp_dir = Path(study_dir) / component
    comp_dir.mkdir(parents=True, exist_ok=True)
    return optuna_utils.make_study(
        component, data_fname=data_fname, storage_path=comp_dir / "study.db",
        heartbeat_interval=study_cfg["heartbeat_interval"], grace_period=study_cfg["grace_period"],
        max_retry=study_cfg["max_retry"],
        sampler=optuna.samplers.TPESampler(multivariate=True, constant_liar=True))


def study_arch_version(study, requested=None):
    """The flow arch_version every trial of `study` is trained at.

    A study records it in its user attrs when it is created. One that has trials but no
    record predates versions, so its trials are version 1, and it stays there so that its
    trials remain comparable. `requested` (options.json `df.flow_arch_version`) is used
    only for a new study, and must agree with a recorded one.
    """
    from deeppot.flow_ot_flow_matching_conditional import choose_arch_version
    # Trials are read before the attrs: a study whose first trial appears between the two
    # reads already holds the attr, which the first worker sets before it adds a trial.
    had_trials = bool(study.get_trials(deepcopy=False))
    saved = study.user_attrs.get("flow_arch_version", 1 if had_trials else None)
    version = choose_arch_version(saved, requested, f"study {study.study_name}")
    if saved is None:
        study.set_user_attr("flow_arch_version", version)
    return version


def load_search(path):
    from deeppot.score_quality import DEFAULTS as SCORE_DEFAULTS
    search = json.loads(Path(path).read_text())
    return (search, {**STUDY_DEFAULTS, **search.get("study", {})}, {**NLL_DEFAULTS, **search.get("nll", {})},
            {**SCORE_DEFAULTS, **search.get("score_eval", {})})


def environment():
    """Where a trial runs. The device kind matters: times from different GPUs differ."""
    import jax
    d = jax.devices()[0]
    return dict(device_kind=d.device_kind, platform=d.platform, host=socket.gethostname(),
                cluster=os.environ.get("SLURM_CLUSTER_NAME", "local"),
                slurm_job_id=os.environ.get("SLURM_JOB_ID"), worker_log=os.environ.get("DPOT_WORKER_LOG"))


def timing(info):
    """Summary of the trainer's run_info. The first epoch of each process holds a compile."""
    t = list(info.get("epoch_seconds", []))
    starts = set(info.get("segment_starts", []))
    steady = [x for i, x in enumerate(t) if i not in starts]
    median = float(np.median(steady)) if steady else None
    keys = ("stop_reason", "epochs_done", "n_epochs", "steps_per_epoch", "n_train", "batch_size",
            "train_seconds", "segments", "projected_seconds")
    return {**{k: info.get(k) for k in keys}, "median_epoch_seconds": median,
            "compile_seconds": (t[0] - median) if (t and median is not None) else None,
            "epoch_seconds": t}


def eval_rows(n, eval_frac, validation_frac):
    """Number of NLL evaluation rows: the first `eval_frac` of `n`, inside the validation split.

    The split holds the first int(n * validation_frac) rows (`utils.split_data`). The count
    is capped there, so eval_frac == validation_frac is the whole split for every n.
    """
    if eval_frac > validation_frac:
        raise ValueError(f"eval_frac {eval_frac} exceeds validation_frac {validation_frac}: "
                         "the NLL evaluation rows must lie inside the validation split")
    return min(int(round(eval_frac * n)), int(n * validation_frac))


def eval_selection(eta, max_distance_kpc=None):
    """Which evaluation rows are scored: all of them, or those with |position| below
    `max_distance_kpc`.

    In a noised sample the measured positions of the noisiest stars lie far beyond the
    population. No flow the EM uses is evaluated there, but a slow ODE solve at such a
    point would still throw out the trial. So a search on such data can score only the
    rows inside the population's extent.
    """
    if max_distance_kpc is None:
        return np.ones(len(eta), dtype=bool)
    return np.linalg.norm(np.asarray(eta, dtype=np.float64)[:, :3], axis=1) < float(max_distance_kpc)


def component_nll(flow, data, component, n_rows, batch_size, max_slow_frac=NLL_DEFAULTS["max_slow_frac"]):
    """Weighted mean -log p of one component on the first `n_rows` rows.

    Fixed batches, so every trial solves its ODEs on the same batches (`utils.two_pass_logp`
    says how the step caps work). The evaluation stops early when more than
    `max_slow_frac` of the rows need more ODE steps than the E-step allows: the fraction
    at which the E-step itself gives up (`max_fail_frac`). Returns a dict: `nll` (NaN if
    a row stalled or the evaluation stopped early), `logp` and `weights` (float32, logp
    NaN at stalled or unevaluated rows), `nll_finite` (over the rows with a value),
    `n_slow`, `n_stalled`, `rows_done`, `aborted`, and `rate` in points/s.

    For a flow conditioned on θ, `data["theta"]` holds it; each row is then (eta, θ) and
    the components are -ln n(x | θ) and -ln p(v | x, θ).
    """
    import equinox as eqx
    from deeppot.flow_vector_fields import with_solver_limits
    from deeppot.utils import two_pass_logp
    d = getattr(flow, "theta_dim", 0)

    def theta(x):
        return x[..., 6:] if d else None

    if component == "spatial":
        fn = eqx.filter_jit(lambda m, x: m.log_prob_position(x[..., :3], theta(x)))
    else:
        fn = eqx.filter_jit(lambda m, x: m.log_prob_velocity_given_position(x[..., :6], theta(x)))
    capped = {}

    def evaluate(cap, xb):
        if cap not in capped:
            capped[cap] = with_solver_limits(flow, cap, throw=False)
        return fn(capped[cap], xb)

    eta, w = data["eta"][:n_rows], np.asarray(data["weights"][:n_rows], np.float64)
    if d:
        eta = np.concatenate([eta, data["theta"][:n_rows]], axis=1)
    logp, n_slow, rate, n_done = two_pass_logp(evaluate, eta, batch_size, max_slow=int(max_slow_frac * n_rows))
    ok = np.isfinite(logp)
    nll_finite = -float(np.sum(w[ok] * logp[ok]) / np.sum(w[ok])) if ok.any() else float("nan")
    return dict(nll=nll_finite if ok.all() else float("nan"), nll_finite=nll_finite,
                logp=logp.astype(np.float32), weights=w.astype(np.float32),
                n_slow=int(n_slow), n_stalled=int((~ok[:n_done]).sum()) if n_done == n_rows else None,
                rows_done=int(n_done), aborted=n_done < n_rows, rate=rate)


def _finish(trial, tdir, rec, outcome, value):
    """Record the trial (user attrs and trial.json) and drop its resume state."""
    rec.update(outcome=outcome, value=float(value) if np.isfinite(value) else None,
               finished_at=datetime.now().isoformat(timespec="seconds"))
    for k, v in rec.items():
        if k not in ("epoch_seconds",):
            trial.set_user_attr(k, v)
    (tdir / "trial.json").write_text(json.dumps(rec, indent=2) + "\n")
    # The resume state is only needed while the trial trains. The final model sits beside it.
    for f in (tdir / "flow").glob("train_state_*.npz"):
        f.unlink()
    print(f"trial {trial.number} (dir {tdir.name}): {outcome}, value {value}", flush=True)
    return float(value)


def score_record(flow, subset, tdir, score_cfg):
    """ln p and its gradient of a trained velocity flow on the first `score_cfg["rows"]` of
    the scored evaluation rows: writes `score_eval.npz` and returns the attrs to record
    (`cbe_ref`, `cbe_rel` with a `reference_potential`, `fisher_v` with `hessian`)."""
    from deeppot import fit_all, score_quality
    ref = score_cfg.get("reference_potential")
    res = score_quality.evaluate_flow(flow, subset, int(score_cfg["rows"]), batch_size=int(score_cfg["batch_size"]),
                                      window_kpc=score_cfg.get("window_kpc"), hessian=bool(score_cfg.get("hessian")),
                                      reference=fit_all.load_potential(ref) if ref else None)
    score_quality.save(tdir / "score_eval.npz", res, rows_fingerprint=score_quality.rows_fingerprint(res["eta"]),
                       reference=str(Path(ref).resolve()) if ref else None)
    rec = dict(score_eval_rows=res["n_rows"], score_eval_slow=res["n_slow"], score_eval_seconds=res["seconds"])
    for k in ("cbe_ref", "cbe_ref_se", "cbe_rel", "fisher_v", "fisher_v_se"):
        if res.get(k) is not None:
            rec[k] = res[k]
    return rec


def _load_score(row):
    f = Path(row["dir"]) / "score_eval.npz"
    if not f.exists():
        return None
    from deeppot import score_quality
    return score_quality.load(f)


def attach_cbe(rows, reference_dir, mask_file=None):
    """Set `cbe_ref`, `cbe_ref_se`, `cbe_rel` and the per-star `_absR` on every velocity row with a
    `score_eval.npz`, from its saved gradients under the potential in `reference_dir`, at the
    stars inside that potential's training mask `mask_file` when given."""
    from deeppot import fit_all, score_quality
    model = fit_all.load_potential(reference_dir)
    n = 0
    for r in rows:
        if r["component"] != "velocity" or r["state"] != "COMPLETE":
            continue
        sc = _load_score(r)
        if sc is None:
            continue
        th = sc.get("theta")
        absR = np.abs(score_quality.residuals(model, sc["eta"], sc["s"], theta=th, mask_file=mask_file))
        r["cbe_ref"], r["cbe_ref_se"] = score_quality.ratio_mean(absR, sc["weights"])
        r["cbe_rel"] = score_quality.cbe_rel(absR, score_quality.force_term(model, sc["eta"], sc["s"], theta=th,
                                                                            mask_file=mask_file),
                                             np.asarray(sc["weights"], np.float64))
        r["_absR"], r["_score_fp"], r["_score_w"] = absR, sc.get("rows_fingerprint"), sc["weights"]
        n += 1
    print(f"CBE residual under {reference_dir}" + (f" inside {mask_file}" if mask_file else "")
          + f": {n} velocity trials with saved gradients")


def potential_score(model, df, n_eval, batch_size):
    """Mean |R| of the CBE residual on the first `n_eval` rows: the potential's objective.

    Independent of the trial's loss settings (`alpha`, the penalties), unlike the
    trainer's own validation loss, so trials compare. Returns (score, |R| per row).
    With `df["force"]` (an n-only fit) the residual takes that force in place of Phi.
    """
    from deeppot import potential as potential_mod
    eta, g = df["eta"][:n_eval], df["dlnp_deta"][:n_eval]
    th = df["theta"][:n_eval] if "theta" in df else None
    a = df["force"][:n_eval] if "force" in df else None
    r = np.abs(potential_mod.cbe_residual(model, eta[:, :3], eta[:, 3:], g[:, :3], g[:, 3:], batch_size,
                                          theta=th, force=a))
    if "core" in df:    # a fit with a buffer is scored in its core volume
        r = r[df["core"][:n_eval] > 0]
    return float(np.mean(r)), r


def truth_record(model, truth_grid):
    """The potential's errors against a truth file holding q, phi, acc and rho at random
    points, in the units of `utils.get_phi_values` (`potential_benchmarking.truth_errors`)."""
    import h5py
    from deeppot import potential_benchmarking, utils
    with h5py.File(truth_grid, "r") as f:
        q = f["q"][:].astype(np.float32)
        t = {k: f[k][:].astype(np.float64) for k in ("phi", "acc", "rho")}
    phi, acc, rho = utils.get_phi_values(model, q, disable_tqdm=True)
    return potential_benchmarking.truth_errors(phi, acc, rho, t["phi"], t["acc"], t["rho"])


def potential_trial(trial, tdir, rec, options, args, spec, nll_cfg, limit):
    """Train one potential on the gradient file `args.data` and score it.

    The trial directory gets `potential/` (the model), `nll_eval.npz` with logp = -|R|
    per scored row, so the report's paired differences work unchanged, and `trial.json`.
    With `mask_file` in the spec, the rows outside that mask are dropped first, as the
    workflow's potential fit drops them. The rows are permuted once with `perm_seed` (the
    file's velocity blocks are ordered by flow member) and the trainer takes the first `validation_frac` of them as
    validation; the first `eval_frac` are scored. With `truth_grid` in the search space
    (a path relative to the search file), the trial also records its errors against it.
    An `n_only` trial reads the force at the file's rows from the spec's `force` (a path
    relative to the search file, see `fit_all.read_force`), fits ln n alone, and is scored
    with that force.
    """
    from deeppot import fit_all, utils
    df = utils.load_flow_samples(args.data)
    if args.component == "n_only":
        df["force"] = fit_all.read_force(Path(args.search).parent / spec["force"], df["eta"])
    # The production fit's filters, in its order and before the permutation, so every trial trains
    # and scores on the same rows as the final fit: its mask (the spec's `mask_file`, a path relative
    # to the search file; the workflow's `potential_mask_file`, else `mask_file`), then the non-finite
    # rows, one of which would make the loss NaN.
    if spec.get("mask_file"):
        mask_file = Path(args.search).parent / spec["mask_file"]
        inside = utils.get_mask_eta(df["eta"], str(mask_file))[0]
        df = {k: v[inside] for k, v in df.items()}
        rec.update(mask_file=str(mask_file), rows_inside_mask=int(inside.sum()), rows_outside_mask=int((~inside).sum()))
    # `core_mask_file` (a mask inside `mask_file`; the workflow's `potential_core_mask_file`): the trial trains
    # on every row, fits the frame on the rows inside it and is scored on them (potential.get_phi_loss, `core`).
    if spec.get("core_mask_file"):
        core_file = Path(args.search).parent / spec["core_mask_file"]
        df["core"] = fit_all.core_column(df["eta"], str(core_file))
        rec.update(core_mask_file=str(core_file), rows_inside_core=int(df["core"].sum()))
    df = utils.drop_nonfinite_rows(df, fit_all.MAX_NONFINITE_DF_FRAC, what="DF points")
    perm = np.random.default_rng(int(spec.get("perm_seed", 0))).permutation(len(df["eta"]))
    df = {k: v[perm] for k, v in df.items()}
    phi_opts = copy.deepcopy(options["Phi"])
    n_eval = eval_rows(len(df["eta"]), nll_cfg["eval_frac"], phi_opts.get("validation_frac", 0.25))
    t0 = time.perf_counter()
    try:
        model, history = fit_all.train_potential(df, str(tdir / "potential"), **phi_opts, ignore_nobs=True,
                                                 no_data_shuffling=True, timeout_hours=limit,
                                                 theta_names=utils.theta_names_in(args.data))
    except Exception as e:
        traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:1000]
        return _finish(trial, tdir, rec, "failed", np.inf)
    rec["train_seconds"] = time.perf_counter() - t0
    rec["n_epochs"] = int((0 if "force" in df else phi_opts.get("n_epochs_noselfn", 0))
                          + phi_opts.get("n_epochs_selfn", 0))
    rec["median_epoch_seconds"] = rec["train_seconds"] / max(rec["n_epochs"], 1)
    rec["n_params"] = int(model.count_parameters())
    rec["omega"] = float(model.frameshift_model.omega)
    if history is None:
        rec["stop_reason"] = "timeout"
        return _finish(trial, tdir, rec, "timeout", np.inf)
    rec["final_val_loss"] = float(history["val"][-1])
    t0 = time.perf_counter()
    try:
        score, r = potential_score(model, df, n_eval, nll_cfg["batch_size"])
    except Exception as e:
        traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:1000]
        return _finish(trial, tdir, rec, "eval_failed", np.inf)
    seconds = time.perf_counter() - t0
    scored = df["core"][:n_eval] > 0 if "core" in df else np.ones(n_eval, dtype=bool)
    np.savez(tdir / "nll_eval.npz", logp=-r, weights=np.ones(len(r)), rows=np.array([0, n_eval]), scored=scored)
    rec.update(nll=score, nll_finite=float(np.mean(r[np.isfinite(r)])) if np.isfinite(r).any() else np.inf,
               nll_eval_rows=n_eval, nll_eval_rows_scored=int(scored.sum()), nll_eval_seconds=seconds,
               logp_points_per_second=n_eval / seconds, objective=OBJECTIVE[args.component])
    if spec.get("truth_grid") and args.component == "potential":
        path = Path(args.search).parent / spec["truth_grid"]
        rec["truth"] = truth_record(model, path)
        rec["truth_grid"] = str(path)
        print(f"against the truth: {rec['truth']}", flush=True)
    if not np.isfinite(score):
        return _finish(trial, tdir, rec, "diverged", np.inf)
    return _finish(trial, tdir, rec, "ok", score)


def cmd_trial(args):
    import optuna
    import deeppot
    from deeppot import fit_all, utils

    search, study_cfg, nll_cfg, score_cfg = load_search(args.search)
    spec = search[args.component]
    limit = timeout_hours(spec, args.timeout_hours)
    base = json.loads(Path(args.options).read_text())
    base.pop("stitch_provenance", None)
    comp_dir = Path(args.study_dir) / args.component
    study = open_study(args.study_dir, args.component, args.data, study_cfg)
    if args.component not in FIT_COMPONENTS:
        base.setdefault("df", {})["flow_arch_version"] = study_arch_version(
            study, base.get("df", {}).get("flow_arch_version"))

    claim = claim_lock(comp_dir)

    def objective(trial):
        other = live_copy(study, trial)
        claim.close()   # the trial is claimed: the next worker may claim its own (claim_lock)
        if other is not None:
            trial.set_user_attr("outcome", "duplicate")
            trial.set_user_attr("duplicate_of", other)
            raise DuplicateRetry(f"trial {other} has finished or is training in trial {trial_root(trial)}'s directory")
        values = {name: suggest(trial, name, s) for name, s in spec["params"].items()}
        history = optuna.storages.RetryFailedTrialCallback.retry_history(trial)
        root = trial_root(trial)
        tdir = comp_dir / "trials" / str(root)
        tdir.mkdir(parents=True, exist_ok=True)
        options = apply(copy.deepcopy(base), args.component, values)
        rec = dict(site=Path(args.study_dir).name, component=args.component, trial=trial.number,
                   root_trial=root, retry_of=history, params=values,
                   n_params_estimate=estimate_params(options, args.component), timeout_hours=limit,
                   **environment(), **deeppot.provenance(),
                   started_at=datetime.now().isoformat(timespec="seconds"))
        # Enough to find a running (or orphaned) trial's job and log.
        for k in ("root_trial", "host", "slurm_job_id", "worker_log", "device_kind", "started_at"):
            trial.set_user_attr(k, rec[k])
        arch = base.get("df", {}).get("flow_arch_version")
        warm = trial.user_attrs.get("warm_start_from")
        print(f"trial {trial.number}" + (f" (resumes trial {root})" if history else "")
              + (f" (warm start from {warm})" if warm else ""), json.dumps(values),
              f"~{rec['n_params_estimate']:.2e} params, limit {limit} h, on {rec['device_kind']}"
              + (f", flow arch_version {arch}" if arch is not None else ""), flush=True)
        if rec["n_params_estimate"] > spec.get("max_params", np.inf):
            return _finish(trial, tdir, rec, "too_big", np.inf)
        if not (tdir / "options.json").exists():
            (tdir / "options.json").write_text(json.dumps(options, indent=4) + "\n")
        if args.component in FIT_COMPONENTS:
            return potential_trial(trial, tdir, rec, options, args, spec, nll_cfg, limit)

        data, _ = utils.load_training_data(args.data, theta_names=options["df"].get("theta_names"))
        n_eval = eval_rows(len(data["eta"]), nll_cfg["eval_frac"], options["df"].get("validation_frac", 0.25))
        df_opts = dict(options["df"])
        df_opts.pop("benchmarking_r0", None)
        run_info = {}
        try:
            flow, loss_history = fit_all.train_flow_conditional(
                data, str(tdir / "flow"), args.data, **df_opts, components=(WHICH[args.component],),
                no_data_shuffling=True, resume=True, run_info=run_info,
                extra_kw={"timeout_hours": limit, "state_every_minutes": study_cfg["state_every_minutes"],
                          "divergence_factor": DIVERGENCE_FACTOR})
        except Exception as e:
            traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {e}"[:1000]
            return _finish(trial, tdir, rec, "failed", np.inf)
        rec.update(timing(run_info.get(WHICH[args.component], {})))
        if loss_history is None:
            return _finish(trial, tdir, rec, rec.get("stop_reason") or "stopped", np.inf)

        part = flow.spatial_flow if args.component == "spatial" else flow.conditional_velocity_flow
        rec["n_params"] = int(part.count_parameters())
        # Past this point the flow is trained. A failure here must still score the trial:
        # an unscored FAIL is invisible to the sampler, which then proposes its like again.
        t0 = time.perf_counter()
        scored = eval_selection(data["eta"][:n_eval], nll_cfg["max_distance_kpc"])
        subset = {k: data[k][:n_eval][scored] for k in ("eta", "weights", "theta") if k in data}
        try:
            ev = component_nll(flow, subset, args.component, int(scored.sum()), nll_cfg["batch_size"],
                               nll_cfg["max_slow_frac"])
        except Exception as e:
            traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {e}"[:1000]
            return _finish(trial, tdir, rec, "eval_failed", np.inf)
        np.savez(tdir / "nll_eval.npz", logp=ev["logp"], weights=ev["weights"], rows=np.array([0, n_eval]),
                 scored=scored)
        rec.update(nll=ev["nll"], nll_finite=ev["nll_finite"], n_slow=ev["n_slow"], n_stalled=ev["n_stalled"],
                   nll_eval_rows=n_eval, nll_eval_rows_scored=int(scored.sum()),
                   nll_max_distance_kpc=nll_cfg["max_distance_kpc"], nll_eval_rows_done=ev["rows_done"],
                   nll_eval_seconds=time.perf_counter() - t0, logp_points_per_second=ev["rate"])
        if ev["aborted"] or ev["n_stalled"]:
            # Too many stars need more ODE steps than the E-step allows, or some need more
            # than utils.FULL_MAX_STEPS. Such a flow stalls the E-step and the sampling later.
            return _finish(trial, tdir, rec, "ode_stall", np.inf)
        if args.component == "velocity" and score_cfg["rows"]:
            # Recorded beside the objective, never a reason to fail the trial.
            try:
                rec.update(score_record(flow, subset, tdir, score_cfg))
            except Exception as e:
                traceback.print_exc()
                rec["score_eval_error"] = f"{type(e).__name__}: {e}"[:1000]
        return _finish(trial, tdir, rec, "ok", ev["nll"])

    # Ctrl-C leaves the trial as a time limit does: RUNNING with its heartbeat stopped, so a later start fails it and
    # queues a copy that resumes from the saved state. optuna would mark it FAIL, which is never retried.
    signal.signal(signal.SIGINT, lambda *_: os._exit(130))
    try:
        study.optimize(objective, n_trials=1, catch=(DuplicateRetry,))
    finally:
        claim.close()
    done = [t for t in study.trials if t.value is not None and np.isfinite(t.value)]
    if done:
        best = min(done, key=lambda t: t.value)
        print(f"{len(study.trials)} trials in the study, {len(done)} finished; best {best.number} = {best.value:.5f}")


# ----------------------------------------------------------------------------------------
# Launcher: one worker per GPU on this node
# ----------------------------------------------------------------------------------------
def distribution(spec):
    """The optuna distribution `suggest` draws from."""
    from optuna import distributions
    if spec["type"] == "int":
        return distributions.IntDistribution(spec["low"], spec["high"], log=spec.get("log", False),
                                             step=spec.get("step", 1))
    if spec["type"] == "float":
        return distributions.FloatDistribution(spec["low"], spec["high"], log=spec.get("log", False))
    return distributions.CategoricalDistribution(spec["choices"])


def cmd_seed(args):
    """Start this site's studies from another site's trials, so the sampler carries on from
    what is known. Read the seeded studies alone: listed with their source, a trial shows twice.

    Trials keep their numbers and directories, so `report` and `stitch` work on them. Each is
    stored with the current search file's distributions, because the multivariate TPE drops
    a parameter whose distribution differs between trials, which widening a range would
    cause. A FAIL becomes a COMPLETE at inf: the sampler ignores a FAIL and proposes its like
    again. An unfinished trial is queued under its number and resumes from the copied state.
    """
    import optuna
    from optuna.trial import TrialState
    search, study_cfg, _, _ = load_search(args.search)
    for comp in args.components.split(","):
        src = Path(args.source) / comp
        dst = Path(args.study_dir) / comp
        source = optuna.load_study(study_name=comp, storage=f"sqlite:///{src / 'study.db'}")
        study = open_study(args.study_dir, comp, args.data, study_cfg)
        if study.trials:
            sys.exit(f"{dst} already holds {len(study.trials)} trials")
        if source.user_attrs["data_fingerprint"] != study.user_attrs["data_fingerprint"]:
            sys.exit(f"{src} was scored on other data than {args.data}")
        if comp not in FIT_COMPONENTS:
            # The copied trials keep the flow layout they were trained with.
            study.set_user_attr("flow_arch_version", source.user_attrs.get("flow_arch_version", 1))
        dists = {name: distribution(s) for name, s in search[comp]["params"].items()}
        for t in sorted(source.trials, key=lambda t: t.number):
            params = {name: t.params[name] for name in dists}
            if t.state == TrialState.RUNNING:
                study.enqueue_trial(params)
            else:
                value = t.value if t.state == TrialState.COMPLETE else np.inf
                attrs = {"outcome": "failed", **t.user_attrs, "seeded_from": str(args.source)}
                study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=value,
                                                          user_attrs=attrs))
            shutil.copytree(src / "trials" / str(t.number), dst / "trials" / str(t.number))
        print(f"{comp}: {len(source.trials)} trials from {src}, {len(study.trials)} in {dst}", flush=True)


def visible_devices():
    """(variable, ids) of the GPUs this job may use; (None, [None]) when nothing restricts it."""
    for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        v = os.environ.get(var, "").strip()
        if v:
            return var, v.split(",")
    return None, [None]


def worker_sequences(components, n_workers):
    """Components each worker cycles through: one each while there are enough GPUs."""
    if len(components) <= n_workers:
        return [[components[w % len(components)]] for w in range(n_workers)]
    return [components[w::n_workers] for w in range(n_workers)]


def trial_root(trial):
    """The trial whose directory `trial` trains in: the first of its retry history, else itself."""
    import optuna
    history = optuna.storages.RetryFailedTrialCallback.retry_history(trial)
    return history[0] if history else trial.number


class DuplicateRetry(Exception):
    """A retry claimed while another trial of its root runs or has finished: it is failed unrun."""


def live_copy(study, trial):
    """The number of another trial of `trial`'s root that has finished or runs from earlier, or None.

    Such a copy owns the root's directory, so `trial` must not train there. Queued trials are
    claimed lowest number first, so of two copies running at once the lower one keeps the
    directory: should the claim lock fail on some filesystem, one of two copies claimed at the
    same moment still trains, and not neither.
    """
    from optuna.trial import TrialState
    root = trial_root(trial)
    for t in study.get_trials(deepcopy=False):
        if t.number != trial.number and trial_root(t) == root and (
                t.state == TrialState.COMPLETE or (t.state == TrialState.RUNNING and t.number < trial.number)):
            return t.number
    return None


def trials_toward_total(study, comp_dir):
    """Configurations of `study` that count toward `launch --total-trials`: scored, running or queued.

    Counted by root trial, so a retry and the trial it resumes count once, as do the duplicate
    copies left in older studies. A failed trial does not count, so the search runs on until N
    have scored. A trial whose heartbeat has stopped is failed first, so a killed launch's trials
    are not counted as running; the retry callback queues a copy of each, counted instead. The
    sweep holds the claim lock: two sweeps at once each queue a copy of the same dead trial.
    """
    import optuna
    from optuna.trial import TrialState
    with claim_lock(comp_dir):
        optuna.storages.fail_stale_trials(study)
    return len({trial_root(t) for t in study.get_trials(deepcopy=False)
                if t.state in (TrialState.RUNNING, TrialState.WAITING)
                or (t.state == TrialState.COMPLETE and t.value is not None and np.isfinite(t.value))})


def queue_baseline(study, options, component, params):
    """Queue the base options as a trial unless the study has it already. Returns what was queued, or None.

    The test is whether the baseline is in the study, not whether the study is empty: srun
    starts the workers in no fixed order, so another worker may have begun a trial before the
    designated one looks (which would leave the study without its baseline). Queued late, the baseline
    is the next trial any worker starts. A seeded study carries on from its source's trials.
    """
    if any(t.user_attrs.get("baseline") or "seeded_from" in t.user_attrs for t in study.trials):
        return None
    base = base_values(options, component, params)
    if base is not None:
        study.enqueue_trial(base, user_attrs={"baseline": True}, skip_if_exists=True)
    return base


def claim_lock(comp_dir):
    """An exclusive lock on the study directory, held while a trial process claims its trial.

    optuna claims a queued (WAITING) trial with a read and then a separate write, and on SQLite
    the two are not one transaction. So workers that start in the same second all claim the
    same queued trial: every worker then trains the baseline, and only the first to finish can
    record it. `cmd_trial` takes this lock
    before `optimize`, whose sweep for dead trials then runs under it too, and drops it once the
    trial is claimed and checked against `live_copy`. `trials_toward_total` takes it for its sweep.
    Where the filesystem gives no locks it warns and goes on unlocked, as before.
    """
    f = open(Path(comp_dir) / "claim.lock", "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
    except OSError as e:
        print(f"no lock on {f.name} ({e}): a queued trial may be claimed by two workers", flush=True)
    return f


def _open_with_retries(*a):
    # Jobs that start at the same moment can race on creating a fresh sqlite file.
    for attempt in range(6):
        try:
            return open_study(*a)
        except SystemExit:
            raise
        except Exception as e:
            if attempt == 5:
                raise
            print(f"opening the study failed ({e}); retrying", flush=True)
            time.sleep(5 + 10 * np.random.rand())


def cmd_launch(args):
    comps = args.components.split(",")
    if not set(comps) <= set(COMPONENTS):
        sys.exit(f"--components takes {COMPONENTS}, got {comps}")
    # The launcher itself never touches the GPU; a child process checks it.
    check = subprocess.run([sys.executable, "-c", "import jax; d = jax.devices(); print('devices:', d, flush=True); "
                            "raise SystemExit(d[0].platform == 'cpu')"])
    if check.returncode and not args.allow_cpu:
        sys.exit("JAX sees no GPU here (--allow-cpu runs anyway)")

    search, study_cfg, _, _ = load_search(args.search)
    options = json.loads(Path(args.options).read_text())
    for c in dict.fromkeys(comps):
        study = _open_with_retries(args.study_dir, c, args.data, study_cfg)
        # Before anything is queued: a study with trials but no recorded version counts as v1.
        if c not in FIT_COMPONENTS:
            print(f"{c}: flow arch_version {study_arch_version(study, options['df'].get('flow_arch_version'))}",
                  flush=True)
        # Workers that start together would each queue the same trials, so the check and the queuing are one step
        # under the claim lock (without it, 8 launches into one study queued 7-13 warm-start trials, not 4).
        claim = claim_lock(Path(args.study_dir) / c)
        try:
            # As for the baseline (queue_baseline), what decides is whether these are queued, not whether the study
            # is empty.
            if args.warm_start and not any("warm_start_from" in t.user_attrs or "seeded_from" in t.user_attrs
                                           for t in study.trials):
                queued, fingerprint, version = warm_start_trials(args.warm_start, c, search[c]["params"], args.warm_top)
                if fingerprint != study.user_attrs.get("data_fingerprint"):   # fine: the trials train anew here
                    print(f"{c}: {args.warm_start}/{c} was scored on other data than {args.data}; its trials are "
                          "retrained here, and their warm_start_value is on that data", flush=True)
                distinct = [q for i, q in enumerate(queued) if q[0] not in [p for p, _ in queued[:i]]]
                for params, attrs in distinct:
                    study.enqueue_trial(params, user_attrs=attrs, skip_if_exists=True)
                print(f"{c}: queued {len(distinct)} of the {len(queued)} best trials of {args.warm_start} "
                      f"(arch_version {version}; the rest were the same once in range) as the first trials: "
                      + ", ".join(a["warm_start_from"] for _, a in distinct), flush=True)
            elif not (args.warm_start or args.skip_baseline):
                base = queue_baseline(study, options, c, search[c]["params"])
                if base is not None:
                    print(f"{c}: queued the base configuration as a trial: {base}", flush=True)
        finally:
            claim.close()
    var, devices = visible_devices()
    seqs = worker_sequences(comps, len(devices))
    logs = Path(args.study_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    # The components are in the name: two launches into one study directory (each with its own
    # options, e.g. a potential and an n-only search side by side) start in the same second.
    # So is the srun task: the tasks of one job share its id, and may search one component in one study.
    tag = (os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("local-%Y%m%d-%H%M%S")) \
        + (f".{os.environ['SLURM_PROCID']}" if "SLURM_PROCID" in os.environ else "") \
        + "_" + "+".join(dict.fromkeys(comps))
    threads_per_worker = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)) // len(devices))
    broken = []         # workers stopped by repeated setup failures
    stop = threading.Event()   # set by Ctrl-C: no worker starts another trial
    running = {}        # worker -> its trial process, to pass Ctrl-C on

    def worker(k):
        env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(threads_per_worker))
        if var is not None and len(devices) > 1:
            env[var] = devices[k]
        log_path = logs / f"{tag}_w{k}.log"
        env["DPOT_WORKER_LOG"] = str(log_path)
        failures = 0
        with open(log_path, "a") as log:
            for t in itertools.count():
                if stop.is_set() or (args.max_trials and t >= args.max_trials):
                    break
                comp = seqs[k][t % len(seqs[k])]
                if args.total_trials:   # read before each start, so a relaunch on more GPUs keeps the same total
                    short = [c for c in dict.fromkeys(seqs[k]) if trials_toward_total(
                        _open_with_retries(args.study_dir, c, None, study_cfg),
                        Path(args.study_dir) / c) < args.total_trials]
                    if not short:
                        break
                    comp = comp if comp in short else short[0]
                cmd = [sys.executable, "-m", "deeppot.flow_search", "trial", "--component", comp,
                       "--data", args.data, "--options", args.options, "--search", args.search,
                       "--study-dir", args.study_dir]
                if args.timeout_hours is not None:
                    cmd += ["--timeout-hours", str(args.timeout_hours)]
                log.write(f"=== {datetime.now():%Y-%m-%d %H:%M:%S} process {t + 1}: {comp} on device "
                          f"{devices[k]}, study {args.study_dir}\n")
                log.flush()
                running[k] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                code = running[k].wait()
                if stop.is_set() or code in (130, -signal.SIGINT):   # interrupted (cmd_trial), not failed
                    break
                # A trial scores its own training failures; a non-zero exit is the setup.
                failures = failures + 1 if code else 0
                if failures >= 3:
                    log.write("three trial processes in a row exited non-zero; this worker stops\n")
                    broken.append(k)
                    break
        print(f"worker {k} stopped; log {log_path}", flush=True)

    print(f"{len(devices)} worker(s): " + ", ".join(f"device {d}: {'/'.join(s)}" for d, s in zip(devices, seqs))
          + f"; logs in {logs}/{tag}_w*.log", flush=True)
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(len(devices))]
    for th in threads:
        th.start()
    try:
        for th in threads:
            th.join()
    except KeyboardInterrupt:
        # A terminal's Ctrl-C reaches the trials too; a SIGINT sent to this process alone is passed on.
        stop.set()
        for p in list(running.values()):
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for th in threads:
            th.join()
        sys.exit("interrupted: the trials cut short resume when the search is launched again")
    # A launch that a script marks as done must have searched: exit non-zero when a worker gave
    # up or a component has no finished trial, so a rerun searches again instead of skipping on.
    problems = [f"worker {k} stopped after three failed trial processes (log {logs}/{tag}_w{k}.log)"
                for k in sorted(broken)]
    for c in dict.fromkeys(comps):
        study = _open_with_retries(args.study_dir, c, args.data, study_cfg)
        n_ok = sum(t.value is not None and np.isfinite(t.value) for t in study.trials)
        print(f"{c}: {n_ok} finished of {len(study.trials)} trials in {args.study_dir}", flush=True)
        if n_ok == 0:
            problems.append(f"{c}: no finished trial")
    if problems:
        sys.exit("launch incomplete: " + "; ".join(problems))


# ----------------------------------------------------------------------------------------
# Reading the studies: rankings, paired differences, the choice of trial
# ----------------------------------------------------------------------------------------
def collect(study_dirs):
    """One row per trial over all sites and components."""
    import optuna
    _quiet_optuna()
    rows, fingerprints = [], {}
    for sd in study_dirs:
        site = Path(sd).name
        for comp in COMPONENTS:
            db = Path(sd) / comp / "study.db"
            if not db.exists():
                continue
            study = optuna.load_study(study_name=comp, storage=f"sqlite:///{db}")
            fingerprints[(site, comp)] = study.user_attrs.get("data_fingerprint")
            for t in study.trials:
                ua = dict(t.user_attrs)
                root = ua.get("root_trial", t.number)
                rows.append({**ua, "id": f"{site}-{comp[0]}{root}", "site": site, "component": comp,
                             "data_fingerprint": fingerprints[(site, comp)],
                             "number": t.number, "root_trial": root, "state": t.state.name,
                             "value": t.value, "params": t.params,
                             "dir": str(Path(sd) / comp / "trials" / str(root))})
    fps = set(fingerprints.values())
    if len(fps) > 1:
        print(f"WARNING: the studies were scored on different data: {fingerprints}")
    return rows


def ranked(rows, component):
    """Finished trials of a component with a finite score, best first."""
    ok = [r for r in rows if r["component"] == component and r["state"] == "COMPLETE"
          and r["value"] is not None and np.isfinite(r["value"])]
    return sorted(ok, key=lambda r: r["value"])


SELECT = ("nll", "cbe_ref", "cbe_rel", "fisher_v")


def pick(ranked_rows, choice=None, within=None, select="nll", nll_within=None):
    """The trial to use: an explicit id, else the fastest within `within` of the best, else the best.

    `select` other than "nll" ranks by that recorded score quality instead, lower is better:
    `cbe_ref` (mean |R| under a reference potential, `attach_cbe`), `cbe_rel` (the same over the
    size of the force term, which a smaller score does not lower) or `fisher_v`, among the
    trials whose NLL is within `nll_within` of the best NLL (all finished trials when None);
    `within` then applies to that metric. Trials without it cannot be chosen that way.
    """
    if not ranked_rows:
        raise ValueError("no finished trial")
    if choice is not None:
        hits = [r for r in ranked_rows if r["id"] == choice or str(r["root_trial"]) == str(choice)]
        if len(hits) != 1:
            raise ValueError(f"{choice!r} matches {len(hits)} finished trials; use the full id, e.g. site_a-s12")
        return hits[0]
    if select not in SELECT:
        raise ValueError(f"select must be one of {SELECT}, not {select!r}")
    key = "value"
    if select != "nll":
        band = ranked_rows[0]["value"] + (np.inf if nll_within is None else nll_within)
        ranked_rows = sorted([r for r in ranked_rows if r["value"] <= band and r.get(select) is not None
                              and np.isfinite(r[select])], key=lambda r: r[select])
        if not ranked_rows:
            raise ValueError(f"no finished trial with a recorded {select} inside the NLL band")
        key = select
    best = ranked_rows[0]
    if within is None:
        return best
    close = [r for r in ranked_rows if r[key] <= best[key] + within and r.get("train_seconds")]
    return min(close, key=lambda r: r["train_seconds"]) if close else best


def paired_delta(logp_a, logp_b, w):
    """NLL(a) - NLL(b) on the same weighted rows, and its standard error."""
    d = np.asarray(logp_b, np.float64) - np.asarray(logp_a, np.float64)
    w = np.asarray(w, np.float64)
    delta = float(np.sum(w * d) / np.sum(w))
    err = float(np.sqrt(np.sum(w ** 2 * (d - delta) ** 2)) / np.sum(w))
    return delta, err


def _load_eval(row, with_rows=False):
    f = Path(row["dir"]) / "nll_eval.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        if with_rows:
            if "rows" not in z or "scored" not in z:
                return None
            return z["logp"], z["weights"], z["rows"], z["scored"]
        return z["logp"], z["weights"]


def paired_nll_ties(rows):
    """The trials within one paired standard error of the best (`rows` ranked, best first), as
    (row, delta, se) entries with the best first. Trials scored on other rows are left out."""
    best = rows[0]
    ref = _load_eval(best, with_rows=True)
    tied = [(best, 0.0, 0.0)]
    if ref is not None and best.get("data_fingerprint"):
        for row in rows[1:]:
            if row.get("data_fingerprint") != best["data_fingerprint"]:
                continue
            ev = _load_eval(row, with_rows=True)
            if (ev is None or ev[0].shape != ref[0].shape
                    or any(not np.array_equal(a, b) for a, b in zip(ev[1:], ref[1:]))):
                continue
            delta, se = paired_delta(ev[0], ref[0], ref[1])
            if delta <= se:
                tied.append((row, delta, se))
    return tied


def pick_paired_nll(rows, cost=None, select="nll"):
    """Among trials within one paired standard error of the best, pick the cheapest.

    `cost` maps a (row, delta, se) entry to what is minimised: the model size by default (flows),
    `train_seconds` for a potential, whose network sizes are not the cost. `select` other than
    "nll" minimises that recorded score quality instead (`cbe_ref`, set by `attach_cbe`), which
    every tied trial must carry: a velocity flow tied on NLL is then the one whose gradients
    best satisfy the CBE under a fixed reference potential.
    """
    best = rows[0]
    tied = paired_nll_ties(rows)
    if select != "nll":
        missing = [e[0]["id"] for e in tied if e[0].get(select) is None or not np.isfinite(e[0][select])]
        if missing:
            raise ValueError(f"tied trials without a {select}: {missing} (run `flow_search score --tied`)")
        cost = lambda entry: entry[0][select]  # noqa: E731

    def model_size(entry):
        row = entry[0]
        if row.get("n_params_estimate") is not None:
            return row["n_params_estimate"]
        options = json.loads((Path(row["dir"]) / "options.json").read_text())
        return estimate_params(options, row["component"])

    picked, delta, se = min(tied, key=cost or model_size)
    metric = "mean |R|" if best["component"] == "potential" else "NLL"   # a potential trial's value is its residual
    print(f"{best['component']}: nominal best {best['id']} {metric} {best['value']:.6f}; "
          f"picked {picked['id']} of {len(tied)} tied, Δ {delta:+.6g} ± {se:.6g}", flush=True)
    if select != "nll":
        print("  " + ", ".join(f"{e[0]['id']} {select} {e[0][select]:.5f}" for e in sorted(tied, key=cost)), flush=True)
    return picked


def pareto_front(rows):
    """Trials no other trial beats on both training time and NLL, fastest first."""
    front, best = [], np.inf
    for r in sorted((r for r in rows if r.get("train_seconds")), key=lambda r: r["train_seconds"]):
        if r["value"] < best:
            front.append(r)
            best = r["value"]
    return front


def _fmt(v, f):
    return "-" if v is None else format(v, f)


def write_top(out_dir, component, rows_ranked, n_top, all_rows=None):
    """top_<c>.txt (ids), top_<c>.md (table and parameters), trials_<c>.csv.

    The CSV holds `all_rows` when given (every trial, the ranked ones first, then the
    rest: inf, failed, running), else the ranked trials.
    """
    import pandas as pd
    out_dir = Path(out_dir)
    top = rows_ranked[:n_top]
    if not top:
        return
    ref = _load_eval(top[0])
    cbe = component == "velocity" and any(r.get("cbe_ref") is not None for r in top)
    fisher = component == "velocity" and any(r.get("fisher_v") is not None for r in top)
    ref_s = _load_score(top[0]) if fisher else None
    lines = [f"# {component}: top {len(top)} of {len(rows_ranked)} finished trials",
             "",
             f"Delta is the {OBJECTIVE[component]} minus the best trial's, on the same evaluation rows; +- is its",
             "standard error. Training time includes compile, not the evaluation."
             + (" mean abs R is the CBE residual of the trial's velocity score at its evaluation stars under a"
                " fixed reference potential (deeppot.score_quality; lower is better), Delta paired against the"
                " best-NLL trial; rel R is mean abs R over mean abs (grad Phi + w) . grad_v ln q, which a smaller"
                " score does not lower, Delta in percent." if cbe else "")
             + (" F_v is the Hyvärinen term (deeppot.score_quality, kept for comparison)." if fisher else ""),
             "",
             f"| rank | trial | optuna # | {OBJECTIVE[component]} | Delta vs best | "
             + ("mean abs R | Delta R | rel R | Delta rel | " if cbe else "") + ("F_v | Delta F_v | " if fisher else "")
             + "train [h] | s/epoch | eval [pts/s] | params | device |",
             "|---|---|---|---|---|" + ("---|---|---|---|" if cbe else "") + ("---|---|" if fisher else "")
             + "---|---|---|---|---|"]
    for i, r in enumerate(top, 1):
        ev = _load_eval(r) if i > 1 else None
        if i == 1:
            delta = "best"
        elif ev is not None and ref is not None and ev[0].shape == ref[0].shape and np.array_equal(ev[1], ref[1]):
            d, e = paired_delta(ev[0], ref[0], ref[1])
            delta = f"{d:.5f} +- {e:.5f}"
        else:
            delta = "-"
        fcols = ""
        if cbe:
            t0r = top[0]
            if r.get("cbe_ref") is None:
                fcols += "- | - | - | - | "
            else:
                same = r.get("_score_fp") == t0r.get("_score_fp") and t0r.get("_absR") is not None
                if i == 1 or not same:
                    fcols += f"{r['cbe_ref']:.5f} | {'ref' if i == 1 else '-'} | "
                else:
                    from deeppot.score_quality import paired
                    d, e = paired(r["_absR"], t0r["_absR"], t0r["_score_w"])
                    fcols += f"{r['cbe_ref']:.5f} | {d:+.5f} +- {e:.5f} | "
                rel, rel0 = r.get("cbe_rel"), t0r.get("cbe_rel")
                fcols += f"{_fmt(rel, '.5f')} | " + ("ref | " if i == 1 else f"{100 * (rel / rel0 - 1):+.1f}% | "
                                                     if same and rel is not None and rel0 else "- | ")
        if fisher:
            from deeppot.score_quality import paired
            sc = _load_score(r) if i > 1 else ref_s
            if sc is None or r.get("fisher_v") is None or "c_v" not in sc:
                fcols += "- | - | "
            elif i == 1:
                fcols += f"{r['fisher_v']:.4g} | ref | "
            elif ref_s is not None and "c_v" in ref_s and sc.get("rows_fingerprint") == ref_s.get("rows_fingerprint"):
                d, e = paired(sc["c_v"], ref_s["c_v"], ref_s["weights"], ref_s["win"])
                fcols += f"{r['fisher_v']:.4g} | {d:+.3g} +- {e:.2g} | "
            else:
                fcols += f"{r['fisher_v']:.4g} | - | "
        hours = r["train_seconds"] / 3600 if r.get("train_seconds") else None
        n_params = r.get("n_params")
        lines.append(f"| {i} | {r['id']} | {r['number']} | {r['value']:.5f} | {delta} | {fcols}{_fmt(hours, '.2f')} | "
                     f"{_fmt(r.get('median_epoch_seconds'), '.1f')} | {_fmt(r.get('logp_points_per_second'), '.0f')} | "
                     f"{_fmt(n_params / 1e6 if n_params else None, '.2f')}M | {r.get('device_kind', '-')} |")
    for i, r in enumerate(top, 1):
        lines += ["", f"## {i}. {r['id']} (optuna trial {r['number']}, {r['dir']})", ""]
        lines += [f"    {k}: {v}" for k, v in r["params"].items()]
    (out_dir / f"top_{component}.md").write_text("\n".join(lines) + "\n")
    (out_dir / f"top_{component}.txt").write_text("".join(f"{r['id']}\n" for r in top))
    keys = ("id", "site", "number", "root_trial", "outcome", "stop_reason", "value", "nll_finite", "n_slow",
            "n_stalled", "train_seconds", "median_epoch_seconds",
            "compile_seconds", "projected_seconds", "epochs_done", "n_epochs", "steps_per_epoch", "segments",
            "logp_points_per_second", "nll_eval_seconds", "n_params", "n_params_estimate", "device_kind",
            "host", "cluster", "slurm_job_id", "started_at", "finished_at", "deeppot_git_sha", "dir")
    ids = {id(r) for r in rows_ranked}
    rest = sorted((r for r in (all_rows or []) if id(r) not in ids), key=lambda r: (r["site"], r["number"]))
    table = [{**{k: r.get(k) for k in keys}, "state": r["state"], **{f"p_{k}": v for k, v in r["params"].items()}}
             for r in rows_ranked + rest]
    pd.DataFrame(table).to_csv(out_dir / f"trials_{component}.csv", index=False)


# ----------------------------------------------------------------------------------------
# report and stitch
# ----------------------------------------------------------------------------------------
# Chart colours: the first three categorical slots of the dataviz reference palette
# (validated for all pairs, as a scatter needs); further categories fold into grey.
INK, INK2, GRID, OTHER = "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK2)


def _ylim(values):
    """From the best value to the upper quartile: the tail of bad trials would hide the top."""
    v = np.sort(np.asarray(values, float))
    lo, hi = v[0], v[int(0.75 * (len(v) - 1))]
    if hi <= lo:
        hi = lo + max(abs(lo) * 1e-3, 1e-3)
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def _colors(keys):
    order = [k for k, _ in sorted(((k, keys.count(k)) for k in set(keys)), key=lambda kv: (-kv[1], kv[0]))]
    return {k: (SERIES[i] if i < len(SERIES) else OTHER) for i, k in enumerate(order)}, order


def plot_loss_vs_time(rows, stopped, component, limit_h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    done = [r for r in rows if r.get("train_seconds")]
    if not done:
        return
    lo, hi = _ylim([r["value"] for r in done])
    color, order = _colors([r.get("device_kind", "?") for r in done])
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    _style(ax)
    for dev in order:
        pts = [r for r in done if r.get("device_kind", "?") == dev]
        x = np.array([r["train_seconds"] / 3600 for r in pts])
        y = np.array([r["value"] for r in pts])
        inside = y <= hi
        ax.scatter(x[inside], y[inside], s=30, color=color[dev], edgecolor="white", linewidth=0.8, zorder=3,
                   label=f"{dev} ({len(pts)})")
        ax.scatter(x[~inside], np.full((~inside).sum(), hi), s=30, marker="^", facecolor="none",
                   edgecolor=color[dev], linewidth=1, zorder=3)
    front = pareto_front(done)
    fx = [r["train_seconds"] / 3600 for r in front]
    fy = [r["value"] for r in front]
    ax.step(fx, fy, where="post", color=INK2, linewidth=1.2, zorder=2, label="Pareto front")
    for r, x, y in zip(front, fx, fy):
        if y <= hi:
            ax.annotate(r["id"], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
    if stopped:
        ax.plot([r["projected_seconds"] / 3600 for r in stopped], [1.0] * len(stopped), linestyle="none",
                marker="|", markersize=10, color=OTHER, transform=ax.get_xaxis_transform(), clip_on=False,
                label=f"stopped by the limit ({len(stopped)}), at projected time")
    if limit_h:
        ax.axvline(limit_h, color=OTHER, linestyle="--", linewidth=1, zorder=1)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("training time [h] (compile included, NLL evaluation not)", color=INK2)
    ax.set_ylabel(f"validation {OBJECTIVE[component]} (lower is better)", color=INK2)
    ax.set_title(f"{component}: {len(done)} finished trials; triangles are above the axis",
                 loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_history(rows, component, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not rows:
        return
    lo, hi = _ylim([r["value"] for r in rows])
    color, order = _colors([r["site"] for r in rows])
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    _style(ax)
    for site in order:
        pts = sorted((r for r in rows if r["site"] == site), key=lambda r: r["number"])
        x = np.array([r["number"] for r in pts])
        y = np.array([r["value"] for r in pts])
        ax.scatter(x, np.minimum(y, hi), s=18, color=color[site], edgecolor="white", linewidth=0.6, zorder=3,
                   label=f"{site} ({len(pts)})")
        ax.step(x, np.minimum.accumulate(y), where="post", color=color[site], linewidth=1.2, zorder=2)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("optuna trial number", color=INK2)
    ax.set_ylabel(f"validation {OBJECTIVE[component]}", color=INK2)
    ax.set_title(f"{component}: history and running best (values above the axis drawn at its top)",
                 loc="left", color=INK, fontsize=10)
    if len(order) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def learning_curve(row):
    """Validation loss per epoch of a trial, from its files; None if it has none yet.

    A trial still training or evaluating keeps its history in its resume state, rewritten
    every `state_every_minutes`; a finished trial keeps it in the loss file beside its
    model. Only a RUNNING trial's state is read: a mirrored copy of the studies can keep
    a state file that the site has since deleted. Returns a dict: hours (training time
    at the end of each epoch), val (validation flow-matching loss), epochs_done, n_epochs,
    projected_hours, training_done, saved_at (of the resume state; None when not used).
    """
    if row["component"] in FIT_COMPONENTS:  # the potential trainer keeps no per-epoch times
        return None
    flow_dir = Path(row["dir"]) / "flow"
    suffix = "pos" if row["component"] == "spatial" else "vel"
    meta = hist = None
    states = flow_dir.glob("train_state_*.npz") if row.get("state", "RUNNING") == "RUNNING" else []
    for f in states:
        try:
            with np.load(f) as z:           # reads the small header only, not the arrays
                meta = json.loads(z["meta"].tobytes().decode())
            hist = meta["loss_history"]
        except Exception:                   # e.g. a file caught mid-copy
            meta = hist = None
    if hist is None:
        files = list(flow_dir.glob(f"{PREFIX[row['component']]}-*_loss.json"))
        if not files:
            return None
        hist = json.loads(max(files, key=lambda f: int(f.name.split("-")[-1].split("_")[0])).read_text())
    t, val = hist.get(f"epoch_seconds_{suffix}", []), hist.get(f"val_{suffix}", [])
    if not t or len(t) != len(val):
        return None
    # The first epoch of each process holds a compile; the rate comes from the others.
    starts = set(meta["segment_starts"]) if meta else {0}
    steady = [x for i, x in enumerate(t) if i not in starts]
    n_epochs = meta["epochs"] if meta else (row.get("n_epochs") or len(t))
    projected = (sum(t) + (n_epochs - len(t)) * float(np.median(steady))) / 3600 if steady else None
    return dict(hours=np.cumsum(t) / 3600, val=np.asarray(val, float), epochs_done=len(t), n_epochs=n_epochs,
                projected_hours=projected, training_done=bool(meta["finished"]) if meta else True,
                saved_at=meta.get("saved_at") if meta else None)


def plot_curves(finished, running, component, path):
    """Validation flow-matching loss against training time: top finished trials and running ones."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    done = [(r, c) for r in finished if (c := learning_curve(r)) is not None]
    live = [(r, c) for r in running if (c := learning_curve(r)) is not None]
    if not done and not live:
        return
    # Lines, so the first five categorical slots of the reference palette may sit together.
    palette = SERIES + ("#eda100", "#e87ba4")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    _style(ax)
    for (r, c), col in zip(done, palette):
        ax.plot(c["hours"], c["val"], color=col, linewidth=1.5, zorder=3, label=f"{r['id']}  (NLL {r['value']:.5f})")
    for r, c in live:
        ax.plot(c["hours"], c["val"], color=OTHER, linewidth=1.5, linestyle="--", zorder=2)
        note = "evaluating" if c["training_done"] else f"{c['epochs_done']}/{c['n_epochs']} epochs"
        ax.annotate(f"{r['id']}: {note}", (c["hours"][-1], c["val"][-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=7, color=INK2, va="center")
    # The first epochs sit far above the rest; start the axis once the curves have settled.
    ref = done or live
    settled = [c["val"][min(len(c["val"]) - 1, max(1, len(c["val"]) // 20)):] for _, c in ref]
    lo = min(float(np.min(v)) for _, c in done + live for v in [c["val"]])
    hi = max(float(np.max(v)) for v in settled)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_xlabel("training time [h]", color=INK2)
    ax.set_ylabel("validation flow-matching loss", color=INK2)
    ax.set_title(f"{component}: top {len(done)} finished trials (solid) and {len(live)} running (dashed)\n"
                 "The loss level depends on time_scheduler_param: compare shapes; rank by NLL.",
                 loc="left", color=INK, fontsize=10)
    if done:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_objective_vs_truth(rows, component, path):
    """The objective against the error the trials recorded against a truth file, one
    point per finished trial, with the rank correlation. Only trials with `truth`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    pts = [r for r in rows if isinstance(r.get("truth"), dict)]
    if len(pts) < 3:
        return
    x = np.array([r["value"] for r in pts])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    for ax, key, label in zip(axs, ("acc_median_rel", "rho_median_rel"),
                              ("median |a - a_true| / |a_true|", "median |rho - rho_true| / rho_true")):
        y = np.array([r["truth"][key] for r in pts])
        _style(ax)
        ax.scatter(x, y, s=24, color=SERIES[0], edgecolor="white", linewidth=0.8, zorder=3)
        best = int(np.argmin(x))
        ax.annotate(pts[best]["id"], (x[best], y[best]), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
        rho = spearmanr(x, y).correlation
        ax.set_xlabel(f"validation {OBJECTIVE[component]}", color=INK2)
        ax.set_ylabel(label, color=INK2)
        ax.set_title(f"{len(pts)} trials; Spearman {rho:+.2f}", loc="left", color=INK, fontsize=10)
    fig.suptitle(f"{component}: does the truth-free objective rank the trials as the truth does?",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_importance(study_dir, component, path):
    import optuna
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # optuna's plot switches matplotlib to its own style for the whole process; the
    # context puts the old settings back, so the plots made after this one keep theirs.
    with matplotlib.rc_context():
        try:
            study = optuna.load_study(study_name=component, storage=f"sqlite:///{Path(study_dir) / component / 'study.db'}")
            ax = optuna.visualization.matplotlib.plot_param_importances(study)
            ax.figure.set_size_inches(8, 4.5)
            ax.figure.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(ax.figure)
        except Exception as e:
            print(f"  parameter importance for {study_dir}/{component} skipped: {e}")


def cmd_report(args):
    rows = collect(args.study_dirs)
    if args.reference_potential:
        attach_cbe(rows, args.reference_potential, args.potential_mask)
    out = Path(args.out_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    live_lines = ["# Trials RUNNING in these study files", "",
                  "A trial whose job has ended stays RUNNING until the next trial at its site reaps it;",
                  "its state stops being saved, so a 'state saved at' that does not advance means that.",
                  "", "| trial | progress | trained [h] | projected [h] | state saved at | job | host |",
                  "|---|---|---|---|---|---|---|"]
    picks = {}
    for comp in COMPONENTS:
        rk = ranked(rows, comp)
        allc = [r for r in rows if r["component"] == comp]
        if not allc:
            continue
        outcomes = {}
        for r in allc:
            key = r.get("outcome") or r["state"].lower()
            outcomes[key] = outcomes.get(key, 0) + 1
        print(f"{comp}: {len(allc)} trials: " + ", ".join(f"{v} {k}" for k, v in sorted(outcomes.items())))
        stopped = [r for r in allc if r.get("outcome") == "timeout" and r.get("projected_seconds")]
        limit = next((r.get("timeout_hours") for r in allc if r.get("timeout_hours")), None)
        running = [r for r in allc if r["state"] == "RUNNING"]
        write_top(out, comp, rk, args.top, all_rows=allc)
        plot_loss_vs_time(rk, stopped, comp, limit, out / f"loss_vs_time_{comp}.png")
        plot_history(rk, comp, out / f"history_{comp}.png")
        plot_curves(rk[:args.curves], running, comp, out / f"curves_{comp}.png")
        plot_objective_vs_truth(rk, comp, out / f"truth_{comp}.png")
        for sd in args.study_dirs:
            if len([r for r in rk if r["site"] == Path(sd).name]) >= 5:
                plot_importance(sd, comp, out / f"importance_{comp}_{Path(sd).name}.png")
        if rk:
            print(f"  best {rk[0]['id']} = {rk[0]['value']:.5f}; top list in {out / f'top_{comp}.md'}")
        if rk and comp in FLOW_COMPONENTS:
            picks[comp] = (rk[0], pick_paired_nll(rk))
        for r in running:
            c = learning_curve(r)
            if c is None:
                progress, trained, projected, saved = "starting (no state saved yet)", None, None, "-"
            else:
                progress = ("training done, evaluating the NLL" if c["training_done"]
                            else f"epoch {c['epochs_done']}/{c['n_epochs']}")
                trained, projected, saved = c["hours"][-1], c["projected_hours"], c["saved_at"] or "-"
            live_lines.append(f"| {r['id']} | {progress} | {_fmt(trained, '.2f')} | {_fmt(projected, '.2f')} | "
                              f"{saved} | {r.get('slurm_job_id', '-')} | {r.get('host', '-')} |")
            print(f"  running {r['id']}: {progress}" + (f", {trained:.2f} h of ~{projected:.2f} h"
                                                        if trained is not None and projected else ""))
    (out / "running.md").write_text("\n".join(live_lines) + "\n")
    if picks:
        lines = ["# What `stitch --paired-se` picks", "",
                 "The smallest flow (2 width^2 depth) within one paired SE of the nominal best NLL.", "",
                 "| component | nominal best | NLL | picked | NLL | params, best -> picked | train [h], best -> picked |",
                 "|---|---|---|---|---|---|---|"]
        for comp, (best, chosen) in picks.items():
            p = [_fmt(r.get("n_params") / 1e6 if r.get("n_params") else None, ".2f") + "M" for r in (best, chosen)]
            h = [_fmt(r["train_seconds"] / 3600 if r.get("train_seconds") else None, ".2f") for r in (best, chosen)]
            lines.append(f"| {comp} | {best['id']} | {best['value']:.6f} | {chosen['id']} | {chosen['value']:.6f} | "
                         f"{p[0]} -> {p[1]} | {h[0]} -> {h[1]} |")
        if set(picks) == set(FLOW_COMPONENTS):
            pair = f"{picks['spatial'][1]['id']}__{picks['velocity'][1]['id']}"
            lines += ["", f"Pair: `{pair}`. To look at it before training an ensemble, stitch it and benchmark it",
                      "(see deeppot.flow_benchmarking.benchmark; a stitched pair draws θ from the catalogue):", "",
                      f"    python -m deeppot.flow_search stitch --study-dirs {' '.join(map(str, args.study_dirs))} --paired-se",
                      f"    python -m deeppot.fit_all --input DATA --params stitched/{pair}/options.json --flow-dir stitched/{pair}/flow \\",
                      "        --basic-flow-benchmarking --basic-flow-benchmarking-spatial-cut \\",
                      "        --basic-flow-benchmarking-n-samples 262144 --basic-flow-benchmarking-skip-loss-calculation"]
        (out / "selection.md").write_text("\n".join(lines) + "\n")
        print(f"  selection in {out / 'selection.md'}")
    print(f"report in {out}")


def cmd_stitch(args):
    import deeppot
    if args.paired_se and (args.within is not None or args.select != "nll"):
        sys.exit("--paired-se applies to NLL and cannot be used with --within")
    if getattr(args, "tied", False):
        # One stitched flow per velocity trial tied on NLL, each with the spatial pick: an ensemble
        # over the candidates, whose combined gradients fit a reference potential that favours none of them.
        if not args.paired_se or args.options_out or args.velocity:
            sys.exit("--tied needs --paired-se, and neither --options-out nor --velocity")
        for e in paired_nll_ties(ranked(collect(args.study_dirs), "velocity")):
            cmd_stitch(argparse.Namespace(**{**vars(args), "tied": False, "velocity": e[0]["id"]}))
        return
    rows = collect(args.study_dirs)
    if args.reference_potential:
        attach_cbe(rows, args.reference_potential, args.potential_mask)
    elif args.select in ("cbe_ref", "cbe_rel"):
        sys.exit(f"--select {args.select} needs --reference-potential")
    chosen = {}
    for comp in FLOW_COMPONENTS:
        rk = ranked(rows, comp)
        if len(rk) < max(args.min_trials, 1):
            sys.exit(f"{len(rk)} finished {comp} trials in {args.study_dirs}, fewer than --min-trials "
                     f"{args.min_trials}: search on (a rerun of the launch resumes the study), or lower it")
        choice = getattr(args, comp)
        chosen[comp] = pick_paired_nll(rk) if args.paired_se and choice is None else pick(
            rk, choice, args.within, select=args.select if comp == "velocity" else "nll",
            nll_within=args.nll_within)
    out = Path(args.out_root) / f"{chosen['spatial']['id']}__{chosen['velocity']['id']}"
    if not args.options_out and out.exists():
        print(f"{out} exists: this pair is already stitched. Nothing written.")
        return
    merged = json.loads((Path(chosen["velocity"]["dir"]) / "options.json").read_text())
    spatial_df = json.loads((Path(chosen["spatial"]["dir"]) / "options.json").read_text())["df"]
    if args.options_out:
        for key in ("theta_names", "flow_arch_version", "velocity_frame", "train_fourier_freqs"):
            if spatial_df.get(key) != merged["df"].get(key):
                sys.exit(f"the selected spatial and velocity trials disagree on df.{key}")
    merged["df"]["spatial_flow_opts"] = spatial_df["spatial_flow_opts"]
    keep = ("id", "number", "value", "train_seconds", "median_epoch_seconds", "logp_points_per_second",
            "n_params", "device_kind", "dir", "params")
    rule = "smallest within one paired SE" if args.paired_se else "fastest within" if args.within is not None else "best"
    prov = {"rule": {"spatial": args.spatial or rule,
                     "velocity": args.velocity or (f"{rule} by {args.select}"),
                     "within": args.within, "select": args.select, "nll_within": args.nll_within,
                     "reference_potential": str(Path(args.reference_potential).resolve()) if args.reference_potential
                     else None, "potential_mask": args.potential_mask},
            **{c: {k: chosen[c].get(k) for k in keep} for c in FLOW_COMPONENTS},
            "study_dirs": [str(s) for s in args.study_dirs],
            "made_at": datetime.now().isoformat(timespec="seconds"), **deeppot.provenance(),
            "note": "each options block carries the time_scheduler_param of its own trial"}
    merged["stitch_provenance"] = prov
    if args.options_out:
        path = Path(args.options_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(merged, f, indent=4)
            f.write("\n")
        print(f"wrote options for {chosen['spatial']['id']} + {chosen['velocity']['id']} to {path}")
        return

    from deeppot.flow_ot_flow_matching_conditional import ConditionalPhaseSpaceFlow
    out.mkdir(parents=True)
    parts = {c: ConditionalPhaseSpaceFlow.load(Path(chosen[c]["dir"]) / "flow", load_prefix=PREFIX[c])[0]
             for c in FLOW_COMPONENTS}
    stitched = ConditionalPhaseSpaceFlow.from_components(parts["spatial"], parts["velocity"], str(out / "flow"))
    stitched.save()
    if stitched.theta_dim:
        print(f"note: g(θ) of the stitched flow is untrained (a trial trains one component); condition its "
              f"samples on catalogue θ, as `dpot-fit --basic-flow-benchmarking` does by default")
    (out / "options.json").write_text(json.dumps(merged, indent=4) + "\n")
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    for comp in FLOW_COMPONENTS:
        write_top(out, comp, ranked(rows, comp), args.top, all_rows=[r for r in rows if r["component"] == comp])
    for comp in FLOW_COMPONENTS:
        r = chosen[comp]
        print(f"{comp}: {r['id']} NLL {r['value']:.5f}"
              + (f", mean abs R {r['cbe_ref']:.5f}" if r.get("cbe_ref") is not None else "")
              + (f", F_v {r['fisher_v']:.4g}" if r.get("fisher_v") is not None else "")
              + f", {(r.get('train_seconds') or 0) / 3600:.2f} h on {r.get('device_kind')}")
    print(f"stitched flow in {out / 'flow'}, options in {out / 'options.json'}, top lists beside them")


def cmd_combine(args):
    """The spatial block of --spatial and the velocity block of --velocity, with both picks' provenance, into --out.

    Both files must be `pick --out` results from the same base options, so they agree on what each block was
    trained with (the keys `pick` checks).
    """
    a, b = (json.loads(Path(f).read_text()) for f in (args.spatial, args.velocity))
    for key in ("theta_names", "flow_arch_version", "velocity_frame", "velocity_base"):
        if a["df"].get(key) != b["df"].get(key):
            sys.exit(f"{args.spatial} and {args.velocity} disagree on df.{key}")
    for f, comp, o in ((args.spatial, "spatial", a), (args.velocity, "velocity", b)):
        if comp not in o.get("selection_provenance", {}):
            sys.exit(f"{f} holds no {comp} pick")
    a["df"][BLOCK["velocity"]] = b["df"][BLOCK["velocity"]]
    a["selection_provenance"]["velocity"] = b["selection_provenance"]["velocity"]
    with open(args.out, "x") as f:
        f.write(json.dumps(a, indent=4) + "\n")
    print(f"{args.out}: spatial {a['selection_provenance']['spatial']['trial']}, "
          f"velocity {a['selection_provenance']['velocity']['trial']}")


def cmd_pick(args):
    """Copy one component's block from its picked trial into an options file.

    The pick is `pick_paired_nll`: among the trials within one paired SE of the best, the
    smallest flow, or for a fit component the fastest to train (its network size is not its
    cost). A trial changes only its own block, so the block alone carries the pick. With
    `--out`, a copy of `--options` with the block replaced is written there (never over an
    existing file). Without it, `--options` is updated in place, unless it already holds the
    block with this pick recorded: the workflow splits the options by block, so a repeated
    pick must keep the file's mtime. The choice is recorded under `selection_provenance.<component>`.

    `--select cbe_ref` (velocity) takes, among the same tied trials, the lowest mean |R| under
    `--reference-potential` instead of the smallest, from each one's `score_eval.npz`
    (`flow_search score --tied` writes them).

    `--trial` takes that trial instead of the rule, for a choice made by hand (a cheaper flow
    just outside the paired SE, whose edge is far below the seed-to-seed scatter). The
    provenance records the rule as explicit, beside the nominal best.
    """
    import deeppot
    if args.select != "nll" and args.component != "velocity":
        sys.exit("--select ranks velocity trials only")
    if args.trial and args.select != "nll":
        sys.exit("--trial and --select are two ways to choose: give one")
    if args.select in ("cbe_ref", "cbe_rel") and not args.reference_potential:
        sys.exit(f"--select {args.select} needs --reference-potential")
    rows = collect(args.study_dirs)
    if args.reference_potential:
        attach_cbe(rows, args.reference_potential, args.potential_mask)
    rows = ranked(rows, args.component)
    if len(rows) < max(args.min_trials, 1):
        sys.exit(f"{len(rows)} finished {args.component} trials in {args.study_dirs}, fewer than --min-trials "
                 f"{args.min_trials}: search on (a rerun of the launch resumes the study), or lower it")
    cost = (lambda entry: entry[0]["train_seconds"]) if args.component in FIT_COMPONENTS else None
    try:
        picked = pick(rows, choice=args.trial) if args.trial else pick_paired_nll(rows, cost=cost, select=args.select)
    except ValueError as e:
        sys.exit(str(e))
    trial = json.loads((Path(picked["dir"]) / "options.json").read_text())
    options = json.loads(Path(args.options).read_text())
    # What the picked block was trained with must hold in the target too. The velocity base
    # shapes only p(v|x), so a spatial pick may go to lanes with different bases.
    keys = ("theta_names", "flow_arch_version", "velocity_frame") + (("velocity_base",) if args.component == "velocity" else ())
    for key in keys:
        if args.component in FLOW_COMPONENTS and trial["df"].get(key) != options["df"].get(key):
            sys.exit(f"{picked['id']} and {args.options} disagree on df.{key}")
    # A baseline that wins has the block already, but its choice must still be recorded once.
    recorded = options.get("selection_provenance", {}).get(args.component, {}).get("trial") == picked["id"]
    if args.out is None and recorded and _block(options, args.component) == _block(trial, args.component):
        print(f"{args.component}: {args.options} already holds {picked['id']}'s block")
        return
    if args.component in FIT_COMPONENTS:
        options["Phi"] = trial["Phi"]
    else:
        options["df"][BLOCK[args.component]] = trial["df"][BLOCK[args.component]]
    options.setdefault("selection_provenance", {})[args.component] = dict(
        trial=picked["id"], value=picked["value"], nominal_best=rows[0]["id"], nominal_best_value=rows[0]["value"],
        train_seconds=picked.get("train_seconds"), n_finished=len(rows), dir=picked["dir"],
        rule="explicit (--trial)" if args.trial else "within one paired SE of the best, " + (
            f"lowest {args.select}" if args.select != "nll" else "fastest" if cost else "smallest"),
        **({args.select: float(picked[args.select]), "reference_potential": args.reference_potential,
            "potential_mask": args.potential_mask,
            "tied": {e[0]["id"]: {"nll_delta": e[1], "nll_se": e[2], args.select: float(e[0][args.select])}
                     for e in paired_nll_ties(rows)}} if args.select != "nll" else {}),
        made_at=datetime.now().isoformat(timespec="seconds"), **deeppot.provenance())
    text = json.dumps(options, indent=4) + "\n"
    if args.out is None:
        Path(args.options).write_text(text)
    else:
        with Path(args.out).open("x") as f:
            f.write(text)
    print(f"{args.component}: {picked['id']} (nominal best {rows[0]['id']}) -> {args.out or args.options}")


def cmd_score(args):
    """Save `score_eval.npz` for finished velocity trials without one: the gradients of the
    trial's flow on its own scored evaluation rows (from `nll_eval.npz`), as the hook does."""
    from deeppot import fit_all, score_quality, utils
    score_cfg = load_search(args.search)[3] if args.search else dict(score_quality.DEFAULTS)
    if args.rows:
        score_cfg["rows"] = args.rows
    rows = ranked(collect(args.study_dirs), "velocity")
    rows = [e[0] for e in paired_nll_ties(rows)] if args.tied and rows else rows[:args.top]
    # The labels the trials were trained on, as the trial itself loads them.
    names = json.loads((Path(rows[0]["dir"]) / "options.json").read_text())["df"].get("theta_names") if rows else None
    data, _ = utils.load_training_data(args.data, theta_names=names)
    for r in rows:
        tdir = Path(r["dir"])
        if (tdir / "score_eval.npz").exists():
            print(f"{r['id']}: exists")
            continue
        if not list((tdir / "flow").glob("flow-*_model.eqx")) or not (tdir / "nll_eval.npz").exists():
            print(f"{r['id']}: no saved flow or nll_eval.npz; skipped")
            continue
        ev = np.load(tdir / "nll_eval.npz")
        lo, hi = (int(v) for v in ev["rows"])
        scored = ev["scored"]
        if lo != 0 or len(scored) != hi or len(data["eta"]) < hi:
            print(f"{r['id']}: its evaluation rows do not fit {args.data}; skipped")
            continue
        subset = {k: data[k][:hi][scored] for k in ("eta", "weights", "theta") if k in data}
        if not np.allclose(subset["weights"][:len(ev["weights"])], ev["weights"]):
            print(f"{r['id']}: its evaluation weights differ from {args.data}; skipped")
            continue
        flow = fit_all.load_flow(str(tdir / "flow"))
        rec = score_record(flow, subset, tdir, score_cfg)
        print(f"{r['id']}: NLL {r['value']:.5f}, {rec['score_eval_rows']} rows in {rec['score_eval_seconds']:.0f} s"
              + (f", mean abs R {rec['cbe_ref']:.5f}" if "cbe_ref" in rec else ""), flush=True)


def cmd_show(args):
    """Print the search space as a table, with each parameter's base value beside it."""
    search, study_cfg, nll_cfg, score_cfg = load_search(args.search)
    options = json.loads(Path(args.options).read_text())
    within = (f", those within {nll_cfg['max_distance_kpc']:g} kpc" if nll_cfg["max_distance_kpc"] is not None
              else "")
    what = ("mean |R| of the CBE residual" if set(search) & set(COMPONENTS) <= set(FIT_COMPONENTS)
            else "weighted NLL")
    print(f"objective: {what} on the first {nll_cfg['eval_frac']:.0%} of the rows{within} "
          f"(batches of {nll_cfg['batch_size']}); study: {study_cfg}")
    print(f"recorded: velocity ln p and its gradient on the first {score_cfg['rows']} evaluation rows"
          + (f", CBE residual under {score_cfg['reference_potential']}" if score_cfg.get("reference_potential") else "")
          + (", Hyvärinen terms" if score_cfg.get("hessian") else "")
          if score_cfg["rows"] else "score quality: off")
    for component in COMPONENTS:
        if component not in search:
            continue
        spec = search[component]
        limit = timeout_hours(spec)
        where = "Phi" if component in FIT_COMPONENTS else f"df.{BLOCK[component]}"
        print(f"\n{component} study: paths inside {where}; "
              f"max 2 width^2 depth = {spec.get('max_params', 'none'):g}; per-trial limit "
              + ("none" if limit is None else f"{int(limit)} h {round((limit % 1) * 60)} min"))
        print(f"  {'parameter':22} {'lives at':34} {'base value':>11}   searched over")
        for name, sp in spec["params"].items():
            base = base_value(options, component, name)
            if sp["type"] == "categorical":
                rng = "one of " + ", ".join(map(str, sp["choices"]))
            else:
                rng = (f"[{sp['low']:g}, {sp['high']:g}]" + (" log" if sp.get("log") else "")
                       + (f" step {sp['step']}" if sp.get("step") else ""))
            base_s = f"{base:.4g}" if isinstance(base, float) else str(base)
            print(f"  {name:22} {'.'.join(PATHS[name]):34} {base_s:>11}   {rng}")
    fixed = sorted(set(PATHS) - {n for c in COMPONENTS if c in search for n in search[c]["params"]})
    print(f"\nsearchable but fixed at options.json: {', '.join(fixed)}")


MIN_TRIALS_HELP = ("refuse to pick from fewer finished trials: a launcher that picks after a search must not "
                   "take what an earlier, failed or short search left")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("show", help="print the search space with the base values")
    p.add_argument("--search", default="search_space.json")
    p.add_argument("--options", default="options.json")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("seed", help="start this site's studies from another site's trials")
    p.add_argument("--source", required=True, help="the other site's studies, e.g. studies/site_b")
    p.add_argument("--study-dir", required=True, help="studies of this site, e.g. studies/site_a")
    p.add_argument("--data", required=True)
    p.add_argument("--search", required=True)
    p.add_argument("--components", default="spatial,velocity")
    p.set_defaults(func=cmd_seed)

    for name, func, hlp in (("launch", cmd_launch, "run trials on this node, one per GPU, until stopped"),
                            ("trial", cmd_trial, "run one trial in this process")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--data", required=True)
        p.add_argument("--options", required=True)
        p.add_argument("--search", required=True)
        p.add_argument("--study-dir", required=True, help="studies of one site, e.g. studies/site_a")
        p.add_argument("--timeout-hours", type=float, default=None, help="override the search space's limit")
        p.set_defaults(func=func)
        if name == "launch":
            p.add_argument("--components", default="spatial,velocity",
                           help="dealt over the GPUs; a worker with fewer GPUs than components alternates")
            p.add_argument("--max-trials", type=int, default=0, help="per worker; 0 runs until the job ends")
            p.add_argument("--total-trials", type=int, default=0,
                           help="per component across all workers and launches: a worker starts no trial once the "
                                "study holds this many scored, running or queued trials; 0 sets no total")
            p.add_argument("--skip-baseline", action="store_true",
                           help="start a fresh study with sampled trials when another study already runs the base options")
            p.add_argument("--allow-cpu", action="store_true")
            p.add_argument("--warm-start", default=None, metavar="STUDY_DIR",
                           help="a new study starts with the best trials of these studies (e.g. one at "
                                "another flow arch_version), queued to train anew, instead of the base")
            p.add_argument("--warm-top", type=int, default=3, help="how many trials --warm-start queues")
        else:
            p.add_argument("--component", choices=COMPONENTS, required=True)

    p = sub.add_parser("score", help="save score_eval.npz (velocity gradients) for finished trials without one")
    p.add_argument("--study-dirs", nargs="+", required=True)
    p.add_argument("--data", required=True, help="the data the studies were scored on")
    p.add_argument("--search", default=None, help="for its score_eval block (default deeppot.score_quality.DEFAULTS)")
    p.add_argument("--top", type=int, default=20, help="the best trials by NLL")
    p.add_argument("--tied", action="store_true",
                   help="in place of --top: the trials within one paired SE of the best, which `pick --select` compares")
    p.add_argument("--rows", type=int, default=None)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("pick", help="copy one component's picked trial into an options file (paired-SE rule)")
    p.add_argument("--study-dirs", nargs="+", required=True)
    p.add_argument("--component", choices=COMPONENTS, required=True)
    p.add_argument("--options", required=True, help="updated in place unless --out is given")
    p.add_argument("--out", default=None, help="write the result here instead (must not exist)")
    p.add_argument("--min-trials", type=int, default=1, help=MIN_TRIALS_HELP)
    p.add_argument("--select", choices=SELECT, default="nll",
                   help="velocity: among the trials tied within one paired SE, the lowest of this score instead of "
                        "the smallest (cbe_ref: mean abs R under --reference-potential)")
    p.add_argument("--reference-potential", default=None, help="a fitted potential dir, for --select cbe_ref")
    p.add_argument("--potential-mask", default=None, help="that potential's training mask: R only at stars inside it")
    p.add_argument("--trial", default=None, help="take this trial (e.g. site_a-v13) instead of the rule")
    p.set_defaults(func=cmd_pick)

    p = sub.add_parser("combine", help="join a spatial and a velocity `pick --out` file, each from its own study")
    p.add_argument("--spatial", required=True)
    p.add_argument("--velocity", required=True)
    p.add_argument("--out", required=True, help="must not exist")
    p.set_defaults(func=cmd_combine)

    for name, func, hlp in (("report", cmd_report, "rankings, top lists and plots over all sites"),
                            ("stitch", cmd_stitch, "combine a spatial and a velocity trial into one flow")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--study-dirs", nargs="+", required=True)
        p.add_argument("--top", type=int, default=10)
        p.add_argument("--reference-potential", default=None,
                       help="a fitted potential dir: velocity trials with score_eval.npz get mean abs R under it")
        p.add_argument("--potential-mask", default=None, help="that potential's training mask: R only at stars inside it")
        p.set_defaults(func=func)
        if name == "report":
            p.add_argument("--out-dir", default="report", help="a dated subdirectory is made inside")
            p.add_argument("--curves", type=int, default=5, help="finished trials in the learning-curve plot")
        else:
            p.add_argument("--out-root", default="stitched")
            p.add_argument("--options-out", help="write only the selected options JSON, without loading trial models")
            p.add_argument("--paired-se", action="store_true",
                           help="pick the smallest flow whose paired NLL is within one SE of the nominal best")
            p.add_argument("--tied", action="store_true",
                           help="with --paired-se: stitch the spatial pick with every velocity trial within one paired "
                                "SE of the best, one flow each (the ensemble a reference potential for "
                                "`pick --select cbe_ref` is fitted to)")
            p.add_argument("--min-trials", type=int, default=1, help=MIN_TRIALS_HELP + " (per flow)")
            p.add_argument("--spatial", default=None, help="trial id (e.g. site_a-s57); default: rule below")
            p.add_argument("--velocity", default=None, help="trial id (e.g. site_b-v12); default: rule below")
            p.add_argument("--within", type=float, default=None,
                           help="take the fastest trial whose NLL is within this of the best (default: the best)")
            p.add_argument("--select", choices=SELECT, default="nll",
                           help="velocity: rank by NLL (default), by mean abs R under --reference-potential "
                                "(cbe_ref), by that over the size of the force term (cbe_rel) or by fisher_v, "
                                "inside --nll-within of the best NLL; --within then "
                                "applies to that metric")
            p.add_argument("--nll-within", type=float, default=None,
                           help="with --select other than nll: only velocity trials whose NLL is within this of the best")

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
