"""Run the EM loop, checkpointing every E and every M step.

The loop does NOT stop on a convergence criterion. It runs to a compute guard and saves
everything, and the iteration to keep is chosen afterwards by `selection.choose`, which reads
only `history.jsonl`. Three reasons: every candidate criterion has a threshold calibrated
on a proxy problem and selection lets it be revised without re-running; the best selector
needs to see a curve saturate, which happens after the optimum; and overshooting costs
compute rather than correctness.

ONE FIT PER ITERATION. Earlier versions also ran two chains on disjoint halves of the stars
and read their divergence as the noise level. Measured on three runs, that noise was only
5-18% of the total gradient error, the halves' own extra bias made their estimate of the
full fit's error 10-20% too high, and rules built on them did not beat the plateau rules in
`selection`. They cost an extra fit per iteration, so they are gone.

Run layout::

    run_dir/
      provenance.json  eval_set.h5  eval_reference.npz  history.jsonl  .lock
      chains/full/models/                 flow-native checkpoints + metadata.json
      chains/full/iter_<kkk>/estep/       one file per star chunk + manifest.json
      chains/full/iter_<kkk>/model.eqx    the M-step output
      chains/full/iter_<kkk>/metrics.json
      chains/full/iter_<kkk>/samples.npy  model draws, same random numbers every iteration
      plots/iterations/iter_<kkk>_{marginals,maps}.png   plots/convergence.png

`chains/full/` is kept as the model directory so runs made before the half chains were
removed still read back with the same code.

Resume scans that tree. A complete E-step manifest with no `model.eqx` beside it means the
M-step is redone and the E-step is not; a partial E-step continues at its first missing
chunk. Nothing is deleted and nothing is overwritten: each iteration writes a new
directory.

LABELS θ. With `df.theta_names` in the options, the flow is conditioned on those columns
of the training file's `theta` (see `utils.save_theta`), standardised once like `eta`.
Each imputed draw carries its labels (`estep`), and the M-step also fits g(θ). The truth
scores of a mock are of the θ-marginal DF, so a θ run compares with them only through a
truth file that holds θ-conditioned scores; without one the truth metrics are skipped.

STAR WEIGHTS. The training file's `weights` is a per-star weight, 1 for a catalogue and the draw count for a
bootstrap realisation (`deeppot.realisations`), which stores a star drawn k times as one row of weight k so that
the by-star splits below cannot put a star on both sides. It multiplies every draw of its star (the E-step
normalises a star's draws to 1 first), so a weighted sum over draws is the one over k copies. The normalisation
and the truth-free metrics are weighted by it too. The step budget is NOT: it counts rows, as the flow search
that tuned `n_epochs` on the same kind of file did. With all weights 1 every number is what it was before.

One process per run directory. Resume trusts what is on disk, so two processes on one
directory each redo the other's unfinished steps and overwrite its checkpoints. It has
happened: a second `run` on one directory started while `--iterations 0` was still training and
replaced models under metrics computed from the originals. `run_em` therefore holds an
exclusive lock on the directory for its whole life.
"""
import copy
import fcntl
import json
import os
import socket
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import h5py
import jax
import numpy as np

import deeppot
from deeppot import fit_all, utils
from deeppot.flow_ot_flow_matching_conditional import ConditionalPhaseSpaceFlow, choose_arch_version
from deeppot.flow_matching_conditional import resumed_arch_version
from deeppot.flow_vector_fields import with_solver_limits
from deeppot.denoising import estep as estep_mod
from deeppot.denoising import metrics as metrics_mod
from deeppot.denoising import mstep as mstep_mod

# Where the model and its per-iteration outputs live inside a run directory.
MODEL_DIR = "chains/full"

DEFAULTS = {
    "em": {"n_iterations": 20, "seed": 12345, "heldout_frac": 0.2, "n_diag_stars": 20000,
           "model_seed": 42},
    "estep": {"n_draws": 16, "ess_min": 4.0, "topup_max_frac": 0.25, "d_max_kpc": 8.0,
              "sample_v_los": True, "sample_pm": False,
              "log_prob_batch": 4096, "star_chunk": 4096,
              "ode_max_steps": 2048, "max_fail_frac": 1e-3,
              "ode_rtol": 1e-3, "ode_atol": 1e-4},
    # keep_weights: weight each draw by 1/P_keep (capped), so the M-step fits every star, not only those the
    # sample's parallax edge kept (`keep_weights`). R and beta come from the train file's attrs.
    "mstep": {"budget_frac": 0.2, "val_frac_stars": 0.1, "warm_start": True,
              "keep_weights": False, "keep_weight_cap": 10.0},
    # shells_kpc: [[lo, hi], ...] distance shells the truth metrics are also read in.
    # Iterations run before a shell was added get it from `remake-metrics`.
    "eval": {"n_points": 20480, "grad_batch_size": 2048, "seed": 0, "shells_kpc": []},
    "metrics": {"blur_consistency_every": 5, "n_model_samples": 200000, "plots": True},
}


def merged(cfg):
    out = copy.deepcopy(DEFAULTS)
    for k, v in cfg.items():
        if isinstance(v, dict) and k in out:
            out[k].update(v)
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------------------------
# Model construction and per-iteration serialisation
# ----------------------------------------------------------------------------------------
def build_model(options, data_mean, data_std, model_dir, seed, arch_version, theta_train=None):
    """A fresh flow with the normalisation frozen at the values passed in.

    `theta_train` (n, d) are the training stars' observed labels, for a flow conditioned on
    `df.theta_names`; their mean and std standardise θ, like `data_mean`/`data_std` do eta.

    The normalisation is baked into the flow at construction, so it is computed once from
    the observed data and reused for every EM iteration. The denoised distribution is
    slightly narrower than the observed one; holding the statistics fixed is what keeps
    successive iterations comparable.
    """
    df = options["df"]
    if df.get("velocity_frame") is not None:
        # The M-step trains on (x, v) with data_mean/std of v; a frame needs both in u first.
        raise NotImplementedError("Denoising does not support df.velocity_frame yet.")
    if df.get("velocity_base") is not None:
        # The model built here is a Gaussian-based flow, which the M-step would train as one.
        raise NotImplementedError("Denoising does not support df.velocity_base yet.")
    spatial_vf = copy.deepcopy(df["spatial_flow_opts"]["vector_field_opts"])
    spatial_vf["pos_mean"] = np.asarray(data_mean[:3]).tolist()
    spatial_vf["pos_std"] = np.asarray(data_std[:3]).tolist()
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    return ConditionalPhaseSpaceFlow(
        key=jax.random.key(seed),
        data_mean=np.asarray(data_mean), data_std=np.asarray(data_std),
        spatial_vf_params=spatial_vf,
        conditional_vf_params=copy.deepcopy(df["conditional_velocity_flow_opts"]["vector_field_opts"]),
        model_dir=str(model_dir), arch_version=arch_version,
        **fit_all.theta_flow_kwargs(theta_train, df.get("theta_names"), df.get("theta_flow_opts")))


def save_iteration_model(model, path):
    eqx.tree_serialise_leaves(str(path), model)


def load_iteration_model(template, path):
    return eqx.tree_deserialise_leaves(str(path), like=template)


def keep_weights(imp, sigma_plx, attrs, cap):
    """Multiply each draw's weight by min(1/P_keep, cap), in place; returns a summary.

    The sample keeps a star with probability p_in of its OBSERVED parallax (`gaia_dataset.parallax_keep`). That
    drops out of each star's posterior, but the kept stars' true positions follow n P_keep, not n: without this
    weight the fixed point is n P_keep, and the prior beyond the edge is too low, which pulls edge stars inward.
    `sigma_plx` is per star, indexed by star_id.
    """
    from deeppot.milkyway.gaia_dataset import keep_probability
    if "parallax_keep_R_kpc" not in attrs:
        raise ValueError("mstep.keep_weights needs the train file's parallax_keep_R_kpc and parallax_keep_beta attrs")
    d = np.linalg.norm(np.asarray(imp.eta[:, :3], np.float64), axis=1)
    pk = keep_probability(1.0 / d, sigma_plx[imp.star_id], float(attrs["parallax_keep_R_kpc"]),
                          float(attrs["parallax_keep_beta"]))
    u = 1.0 / np.maximum(pk, 1.0 / cap)
    imp.w = imp.w * u
    return {"keep_weight_mean": float(np.mean(u)), "keep_weight_capped_frac": float(np.mean(pk < 1.0 / cap))}


def _mean(x, w, weighted):
    """The mean of x, weighted by the stars' weights when the file has any (`weighted`), else the plain one."""
    return float(np.average(x, weights=w)) if weighted else float(x.mean())


def observed_imputation(eta, theta=None):
    """The observed catalogue as a degenerate imputation: one row per star, weight 1.

    Iteration 0 is then structurally identical to every other M-step, which means the
    normalisation, the by-star split and the step budget are all handled by one code path.
    """
    n = len(eta)
    return estep_mod.Imputation(
        eta=np.asarray(eta, dtype="f4"), w=np.ones(n),
        star_id=np.arange(n, dtype="i4"), ess=np.ones(n), n_draws=np.ones(n, dtype="i4"),
        n_failed=np.zeros(n, dtype="i4"), log_evidence=np.zeros(n),
        post_mean_plx=np.zeros(n), post_var_plx=np.zeros(n), w_trunc=np.zeros(n),
        ok=np.ones(n, dtype=bool), theta=None if theta is None else np.asarray(theta, dtype="f4"))


def sample_model(model, n, seed, max_steps, batch=50000):
    """`n` draws from `model`, with the same random numbers at every call.

    A fixed key makes the difference between two iterations' samples mostly model change
    rather than sampling noise: the common-random-numbers idea again. A draw whose ODE solve
    hits the step cap comes back NaN and is dropped. Returns (samples, number dropped).
    A flow conditioned on θ draws θ ~ g first; the samples are its (x, v) alone.
    """
    capped = with_solver_limits(model, max_steps, throw=False)
    key = jax.random.key(seed)
    size = min(batch, n)
    if getattr(model, "theta_dim", 0):
        draw = lambda k: capped.sample_with_theta(k, size)[0]
    else:
        draw = lambda k: capped.sample(k, size)
    out = [np.asarray(draw(jax.random.fold_in(key, i)))
           for i in range(-(-n // size))]
    samples = np.concatenate(out)[:n]
    good = np.isfinite(samples).all(axis=1)
    return samples[good].astype("f4"), int((~good).sum())


# ----------------------------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------------------------
@contextmanager
def run_lock(run_dir):
    """Hold an exclusive lock on `run_dir`, or raise if another process holds it.

    `flock` on `run_dir/.lock`. The kernel drops the lock when the process exits, however it
    exits, so a crashed run leaves nothing to clean up. Checked on this cluster's NFS mount:
    a second process is refused while the first holds the lock, and admitted after.
    """
    path = Path(run_dir) / ".lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = path.read_text().strip()
        os.close(fd)
        raise RuntimeError(f"another process is running on {run_dir} "
                           f"({holder or 'holder unknown'})") from None
    try:
        os.ftruncate(fd, 0)
        os.write(fd, f"{socket.gethostname()} pid {os.getpid()}\n".encode())
        yield path
    finally:
        os.close(fd)


def _append_history(path, record, iteration):
    """Append one record per iteration. A resume that reloads an iteration's metrics does
    not write it again, so `history.jsonl` stays one line per iteration."""
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip() and json.loads(line).get("iteration") == iteration:
                return
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _plot(run_dir, k, refs):
    """The DF figures for iteration k. A plotting error is printed, never fatal."""
    from deeppot.denoising import plots as plots_mod
    try:
        plots_mod.plot_iteration(run_dir, k, refs)
        plots_mod.plot_convergence(run_dir, refs)
    except Exception:
        traceback.print_exc()
        print(f"[plots iter {k}] failed; the run continues", flush=True)


def reference_scores(cfg, base, run_dir, eval_set, grad_batch_size):
    """The zero-noise reference flow at the evaluation points, cached inside the run.

    `data.reference_flow` points at a flow trained on the same number of stars with NO noise
    (`4_reference_flow`). Every truth gradient error is then also reported divided by that
    flow's error, so 1.0 means "as good as any model of this catalogue could be" and 1.1
    means 10% worse. Without the entry the truth metrics are still written, unnormalised.
    """
    ref = cfg["data"].get("reference_flow")
    if not ref:
        return None
    path = run_dir / "eval_reference.npz"
    if not path.exists():
        from deeppot import fit_all
        flow = fit_all.load_flow(str(base / ref))
        lnf, dlnf, lnp, dlnp = metrics_mod.model_scores(flow, eval_set["eta"], grad_batch_size,
                                                        theta=eval_set.get("theta"))
        np.savez(path, lnf=lnf, dlnf=dlnf, lnp=lnp, dlnp=dlnp)
        print(f"reference flow scored on the evaluation set -> {path}", flush=True)
    z = np.load(path)
    return {k: z[k] for k in ("lnf", "dlnf", "lnp", "dlnp")}


def run_em(cfg, run_dir, resume=True):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir):
        return _run(merged(cfg), run_dir, resume)


def estep_shard(cfg, run_dir, k, shard):
    """One shard of iteration k's E-step: model k-1, the training stars, `estep.impute`'s chunks r mod n.

    Takes no run lock, so it can run beside other shards and the driver: shards write disjoint chunk files, each
    atomically, and the driver's `run` of iteration k then reads them back (its resume check refuses a chunk
    written with another seed or E-step config). The seed and output directory are the driver's for iteration k.
    """
    cfg, run_dir = merged(cfg), Path(run_dir)
    prev = run_dir / MODEL_DIR / f"iter_{k - 1:03d}" / "model.eqx"
    if k < 1 or not prev.exists():
        raise SystemExit(f"iteration {k}'s E-step needs {prev}")
    s = _inputs(cfg, run_dir)
    template = build_model(s.options, s.data_mean, s.data_std, s.cdir / "models", cfg["em"]["model_seed"],
                           s.arch_version, s.sub_theta(s.train_stars))
    model = load_iteration_model(template, prev)
    tr = s.train_stars
    estep_mod.impute(model, s.astrom[tr], s.astrom_err[tr], cfg["estep"], seed=int(cfg["em"]["seed"] + 1000 * k),
                     out_dir=s.cdir / f"iter_{k:03d}" / "estep", model_version=f"iter{k - 1}", progress=True,
                     plx_lower=s.sub_lower(tr), theta_obs=s.sub_theta(tr), theta_names=s.theta_names,
                     shard=tuple(shard))


def _inputs(cfg, run_dir, resume=True):
    """What every step of a run is built from: the data, the star split, the normalisation, the budgets and the
    flow's arch version. `_run` and `estep_shard` share it, so a shard imputes exactly the stars and model the
    driver would."""
    base = Path(cfg["_config_dir"]) if "_config_dir" in cfg else Path(".")
    options = json.loads((base / cfg["options"]).read_text())
    options.pop("best_flow_provenance", None)

    # ---------------- data ----------------
    from deeppot.milkyway.gaia_dataset import keep_sigma_plx
    train_file = base / cfg["data"]["train"]
    with h5py.File(train_file, "r") as f:
        attrs = dict(f["eta"].attrs)
        file_attrs = dict(f.attrs)
        astrom = f["astrom"][:].astype(np.float64)
        astrom_err = f["astrom_errors"][:].astype(np.float64)
        eta_obs = f["eta"][:].astype("f4")
        star_w = f["weights"][:].astype(np.float64) if "weights" in f else np.ones(len(eta_obs))
        keep_sigma = keep_sigma_plx(f)
        # A per-star lower bound on the true parallax, written by the data stage when the
        # sample's membership was decided on another measurement of the same stars.
        plx_lower = f["plx_lower"][:].astype(np.float64) if "plx_lower" in f else None
        theta_names = options["df"].get("theta_names") or None
        theta_obs = None if theta_names is None else utils.read_theta(f, theta_names)
    n_star = len(eta_obs)
    if not np.all(np.isfinite(star_w) & (star_w > 0)):
        raise ValueError(f"{train_file}: every star's weight must be finite and positive")
    weighted = not np.all(star_w == 1.0)
    print(f"{n_star:,} stars from {os.path.normpath(train_file)}"
          + (f"; {int((plx_lower > 0).sum()):,} carry a parallax lower bound" if plx_lower is not None else ""),
          flush=True)
    sub_lower = (lambda idx: None) if plx_lower is None else (lambda idx: plx_lower[idx])
    sub_theta = (lambda idx: None) if theta_obs is None else (lambda idx: theta_obs[idx])
    if theta_obs is not None:
        print(f"  conditioned on theta = {theta_names}", flush=True)

    rng = np.random.default_rng(cfg["em"]["seed"])
    perm = rng.permutation(n_star)
    n_held = int(cfg["em"]["heldout_frac"] * n_star)
    heldout = np.sort(perm[:n_held])
    train_stars = np.sort(perm[n_held:])
    diag = np.sort(rng.choice(train_stars, size=min(cfg["em"]["n_diag_stars"],
                                                    len(train_stars)), replace=False))
    print(f"  {len(train_stars):,} training stars, {n_held:,} held out", flush=True)
    if weighted:
        print(f"  per-star weights: sum {star_w.sum():,.0f} over {n_star:,} stars, max {star_w.max():g}", flush=True)

    # Normalisation, frozen here and reused by every iteration.
    val_frac = options["df"].get("validation_frac", 0.25)
    n_ref_train = int(len(train_stars) * (1.0 - val_frac))
    if weighted:
        x, w = eta_obs[train_stars].astype(np.float64), star_w[train_stars]
        data_mean = np.average(x, axis=0, weights=w).astype("f4")
        data_std = np.sqrt(np.average((x - data_mean) ** 2, axis=0, weights=w)).astype("f4")
        del x
    else:
        data_mean = eta_obs[train_stars].mean(axis=0)
        data_std = eta_obs[train_stars].std(axis=0)
    ref_budget = mstep_mod.reference_budget(options, n_ref_train)
    budget = ref_budget.scaled(cfg["mstep"]["budget_frac"])
    print(f"reference budget {'+'.join(map(str, ref_budget.steps()))} steps; "
          f"EM M-step {'+'.join(map(str, budget.steps()))} "
          f"(x{cfg['mstep']['budget_frac']})", flush=True)

    # A resumed run keeps the vector-field layout its models were trained with: the
    # per-iteration model.eqx files carry no metadata of their own.
    cdir = Path(run_dir) / MODEL_DIR
    arch_version = choose_arch_version(resumed_arch_version(cdir / "models") if resume else None,
                                       options["df"].get("flow_arch_version"), cdir)
    print(f"flow arch_version {arch_version}", flush=True)

    names = dict(locals())
    return SimpleNamespace(**{k: v for k, v in names.items() if k not in ("cfg", "run_dir", "resume", "f")})


def _run(cfg, run_dir, resume):
    s = _inputs(cfg, run_dir, resume)
    base, options, train_file, attrs, theta_names = s.base, s.options, s.train_file, s.attrs, s.theta_names
    file_attrs = s.file_attrs
    astrom, astrom_err, eta_obs, n_star, sub_lower, sub_theta = (s.astrom, s.astrom_err, s.eta_obs, s.n_star,
                                                                 s.sub_lower, s.sub_theta)
    star_w, weighted = s.star_w, s.weighted
    train_stars, heldout, diag, n_held = s.train_stars, s.heldout, s.diag, s.n_held
    data_mean, data_std, ref_budget, budget = s.data_mean, s.data_std, s.ref_budget, s.budget
    cdir, arch_version = s.cdir, s.arch_version

    # ---------------- fixed evaluation set ----------------
    eval_path = run_dir / "eval_set.h5"
    if eval_path.exists() and resume:
        with h5py.File(eval_path, "r") as f:
            eval_set = {"eta": f["eta"][:], "index": f["index"][:],
                        "truth": {k[6:]: f[k][:] for k in f if k.startswith("truth_")}}
            if theta_names is not None:
                eval_set["theta"] = utils.read_theta(f, theta_names)
    else:
        eval_set = metrics_mod.make_eval_set(
            base / cfg["data"]["truth_test"], cfg["eval"]["n_points"],
            seed=cfg["eval"]["seed"], cone=attrs,
            grad_batch_size=cfg["eval"]["grad_batch_size"], theta_names=theta_names)
        with h5py.File(eval_path, "w") as f:
            f.create_dataset("eta", data=eval_set["eta"])
            f.create_dataset("index", data=eval_set["index"])
            for k, v in eval_set["truth"].items():
                f.create_dataset(f"truth_{k}", data=v)
            if "theta" in eval_set:
                utils.save_theta(f, eval_set["theta"], theta_names)
    print(f"evaluation set: {len(eval_set['eta']):,} points"
          f"{' with truth' if eval_set['truth'] else ''}", flush=True)

    utils.write_metadata({**deeppot.provenance(), "config": cfg, "flow_arch_version": arch_version,
                          "train_file": str(train_file), "n_star": n_star,
                          "n_heldout": int(n_held), "n_diag": int(len(diag)),
                          "star_weights": {"weighted": bool(weighted), "sum": float(star_w.sum()),
                                           "max": float(star_w.max())},
                          "data_mean": data_mean.tolist(), "data_std": data_std.tolist(),
                          "reference_budget": [ref_budget.spatial, ref_budget.velocity],
                          "em_budget": [budget.spatial, budget.velocity],
                          **({"theta_names": theta_names,
                              "theta_budgets": [ref_budget.theta, budget.theta]} if theta_names else {})},
                         run_dir / "provenance.json")

    floor = reference_scores(cfg, base, run_dir, eval_set, cfg["eval"]["grad_batch_size"])

    # What the DF figures are drawn against. Loaded once.
    refs = None
    if cfg["metrics"]["plots"]:
        from deeppot.denoising import plots as plots_mod
        truth_test = cfg["data"].get("truth_test")
        reference = cfg["data"].get("reference_samples")
        density = cfg["data"].get("density_reference")     # x0 on a mock, see load_references
        refs = plots_mod.load_references(train_file, base / truth_test if truth_test else None,
                                         base / reference if reference else None,
                                         base / density if density else None,
                                         keep_cap=float(cfg["mstep"]["keep_weight_cap"])
                                         if cfg["mstep"]["keep_weights"] else None)

    history = run_dir / "history.jsonl"
    d_obs = np.linalg.norm(eta_obs[train_stars][:, :3].astype(np.float64), axis=1)
    template = model = None

    for k in range(cfg["em"]["n_iterations"] + 1):
        idir = cdir / f"iter_{k:03d}"
        idir.mkdir(parents=True, exist_ok=True)
        mpath = idir / "model.eqx"
        timer = utils.TimeLogger()

        # ---- build or restore the model we start this iteration from ----
        if model is None:
            model = build_model(options, data_mean, data_std, cdir / "models",
                                cfg["em"]["model_seed"], arch_version, sub_theta(train_stars))
            template = model
        if mpath.exists() and resume:
            model = load_iteration_model(template, mpath)
            print(f"[iter {k}] resumed from {mpath}", flush=True)
            imp_summary = None
            if (idir / "estep" / "manifest.json").exists():
                imp_summary = json.loads((idir / "estep" / "manifest.json").read_text())["summary"]
        else:
            # ---- E-step (iteration 0 has none: it is the fit to the observed data) ----
            if k == 0:
                imp = observed_imputation(eta_obs[train_stars], sub_theta(train_stars))
                imp.star_id[:] = train_stars
                imp.w = imp.w * star_w[imp.star_id]
                imp_summary = None
            else:
                timer.start("E-step")
                imp = estep_mod.impute(
                    model, astrom[train_stars], astrom_err[train_stars], cfg["estep"],
                    seed=int(cfg["em"]["seed"] + 1000 * k),
                    out_dir=idir / "estep", model_version=f"iter{k - 1}",
                    time_logger=timer, progress=False, plx_lower=sub_lower(train_stars),
                    theta_obs=sub_theta(train_stars), theta_names=theta_names)
                imp.star_id[:] = train_stars[imp.star_id]
                imp.w = imp.w * star_w[imp.star_id]
                timer.stop("E-step")
                imp_summary = imp.summary()
                if cfg["mstep"]["keep_weights"]:
                    imp_summary.update(keep_weights(imp, s.keep_sigma, file_attrs,
                                                    float(cfg["mstep"]["keep_weight_cap"])))
                print(f"[iter {k}] E-step: {imp_summary}", flush=True)

            # ---- M-step ----
            # A cold M-step throws the previous iteration away and fits from a fresh
            # initialisation, which needs the FULL tuned budget, not a fraction of it. It
            # costs about five times as much per iteration. It is here to test whether the
            # over-sharpening at low noise comes from EM or from training the same flow for
            # longer and longer -- see `6_warm_start/`.
            cold = k > 0 and not cfg["mstep"]["warm_start"]
            if cold:
                model = build_model(options, data_mean, data_std, cdir / "models",
                                    int(cfg["em"]["model_seed"]) + k, arch_version, sub_theta(train_stars))
            timer.start("M-step")
            model, report, loss_history = mstep_mod.fit(
                model, imp, options, ref_budget if (k == 0 or cold) else budget,
                data_mean, data_std,
                key=jax.random.fold_in(jax.random.key(cfg["em"]["model_seed"]), k),
                val_frac_stars=cfg["mstep"]["val_frac_stars"], time_logger=timer)
            timer.stop("M-step")
            save_iteration_model(model, mpath)
            (idir / "loss.json").write_text(json.dumps(loss_history) + "\n")
            (idir / "mstep_report.json").write_text(json.dumps(report.as_dict(), indent=2) + "\n")
            print(f"[iter {k}] M-step: {report.as_dict()}", flush=True)

        # ---- draws from the model: the DF figures, the blur check, and the plateau metrics ----
        spath = idir / "samples.npy"
        if not spath.exists():
            samples, n_capped = sample_model(
                model, int(cfg["metrics"]["n_model_samples"]), seed=int(cfg["em"]["seed"]),
                max_steps=int(cfg["estep"]["ode_max_steps"]))
            np.save(spath, samples)
            print(f"[iter {k}] saved {len(samples):,} model samples "
                  f"({n_capped} dropped at the ODE step cap)", flush=True)

        # ---- metrics ----
        mfile = idir / "metrics.json"
        if mfile.exists() and resume:
            rec = metrics_mod.migrate(json.loads(mfile.read_text()))
        else:
            timer.start("metrics")
            lnf, dlnf, lnp, dlnp = metrics_mod.model_scores(
                model, eval_set["eta"], cfg["eval"]["grad_batch_size"], theta=eval_set.get("theta"))
            rec = {"iteration": k, "estep": imp_summary}
            if eval_set["truth"]:
                rec["truth_metrics"] = tm = metrics_mod.truth_metrics(
                    eval_set, lnf, dlnf, lnp, dlnp, floor, shells=cfg["eval"]["shells_kpc"])
                if "error_over_floor_mean" in tm.get("grad_lnp", {}):
                    print(f"[iter {k}] truth: error/floor {tm['grad_lnp']['error_over_floor_mean']:.3f}"
                          + "".join(f", {s} {v['error_over_floor_mean']:.3f} ({v['n_points']} points)"
                                    for s, v in tm.get("grad_lnp_shells", {}).items()
                                    if "error_over_floor_mean" in v), flush=True)
            np.save(idir / "dlnp_eval.npy", dlnp.astype("f4"))
            np.save(idir / "dlnf_eval.npy", dlnf.astype("f4"))

            # Truth-free quantities, the ones `selection` reads. The posterior variance uses
            # a FIXED star subset and a FIXED proposal seed, so common random numbers make
            # its change between iterations model change rather than sampling noise. That is
            # why the training E-step above may use fresh draws: they stop the flow locking
            # onto a fixed set of imputed points.
            diag_imp = estep_mod.impute(
                model, astrom[diag], astrom_err[diag], cfg["estep"],
                seed=int(cfg["em"]["seed"] + 7), out_dir=None,
                model_version=f"iter{k}", progress=False, plx_lower=sub_lower(diag),
                theta_obs=sub_theta(diag), theta_names=theta_names)
            held_imp = estep_mod.impute(
                model, astrom[heldout], astrom_err[heldout], cfg["estep"],
                seed=int(cfg["em"]["seed"] + 11), out_dir=None,
                model_version=f"iter{k}", progress=False, plx_lower=sub_lower(heldout),
                theta_obs=sub_theta(heldout), theta_names=theta_names)
            d_model = np.linalg.norm(np.load(spath)[:, :3].astype(np.float64), axis=1)
            prev_samples = cdir / f"iter_{k - 1:03d}" / "samples.npy"
            prev_grad = cdir / f"iter_{k - 1:03d}" / "dlnp_eval.npy"
            free = {
                "v_k": _mean(diag_imp.post_var_plx[diag_imp.ok], star_w[diag][diag_imp.ok], weighted),
                "diag_ess_median": float(np.median(diag_imp.ess[diag_imp.ok])),
                # A star with no finite draw has log evidence -inf; one would sink the mean.
                "heldout_log_evidence": _mean(held_imp.log_evidence[held_imp.ok], star_w[heldout][held_imp.ok],
                                              weighted),
                "w1_to_data": metrics_mod.w1_distance(d_model, d_obs,
                                                      weights_b=star_w[train_stars] if weighted else None),
                # How sharp the model is, per component. `selection.control_drift` reads
                # the two the E-step never moves.
                "grad_lnp_magnitude": metrics_mod.gradient_magnitude(eval_set["eta"], dlnp),
            }
            if k > 0 and prev_samples.exists():
                free["w1_to_prev_iter"] = metrics_mod.w1_distance(
                    d_model, np.linalg.norm(np.load(prev_samples)[:, :3].astype(np.float64), axis=1))
            if k > 0 and prev_grad.exists():
                free["grad_lnp_to_prev_iter"] = metrics_mod.gradient_difference(
                    eval_set["eta"], dlnp, np.load(prev_grad))
            rec["truth_free_metrics"] = free
            timer.stop("metrics")
            rec["seconds"] = dict(timer.times)
            mfile.write_text(json.dumps(rec, indent=2) + "\n")
            print(f"[iter {k}] free metrics: "
                  + ", ".join(f"{a} {b:.4g}" for a, b in free.items() if not isinstance(b, dict)),
                  flush=True)
        _append_history(history, rec, k)

        # ---- blur consistency: the one check made against the DATA, not another model ----
        every = int(cfg["metrics"].get("blur_consistency_every", 0))
        bc_file = idir / "blur_consistency.json"
        if every and k % every == 0 and not bc_file.exists():
            bc = metrics_mod.blur_consistency(np.load(spath).astype(np.float64),
                                              astrom, astrom_err, eta_obs)
            bc_file.write_text(json.dumps(bc, indent=2, default=float) + "\n")
            print(f"[blur iter {k}] max overshoot vs what the data allow: "
                  f"{bc['max_overshoot']:+.1%}", flush=True)

        if refs is not None:
            _plot(run_dir, k, refs)

    print(f"\ndone. history: {history}", flush=True)
    return run_dir
