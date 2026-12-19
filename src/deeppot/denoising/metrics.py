"""Metrics that decide which EM iteration to keep.

EM deconvolution is ill-posed: the observed-data likelihood keeps rising while the
deconvolved DF over-sharpens, so the likelihood family is useless for choosing an
iteration. What follows is organised in three tiers.

Tier 1 selects, and needs no truth: how far the model still moves per iteration, and how
far it has moved from the data. `plateau` in `selection` reads them.

Tier 2 falsifies: `blur_consistency` compares the model against the data through the known
noise kernel.

Tier 3 is truth, available on the mock only, and is what Tiers 1 and 2 are judged against.
Gradient errors are reported component by component in heliocentric directions, and divided
by the error of a flow trained on the same stars WITHOUT noise: that floor is what any
model of this catalogue is up against. A ratio of 1.1 means 10% worse than that flow. They
are also read in distance shells (`eval.shells_kpc`): the parallax blur grows as d^2, so a
whole-volume median, which the near stars dominate, dilutes what denoising does far out.

There is deliberately no potential here. An earlier version projected score errors onto a
CBE residual using an assumed flat rotation curve and a frame with no solar motion. The mock
has no known potential, so that projection weighted the errors by an invented field and was
dropped.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from deeppot import astrometry, flow_sampling, utils

# Projected distance from the Sun to the Galactic axis in the x-y plane.
R0_KPC = 8.277

NO_CUT = {"has_spatial_cut": False}


# ----------------------------------------------------------------------------------------
# Tier 1: what moves, without truth
# ----------------------------------------------------------------------------------------
N_QUANTILES = 512


def w1_distance(a, b, n_quantiles=N_QUANTILES, weights_b=None):
    """1-Wasserstein distance between two 1D samples, from their quantiles. Units of a.

    The mean distance points must move to turn one distribution into the other. Used on the
    heliocentric distance of the model's own draws: against the observed catalogue it says
    how far denoising has taken the model from the data, and against the previous
    iteration's draws it says how much the last iteration changed.
    """
    q = (np.arange(n_quantiles) + 0.5) / n_quantiles
    qb = (np.quantile(np.asarray(b), q) if weights_b is None
          else np.quantile(np.asarray(b), q, weights=np.asarray(weights_b), method="inverted_cdf"))
    return float(np.mean(np.abs(np.quantile(np.asarray(a), q) - qb)))


# ----------------------------------------------------------------------------------------
# Evaluating a model
# ----------------------------------------------------------------------------------------
def model_scores(model, eta, grad_batch_size=2048, theta=None):
    """(lnf, dlnf_deta, lnp, dlnp_deta) at fixed points, with the spatial cut off.

    Hold `grad_batch_size` fixed across anything you compare: `log_prob` is an adaptive ODE
    solve and its answer shifts by about the solver tolerance when the batching changes.
    `theta` (n, d) are the points' labels for a flow conditioned on θ; the scores are then
    at fixed θ.
    """
    lnf, dlnf, lnp, dlnp = flow_sampling.calculate_log_prob_and_derivatives(
        np.asarray(eta, dtype="f4"), [model], [NO_CUT], grad_batch_size=grad_batch_size,
        theta=theta)
    return lnf[0], dlnf[0], lnp[0], dlnp[0]


def make_eval_set(truth_file, n_points, seed=0, cone=None, grad_batch_size=2048, theta_names=None):
    """A fixed evaluation sample, drawn once and reused for every iteration and chain.

    Built from the held-out truth file so it carries exact `log f`, `log p` and both
    scores for free, and is model-independent. In production there is no such file and the
    equivalent set is drawn from the iteration-0 flow; nothing downstream cares which,
    except that `truth` is then absent.

    The size is rounded down to a multiple of `grad_batch_size` so batch composition, and
    with it the ODE solver's answer, is identical at every evaluation.

    With `theta_names` the set also carries the points' labels θ. A truth file's scores
    are of the θ-marginal DF unless the file says otherwise (attr `truth_given_theta` set to
    its θ names), and a θ-conditioned model is not compared with marginal scores: they are
    then left out.
    """
    import h5py
    with h5py.File(truth_file, "r") as f:
        attrs = dict(f["eta"].attrs)
        eta = f["eta"][:]
        truth = {k: f[k][:] for k in ("lnf", "lnp", "dlnf_deta", "dlnp_deta") if k in f}
        theta = None
        if theta_names:
            theta = utils.read_theta(f, theta_names)
            given = [str(n) for n in np.atleast_1d(f.attrs.get("truth_given_theta", []))]
            if truth and given != list(theta_names):
                print(f"  {truth_file}: its truth scores are not conditioned on {list(theta_names)}; "
                      "the truth metrics are skipped", flush=True)
                truth = {}
    inside = utils.get_index_of_points_inside_attrs(eta, cone or attrs)
    idx = np.flatnonzero(inside)
    n = min(n_points, len(idx))
    n -= n % grad_batch_size
    pick = np.random.default_rng(seed).choice(idx, size=n, replace=False)
    pick.sort()
    out = {"eta": eta[pick], "index": pick,
           "truth": {k: v[pick] for k, v in truth.items()}}
    if theta is not None:
        out["theta"] = theta[pick]
    return out


# ----------------------------------------------------------------------------------------
# Tier 2: falsification
# ----------------------------------------------------------------------------------------
def blur_consistency(model_eta, obs_astrom, obs_err, obs_eta, n_bins=3, n_k=40,
                     k_max=None, floor_factor=5.0):
    """Does the model claim more fine structure than the data support? A DIAGNOSTIC.

    Two statements, and they are not equally trustworthy.

    **The variance budget (k -> 0) is exact and is the one to read.** In parallax space the
    noise is additive Gaussian with a known sigma, so

        Var(observed) = Var(truth) + mean(sigma^2)

    holds identically. `var_budget_ratio` = (Var(model) + mean sigma^2) / Var(observed) is
    therefore 1 for a correctly deconvolved model, above 1 if the model is still too broad
    (under-deconvolved) and below 1 if it has over-sharpened. Measured on this test case:
    1.00 for the stars' own clean parallaxes, 1.005 (x1) to 1.079 (x4) for the noised
    sample. Correct sign, correct magnitude.

    **The characteristic-function part is NOT calibrated here.** Fourier-transforming the
    convolution gives `chi_obs(k) = chi_true(k) * K(k)` with `K(k) = mean exp(-sigma^2
    k^2/2)`, so `chi_obs / K` should be a model-free estimate of the truth. Three measured
    problems stop that being a decision input on this data:

    1. *Little lever.* The kernel barely departs from 1 before the parallax signal runs
       out. `lever` = max(1/K) over the trusted range is 1.3 unstratified and 2.4
       stratified at x1. A check with lever 1.3 cannot see deconvolution.
    2. *The observed sample is truncated.* The test data drop stars whose parallax goes
       non-positive at any rung, so at x4 the observed sample is a truncated convolution
       and the identity does not hold. The same stars' own clean parallaxes fail the check
       at z = 13 there, with no model involved.
    3. *Bin assignment biases the model side.* Independent model draws take their sigma
       from a nearest real neighbour, which puts them in a slightly different
       subpopulation than the observed stars of that bin (variance ratio 0.80-0.88 for
       draws from the truth flow itself).

    So: read `var_budget_ratio`, treat `max_z` as a flag to investigate rather than a
    threshold to act on, and always read `lever` beside it. Making the CF part quantitative
    needs untruncated data or a truncation-aware kernel.

    STRATIFICATION. The identity assumes sigma is independent of position. Binning by
    sigma restores it where that fails, and the bin label is the catalogue's REPORTED
    sigma, never something measured from the noise, so it adds no Eddington bias. On this
    test case the sigma-parallax correlation is 0.019, i.e. stratification is unnecessary
    and its only effect is problem 3 above -- so `n_bins=1` is the better choice here.
    `sigma_parallax_correlation` is returned so the regime is visible rather than assumed.
    """
    model_astrom = astrometry.eta_to_astrometry(np.asarray(model_eta, dtype=np.float64))
    _, idx = cKDTree(np.asarray(obs_eta)).query(np.asarray(model_eta), k=1, workers=-1)
    sig_model = obs_err[idx, 2]
    sig_obs = obs_err[:, 2]

    edges = np.quantile(sig_obs, np.linspace(0, 1, n_bins + 1))
    which_obs = np.clip(np.digitize(sig_obs, edges[1:-1]), 0, n_bins - 1)
    which_mod = np.clip(np.digitize(sig_model, edges[1:-1]), 0, n_bins - 1)

    out = []
    for b in range(n_bins):
        o = obs_astrom[which_obs == b, 2]
        s = sig_obs[which_obs == b]
        m = model_astrom[which_mod == b, 2]
        if len(o) < 100 or len(m) < 100:
            continue
        kmax = k_max or 4.0 * np.sqrt(np.log(max(len(o), 10))) / np.median(s)
        k = np.linspace(kmax / n_k, kmax, n_k)
        chi_obs = np.abs(np.exp(1j * k[:, None] * o[None, :]).mean(axis=1))
        chi_mod = np.abs(np.exp(1j * k[:, None] * m[None, :]).mean(axis=1))
        K = np.exp(-0.5 * (s[None, :] * k[:, None]) ** 2).mean(axis=1)

        # A characteristic function estimated from n samples has a noise floor of about
        # 1/sqrt(n) in each component, so |chi| plateaus there instead of decaying to
        # zero. Past that point BOTH curves are noise and their ratio is meaningless.
        # The binding constraint is therefore the SIGNAL, not the kernel: gating on
        # `K > floor` alone (the obvious-looking choice) admits a range where chi_obs has
        # already died, and the check then reports enormous spurious overshoots.
        floor_o = floor_factor / np.sqrt(len(o))
        floor_m = floor_factor / np.sqrt(len(m))
        trusted = (chi_obs > floor_o) & (chi_mod > floor_m) & (K > 0.05)

        chi_target = np.where(trusted, chi_obs / np.maximum(K, 1e-30), np.nan)
        over = (chi_mod - chi_target) / np.maximum(chi_target, 1e-6)

        # Report the overshoot in units of its OWN error, not as a bare fraction. Both
        # curves are sample estimates with a ~1/sqrt(2n) error per component, and dividing
        # by K amplifies the observed side's. Taking a max of the bare ratio over many k
        # then reports the worst fluctuation rather than the worst disagreement -- checked
        # against a case with no disagreement at all (the stars' own clean parallaxes),
        # which produced a spurious +33%.
        err_mod = 1.0 / np.sqrt(2.0 * len(m))
        err_tgt = (1.0 / np.sqrt(2.0 * len(o))) / np.maximum(K, 1e-30)
        z = (chi_mod - chi_target) / np.sqrt(err_mod ** 2 + err_tgt ** 2)
        # How much deconvolution this bin can actually see. If the kernel has barely
        # departed from 1 before the signal runs out, the check has no power here and the
        # overshoot number should not be read as evidence either way.
        lever = float(1.0 / K[trusted].min()) if trusted.any() else 1.0
        out.append({
            "bin": b, "n_obs": int(len(o)), "n_model": int(len(m)),
            "sigma_median": float(np.median(s)),
            "k": k.tolist(), "K": K.tolist(), "trusted": trusted.tolist(),
            "chi_obs": chi_obs.tolist(), "chi_model": chi_mod.tolist(),
            "chi_target": chi_target.tolist(),
            "max_overshoot": float(np.nanmax(over)) if trusted.any() else float("nan"),
            "max_z": float(np.nanmax(z)) if trusted.any() else float("nan"),
            "k_trust_max": float(k[trusted].max()) if trusted.any() else float("nan"),
            "lever": lever,
            # The k -> 0 version of the same statement, and exact at any noise level.
            "var_obs": float(np.var(o)),
            "var_model_blurred": float(np.var(m) + np.mean(s ** 2)),
        })
    worst = [r["max_overshoot"] for r in out if np.isfinite(r["max_overshoot"])]
    zs = [r["max_z"] for r in out if np.isfinite(r["max_z"])]
    levers = [r["lever"] for r in out]
    return {"bins": out,
            "sigma_parallax_correlation": float(np.corrcoef(obs_err[:, 2],
                                                            obs_astrom[:, 2])[0, 1]),
            "max_overshoot": float(max(worst)) if worst else float("nan"),
            "max_z": float(max(zs)) if zs else float("nan"),
            "max_lever": float(max(levers)) if levers else 1.0,
            "var_budget_ratio": float(np.mean([r["var_model_blurred"] / r["var_obs"]
                                               for r in out])) if out else float("nan")}


# ----------------------------------------------------------------------------------------
# Tier 3: truth (mock only)
# ----------------------------------------------------------------------------------------
def truth_metrics(eval_set, lnf, dlnf, lnp, dlnp, floor=None, shells=()):
    """Agreement with the exact truth, in the terms the potential fit consumes.

    Two families, named for what they hold. `grad_lnp` and `grad_lnf` are the gradient
    fields, split by `heliocentric_components` and reported per component. `lnp` and `lnf`
    are the log-densities themselves.

    Both families use the same four names, so they can be read side by side:

        median_abs_error        median |model - truth|
        floor_median_abs_error  the same for the zero-noise flow
        error_over_floor        the ratio. 1.0 is as good as a model of this catalogue
                                gets; 1.1 is 10% worse
        median_abs_truth        median |truth|, the scale those errors live on

    `floor` is the same four arrays for a flow trained on the same stars WITHOUT noise.
    Without it the errors are still written, just not normalised.

    `shells` is a list of (lo, hi) heliocentric distances in kpc. For each, `grad_lnp` is
    repeated on the points with lo <= d < hi, under `grad_lnp_shells`, keyed "<lo>-<hi>kpc"
    (`shell_errors`).
    """
    t, eta, out = eval_set["truth"], eval_set["eta"], {}
    for name, key, pred in (("grad_lnp", "dlnp", dlnp), ("grad_lnf", "dlnf", dlnf)):
        if key + "_deta" in t:
            out[name] = gradient_errors(eta, pred, t[key + "_deta"],
                                        None if floor is None else floor[key])
    for key, pred in (("lnf", lnf), ("lnp", lnp)):
        if key in t:
            out[key] = density_errors(pred, t[key],
                                      None if floor is None else floor[key])
    if shells and "dlnp_deta" in t:
        out["grad_lnp_shells"] = shell_errors(eta, dlnp, t["dlnp_deta"],
                                              None if floor is None else floor["dlnp"], shells)
    return out


MIN_SHELL_POINTS = 20       # a median over fewer points is noise; such a shell is skipped


def shell_key(lo, hi):
    return f"{float(lo):g}-{float(hi):g}kpc"


def shell_errors(eta, score, truth_score, floor_score, shells):
    """`gradient_errors` on the points of each distance shell lo <= d < hi, plus `n_points`.

    d is the point's heliocentric distance. The evaluation points are truth draws, so this
    is the TRUE distance, not a measured one.
    """
    eta = np.asarray(eta)
    d = np.linalg.norm(eta[:, :3].astype(np.float64), axis=1)
    out = {}
    for lo, hi in shells:
        k = (d >= lo) & (d < hi)
        if k.sum() < MIN_SHELL_POINTS:
            continue
        g = gradient_errors(eta[k], np.asarray(score)[k], np.asarray(truth_score)[k],
                            None if floor_score is None else np.asarray(floor_score)[k])
        out[shell_key(lo, hi)] = {"n_points": int(k.sum()), **g}
    return out


def fill_shells(record, eval_set, dlnp, floor_dlnp, shells):
    """Add to `record` the shells its `truth_metrics` lack, from stored arrays.

    A shell already in the record is kept, so a number measured during the run is never
    replaced. Returns True when something was added.
    """
    t = record.get("truth_metrics")
    if not shells or not isinstance(t, dict) or "dlnp_deta" not in eval_set["truth"]:
        return False
    have = t.get("grad_lnp_shells", {})
    missing = [s for s in shells if shell_key(*s) not in have]
    new = missing and shell_errors(eval_set["eta"], dlnp, eval_set["truth"]["dlnp_deta"],
                                   floor_dlnp, missing)
    if not new:
        return False
    t["grad_lnp_shells"] = {**have, **new}
    return True


def density_errors(lnq, truth, floor_lnq=None):
    """Errors of a log-density, named to match `gradient_errors`.

    `median_error` is the signed median: a constant offset there is a normalisation error,
    which shifts nothing in the score and so costs the potential fit nothing.
    `error_spread_1sigma` is half the 16-84 percentile range of the signed error, i.e. a
    robust 1 sigma scatter -- the part that is not a constant offset.
    `kl_truth_to_model` is mean(truth - model), the KL divergence from truth to model in
    nats when both are normalised. It is what a likelihood comparison would report.
    """
    d = np.asarray(lnq) - np.asarray(truth)
    out = {"median_abs_error": float(np.nanmedian(np.abs(d)))}
    if floor_lnq is not None:
        fd = np.asarray(floor_lnq) - np.asarray(truth)
        out["floor_median_abs_error"] = float(np.nanmedian(np.abs(fd)))
        out["error_over_floor"] = float(out["median_abs_error"]
                                        / max(out["floor_median_abs_error"], 1e-30))
    out["median_error"] = float(np.nanmedian(d))
    out["error_spread_1sigma"] = float(0.5 * (np.nanpercentile(d, 84)
                                              - np.nanpercentile(d, 16)))
    out["kl_truth_to_model"] = float(np.nanmean(-d))
    return out


# ----------------------------------------------------------------------------------------
# Gradient accuracy, component by component
# ----------------------------------------------------------------------------------------
GRADIENT_COMPONENTS = ("pos_r", "pos_l", "pos_b", "vel_r", "vel_l", "vel_b")


def heliocentric_components(eta, score):
    """Split a 6D gradient d/d eta into heliocentric directions.

    The unit vectors are radial from the Sun (r) and the sky directions of increasing l and
    increasing b. They are applied to the position part, giving d/dr and the two transverse
    derivatives, and to the velocity part, giving d/dv_los, d/dv_l and d/dv_b. Radial is the
    direction parallax noise acts along. Returns (n, 6) in GRADIENT_COMPONENTS order.
    """
    eta, score = np.asarray(eta, dtype=np.float64), np.asarray(score, dtype=np.float64)
    x = eta[:, :3]
    d = np.maximum(np.linalg.norm(x, axis=1), 1e-12)
    l = np.arctan2(x[:, 1], x[:, 0])
    b = np.arcsin(np.clip(x[:, 2] / d, -1.0, 1.0))
    e_r = x / d[:, None]
    e_l = np.stack([-np.sin(l), np.cos(l), np.zeros_like(l)], axis=1)
    e_b = np.stack([-np.sin(b) * np.cos(l), -np.sin(b) * np.sin(l), np.cos(b)], axis=1)
    pos, vel = score[:, :3], score[:, 3:]
    return np.stack([(pos * e).sum(axis=1) for e in (e_r, e_l, e_b)]
                    + [(vel * e).sum(axis=1) for e in (e_r, e_l, e_b)], axis=1)


def gradient_difference(eta, score_a, score_b):
    """Median |a - b| per component: one unit for errors and for iteration-to-iteration steps."""
    diff = heliocentric_components(eta, np.asarray(score_a) - np.asarray(score_b))
    return dict(zip(GRADIENT_COMPONENTS, np.median(np.abs(diff), axis=0).tolist()))


def gradient_magnitude(eta, score):
    """Median |gradient| per component: how sharp the model is. Needs no truth.

    A model that over-sharpens puts more structure into `ln p`, so every component of its
    score grows. This is the only cheap statistic that SEES that. The 1D marginals do not:
    on the 6D mock at Gaia's noise, W1 to truth in d, b and v_b is flat or improving from iteration 2 to 20
    while these magnitudes grow by 12%, 156% and 469% in pos_r, pos_b and pos_l.

    The two transverse position components are the useful ones, because the E-step never
    moves l or b -- parallax error moves d and rescales v_l and v_b, radial-velocity error
    moves v_los. Sharpening THERE cannot have come from deconvolution. `selection`'s
    `control_drift` rule reads exactly that.
    """
    return dict(zip(GRADIENT_COMPONENTS,
                    np.median(np.abs(heliocentric_components(eta, score)),
                              axis=0).tolist()))


def gradient_errors(eta, score, truth_score, floor_score=None):
    """Median absolute error of a gradient field per component, and its ratio to a floor.

    A per-point relative error |a - t| / |t| does not work: the true gradient passes through
    zero. So the error is compared with the error of `floor_score` at the same points: the
    flow trained on the same number of stars without noise. A ratio of 1.1 means 10% worse
    than that flow. A model fitted to noisy data should not go below 1 by more than noise.

    `median_abs_truth` is the size of the true gradient in the same component. It is context
    for the error, not a divisor. It explains the large spread between components on this
    test case: the survey is a 3 degree cone, 3.8 kpc long and 0.4 kpc across, so the two
    transverse components (pos_l, pos_b) have a ten times shorter lever arm than the line of
    sight and the flow errs by most of the signal there. The floor flow does the same, which
    is why `error_over_floor` is the number to compare iterations on.
    """
    out = {"median_abs_error": gradient_difference(eta, score, truth_score)}
    if floor_score is not None:
        floor = gradient_difference(eta, floor_score, truth_score)
        out["floor_median_abs_error"] = floor
        out["error_over_floor"] = {c: out["median_abs_error"][c] / max(floor[c], 1e-30)
                                   for c in GRADIENT_COMPONENTS}
        out["error_over_floor_mean"] = float(np.mean(list(out["error_over_floor"].values())))
    out["median_abs_truth"] = dict(zip(
        GRADIENT_COMPONENTS,
        np.median(np.abs(heliocentric_components(eta, truth_score)), axis=0).tolist()))
    return out


# ----------------------------------------------------------------------------------------
# Schema migration
# ----------------------------------------------------------------------------------------
RENAMES = {"truth": "truth_metrics", "free": "truth_free_metrics"}
RENAMES_TRUTH = {"dlnp": "grad_lnp", "dlnf": "grad_lnf"}
RENAMES_DENSITY = {"median_abs": "median_abs_error", "median": "median_error",
                   "spread": "error_spread_1sigma",
                   "median_abs_over_floor": "error_over_floor"}
RENAMES_FREE = {"w1_step": "w1_to_prev_iter", "grad_step": "grad_lnp_to_prev_iter"}


def migrate(record):
    """Rename the metric keys of a record written before the current names. Returns a copy.

    Runs cost hours and are not in git, so their `metrics.json` is never rewritten. Old
    records are renamed on the way in instead, and anything already current passes through.
    """
    out = {RENAMES.get(k, k): v for k, v in record.items()}
    t = out.get("truth_metrics")
    if isinstance(t, dict):
        t = {RENAMES_TRUTH.get(k, k): v for k, v in t.items()}
        for key in ("lnf", "lnp"):
            if isinstance(t.get(key), dict):
                t[key] = {RENAMES_DENSITY.get(k, k): v for k, v in t[key].items()}
        out["truth_metrics"] = t
    f = out.get("truth_free_metrics")
    if isinstance(f, dict):
        out["truth_free_metrics"] = {RENAMES_FREE.get(k, k): v for k, v in f.items()}
    return out


GRAD_ORDER = ("median_abs_error", "floor_median_abs_error", "error_over_floor",
              "error_over_floor_mean", "median_abs_truth")
DENSITY_ORDER = ("median_abs_error", "floor_median_abs_error", "error_over_floor",
                 "median_error", "error_spread_1sigma", "kl_truth_to_model")


def _ordered(d, order):
    return {k: d[k] for k in order if k in d} | {k: v for k, v in d.items() if k not in order}


def remake(run_dir, chain="full", shells=None):
    """Rewrite a finished run's `metrics.json` files with the current key names.

    Renames, then fills in what the old schema did not store but the new one can derive:
    the density floor error (from the ratio it did store), from `eval_set.h5` the size of
    the true gradient per component, and from each iteration's `dlnp_eval.npy` the
    distance-shell errors it lacks (`fill_shells`). `shells` names them; None reads
    `eval.shells_kpc` from the run's provenance.json. Nothing is recomputed from a model, so
    this needs no GPU and cannot change a measured number. Running it twice changes nothing
    the second time.

    `history.jsonl` is rebuilt from the rewritten files, but only when it holds exactly the
    iterations on disk. If it does not, the file is left alone and the caller is told.
    """
    import h5py
    run_dir = Path(run_dir)
    if shells is None:
        prov = run_dir / "provenance.json"
        shells = (json.loads(prov.read_text()).get("config", {}).get("eval", {})
                  .get("shells_kpc", []) if prov.exists() else [])
    truth_grad, eta, eval_set = {}, None, None
    eval_path = run_dir / "eval_set.h5"
    if eval_path.exists():
        with h5py.File(eval_path, "r") as f:
            eta = f["eta"][:]
            eval_set = {"eta": eta, "truth": {k[6:]: f[k][:] for k in f if k.startswith("truth_")}}
        for name, key in (("grad_lnp", "dlnp_deta"), ("grad_lnf", "dlnf_deta")):
            if key in eval_set["truth"]:
                truth_grad[name] = dict(zip(GRADIENT_COMPONENTS, np.median(
                    np.abs(heliocentric_components(eta, eval_set["truth"][key])),
                    axis=0).tolist()))
    ref_path = run_dir / "eval_reference.npz"
    floor_dlnp = np.load(ref_path)["dlnp"] if ref_path.exists() else None

    written, records = [], {}
    for mfile in sorted((run_dir / "chains" / chain).glob("iter_*/metrics.json")):
        rec = migrate(json.loads(mfile.read_text()))
        t = rec.get("truth_metrics")
        if isinstance(t, dict):
            for name in ("grad_lnp", "grad_lnf"):
                if isinstance(t.get(name), dict):
                    if name in truth_grad:
                        t[name].setdefault("median_abs_truth", truth_grad[name])
                    t[name] = _ordered(t[name], GRAD_ORDER)
            for name in ("lnf", "lnp"):
                b = t.get(name)
                if isinstance(b, dict):
                    if "floor_median_abs_error" not in b and b.get("error_over_floor"):
                        b["floor_median_abs_error"] = (b["median_abs_error"]
                                                       / b["error_over_floor"])
                    t[name] = _ordered(b, DENSITY_ORDER)
        gfile = mfile.parent / "dlnp_eval.npy"
        if eta is not None and gfile.exists():
            dlnp = np.load(gfile)
            rec.setdefault("truth_free_metrics", {}).setdefault(
                "grad_lnp_magnitude", gradient_magnitude(eta, dlnp))
            fill_shells(rec, eval_set, dlnp, floor_dlnp, shells)
        tmp = mfile.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n")
        tmp.replace(mfile)
        written.append(mfile)
        records[rec["iteration"]] = rec

    hfile = run_dir / "history.jsonl"
    rebuilt = False
    if hfile.exists():
        on_disk = set(records)
        in_hist = {json.loads(line)["iteration"]
                   for line in hfile.read_text().splitlines() if line.strip()}
        if in_hist == on_disk:
            tmp = hfile.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(records[k]) + "\n" for k in sorted(records)))
            tmp.replace(hfile)
            rebuilt = True
    return {"files": [str(f) for f in written], "history_rebuilt": rebuilt,
            "iterations": sorted(records)}
