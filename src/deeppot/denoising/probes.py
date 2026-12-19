"""Cheap diagnostics that answer hyperparameter questions without running EM.

Each probe is a standalone measurement whose answer transfers: run it on the mock to set a
number, run it again on the 4 kpc data to see how that number should change. They are the
intended way to decide `n_draws`, whether to perturb the proper motions, how many
iterations to budget, and whether a rung is worth running at all.

    blur_budget        which coordinates carry the blur, and how much leverage the prior has
    resolution_limits  the finest structure the data can support, per noise rung
    proposal_check     is the inverse-CDF proposal sampling its target
    draw_scan          how the imputed distribution moves with n_draws (the M ladder)
    cost_model         measured rates on this machine, projected to a target star count
"""
import time

import numpy as np
from scipy import integrate, stats

from deeppot import astrometry, flow_sampling
from deeppot.denoising import proposal


def blur_budget(astrom, astrom_err, score=None, multipliers=(1.0, 2.0, 4.0)):
    """Where the blur lives, and how much of it the prior can undo.

    Two different questions, and they have different answers.

    *Share of the displacement variance* says which coordinates need to be in the E-step
    proposal at all. A coordinate carrying a per-mille share can be held at its observed
    value: `sample_pm=False` is justified by this number, not by taste.

    *Leverage* is `sigma^2 J`, the fraction of a star's error variance the prior can shrink
    away (Tweedie). It sets both how much there is to gain and how fast EM will move: small
    leverage means slow progress per iteration, not just a small prize. Pass `score` as the
    (n, 6) DF score at the observed positions -- the truth's on a mock, the iteration-0
    model's in production.
    """
    out = {"share": proposal.blur_fraction(astrom, astrom_err)}
    if score is None:
        return out

    astrom = np.asarray(astrom, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    lev = {}
    for col in astrometry.NOISE_COLS:
        h = 1e-5 * np.maximum(np.abs(astrom[:, col]), 1e-3)
        ap, am = astrom.copy(), astrom.copy()
        ap[:, col] += h
        am[:, col] -= h
        u = (astrometry.astrometry_to_eta(ap) - astrometry.astrometry_to_eta(am)) / (2 * h)[:, None]
        s = np.einsum("ij,ij->i", score, u)
        if col == 2:
            s = s - 6.0 / astrom[:, 2]          # the Jacobian's own parallax dependence
        name = astrometry.COLS[col]
        lev[name] = {}
        for m in multipliers:
            v = (astrom_err[:, col] * m * s) ** 2
            lev[name][f"x{m:.0f}"] = {"mean": float(v.mean()), "median": float(np.median(v)),
                                      "p90": float(np.percentile(v, 90))}
    out["leverage"] = lev
    return out


def resolution_limits(astrom_err, n_star, multipliers=(1.0, 2.0, 4.0, 8.0),
                      typical_distance_kpc=None, floor_factor=5.0):
    """The finest structure the data can support, per noise rung.

    Blurring multiplies the characteristic function by `K(k) = mean exp(-sigma^2 k^2/2)`,
    so deconvolution divides by it and amplifies the sampling noise `~1/sqrt(N)` by the
    same factor. Setting `K = 1/sqrt(N)` gives `k_max = sqrt(ln N)/sigma`, i.e. a
    resolution of `sigma/sqrt(ln N)`. No method beats it, so it is the honest ceiling on
    what denoising can return, and the reason a noise ladder has a top rung worth running.
    """
    sig = np.asarray(astrom_err)[:, 2]
    rows = []
    for m in multipliers:
        s = sig * m
        smed = float(np.median(s))
        k_max = float(np.sqrt(np.log(n_star)) / smed)
        row = {"multiplier": m, "sigma_plx_median": smed, "k_max_per_mas": k_max,
               "resolution_mas": 1.0 / k_max}
        if typical_distance_kpc:
            row["resolution_kpc"] = row["resolution_mas"] * typical_distance_kpc ** 2
        # Where the deconvolution stops being trustworthy, and by how much it amplifies.
        floor = floor_factor / np.sqrt(n_star)
        k = np.linspace(k_max / 50, 2 * k_max, 200)
        K = np.exp(-0.5 * (s[None, :] * k[:, None]) ** 2).mean(axis=1)
        ok = K > floor
        row["k_trust_max"] = float(k[ok].max()) if ok.any() else 0.0
        row["max_amplification"] = float(1.0 / K[ok].min()) if ok.any() else np.inf
        rows.append(row)
    return {"n_star": int(n_star), "noise_floor": float(floor_factor / np.sqrt(n_star)),
            "rows": rows}


def proposal_check(astrom, astrom_err, n_draws=4000, n_stars=6, d_max_kpc=8.0, seed=0):
    """Does the proposal sample the parallax Gaussian, truncated at 1/d_max, that it claims?

    KS against the truncated Gaussian for a few stars, plus how much of the Gaussian mass the
    truncation removes on average. A large removed mass means `d_max_kpc` cuts into the
    likelihood itself, not just into the far tail.
    """
    rng = np.random.default_rng(seed)
    draws, extra, ok = proposal.draw(astrom, astrom_err, n_draws, rng, d_max_kpc=d_max_kpc)
    pick = np.linspace(0, len(astrom) - 1, n_stars).astype(int)
    lower = 1.0 / d_max_kpc
    p_values = []
    for i in pick:
        po, s = astrom[i, 2], astrom_err[i, 2]
        target = stats.truncnorm((lower - po) / s, np.inf, loc=po, scale=s)
        p_values.append(float(stats.kstest(draws[i, :, 2], target.cdf).pvalue))
    return {"ks_pvalues": p_values,
            "min_ks_pvalue": float(min(p_values)),
            "mean_mass_below_truncation": float(np.mean(
                stats.norm.cdf((lower - astrom[:, 2]) / astrom_err[:, 2]))),
            "frac_without_support": float(1.0 - ok.mean())}


def draw_scan(model, astrom, astrom_err, cfg, n_draws_list=(4, 8, 16, 32), n_stars=4000,
              seed=0, theta_obs=None):
    """How the imputed distribution moves as `n_draws` grows. The M ladder.

    Self-normalized importance sampling with finite `M` is biased TOWARD THE PROPOSAL, i.e.
    it systematically under-deconvolves, and that bias does not average away over EM
    iterations or shrink with the star count. So `M` sets the fixed point, not merely the
    Monte-Carlo noise, and the right way to choose it is to watch the imputed posterior
    mean stop moving as `M` grows.

    `M = 1` is degenerate: the self-normalized weight is identically 1, so the imputation
    is just data-plus-noise and the iteration re-blurs instead of deconvolving.

    Reports, per `M`: effective sample size, the posterior mean and variance of parallax,
    the shift of the posterior mean away from the largest `M` tried, and the wall clock.
    """
    from deeppot.denoising import estep as estep_mod

    sub = np.linspace(0, len(astrom) - 1, min(n_stars, len(astrom))).astype(int)
    rows = []
    for m in n_draws_list:
        c = dict(cfg, n_draws=int(m))
        t0 = time.time()
        imp = estep_mod.impute(model, astrom[sub], astrom_err[sub], c, seed=seed,
                               out_dir=None, progress=False,
                               theta_obs=None if theta_obs is None else theta_obs[sub],
                               theta_names=getattr(model, "theta_names", None))
        rows.append({
            "n_draws": int(m), "seconds": time.time() - t0,
            "ess_mean": float(imp.ess[imp.ok].mean()),
            "ess_median": float(np.median(imp.ess[imp.ok])),
            "ess_p10": float(np.percentile(imp.ess[imp.ok], 10)),
            "ess_over_m": float(imp.ess[imp.ok].mean() / m),
            "post_mean_plx": imp.post_mean_plx.copy(),
            "post_var_plx_mean": float(imp.post_var_plx[imp.ok].mean()),
        })
    ref = rows[-1]["post_mean_plx"]
    sig = astrom_err[sub, 2]
    for r in rows:
        r["mean_shift_vs_largest_sigma"] = float(
            np.mean(np.abs(r.pop("post_mean_plx") - ref) / sig))
    return {"n_stars": int(len(sub)), "rows": rows,
            "note": "mean_shift_vs_largest_sigma -> 0 means the fixed point has stopped "
                    "moving with n_draws"}


def cost_model(model, eta, n_target=4_000_000, n_draws=8, batch_size=4096, n_probe=32768,
               budget_steps=233141, step_seconds=None, theta=None):
    """Measure this machine's rates, then project the cost of an EM iteration.

    The E-step is the scaling risk: it costs one ODE `log_prob` per draw. The M-step's cost
    is set by its step count and is independent of the training-set size, which is exactly
    why budgets belong in steps.
    """
    probe = np.asarray(eta[:n_probe], dtype="f4")
    t0 = time.time()
    flow_sampling.batched_log_prob(model, probe, batch_size=batch_size, which="full",
                                   progress=False,
                                   theta=None if theta is None else np.asarray(theta[:n_probe], dtype="f4"))
    dt = time.time() - t0
    rate = len(probe) / dt

    def project(n_star):
        e = n_star * n_draws / rate
        m = budget_steps * step_seconds if step_seconds else float("nan")
        return {"n_star": int(n_star), "e_step_hours": e / 3600.0,
                "m_step_hours": m / 3600.0 if m == m else None,
                "iteration_hours": (e + (m if m == m else 0.0)) / 3600.0}

    return {"log_prob_per_second": rate,
            "log_prob_batch": batch_size,
            "n_draws": n_draws,
            "here": project(len(eta)),
            "target": project(n_target),
            "note": "at the target, refresh only 1/S of the stars per iteration "
                    "(incremental EM) to divide the E-step cost by S"}
