"""The E-step: impute each star's true phase-space position.

For every star, draw candidate true astrometry from `proposal.draw`, map it to `eta`, and
weight each draw by the model density there times the Jacobian of that map:

    log weight = log f(eta) - 6 log(parallax) + a per-star constant

Weights are self-normalized per star. `proposal.py` explains why the Jacobian sits in the
weight rather than in the proposal.

The E-step is the expensive half of EM: it costs one ODE-based `log_prob` per draw, about
1 ms each, against ~10 ms for a whole flow-matching gradient step on a batch of 400. So
imputations must be reused across many gradient steps, which is why E and M alternate
rather than fusing.

Work is chunked over stars. Inside a chunk arrays are dense, which keeps the code simple;
across chunks the store is ragged, because a topped-up star carries more draws than its
neighbours. Each chunk is written to its own file and renamed into place only when
complete, so a job killed mid-E-step resumes at the first missing chunk. A chunk file
records the seed, the E-step config and the proposal version that wrote it, and resume
refuses a chunk whose record differs. That same per-chunk model stamp is what incremental
EM needs at production scale, where refreshing every star every iteration is not
affordable.

THE ODE STEP CAP. `log_prob` is an adaptive ODE solve batched with `vmap`, and a batch runs
until its slowest point finishes. Far outside the data the flow's vector field can be stiff.
Measured at twice Gaia's noise: one draw in 32768, at 7.6 kpc against a 5.15 kpc data edge, needed
more than 100000 steps where a typical draw needs 60. It held its batch of 4096 for 21
minutes and then raised, which killed the run. So the E-step caps each solve at
`ode_max_steps`. A capped draw gets zero weight and is counted. That is safe for a stray
draw far out -- the same model put the spatial log density at 7-8 kpc some 85 nats below
the bulk -- but not for many, so a chunk where more than `max_fail_frac` of the draws hit
the cap stops the run.

THE ODE TOLERANCE. The weights need `log f` to ~1e-2, not the 1e-4 the flow's solver is
built with, so the E-step loosens it to `ode_rtol`/`ode_atol` = 1e-3/1e-4 (and only here:
the metrics and the model samples keep the tight default). Measured on 65k real E-step
draws with the trained flow, x2 errors, against 1e-4/1e-5:

    rtol/atol   speed-up   mean shift of posterior parallax   far-tail (>4 kpc) weight
    1e-3/1e-4     2.7x          -0.0003 sigma                    +0.005 points
    1e-2/1e-3     7.8x          -0.005 sigma                     +0.07 points

The shift is systematic, not noise (10-17 standard errors), and outward -- the same
direction as the self-normalization bias, which EM amplifies ~3x at the fixed point. At
1e-2 it is as large as the bias that stratifying the draws removed; at 1e-3 it is ~10x
smaller than what remains.

LABELS θ. A flow conditioned on extra labels θ (Fe/H, M_G, ...) is weighted with its full
density ln g(θ) + ln n(x | θ) + ln p(v | x, θ), and every draw carries its own θ from
`astrometry.theta_for_draws`. A label measured without error, such as Fe/H, is the same for
all of a star's draws, so ln g is a per-star constant and cancels in the self-normalised
weights. One computed from the parallax, M_G, moves with each draw, and so does ln g.

TWO NUMBERS BRACKET `d_max_kpc`. The proposal truncation is a prior: no star beyond it.
`solver_fail_frac` rises when the truncation reaches where the flow has no data. `w_trunc`,
the posterior weight on draws within ~10% of the truncation, rises when the truncation cuts
into real posterior mass. Choose `d_max_kpc` where both stay near zero.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.special import logsumexp

from deeppot import astrometry, flow_sampling
from deeppot.denoising import proposal
from deeppot.flow_vector_fields import with_solver_limits

# Per-star arrays stored in each chunk file.
STAR_FIELDS = ("ess", "n_draws", "n_failed", "log_evidence", "post_mean_plx", "post_var_plx",
               "w_trunc", "ok")

# `w_trunc` counts draws with parallax below TRUNC_BAND times the truncation parallax: the
# outer ~10% of the allowed distance range.
TRUNC_BAND = 1.1


@dataclass
class Imputation:
    """Weighted imputed phase-space points, ragged over stars.

    `eta[k]` belongs to star `star_id[k]` and carries weight `w[k]`. Weights sum to 1 per
    star. Rows are not grouped by star, so use `star_id` for anything per-star; that is
    what the M-step's by-star train/val split needs.
    """
    eta: np.ndarray            # (total, 6)
    w: np.ndarray              # (total,)
    star_id: np.ndarray        # (total,) int32
    ess: np.ndarray            # (n_star,) effective sample size
    n_draws: np.ndarray        # (n_star,) draws that carry a weight
    n_failed: np.ndarray       # (n_star,) draws whose ODE solve hit the step cap; weight 0
    log_evidence: np.ndarray   # (n_star,) log P(omega_obs) estimate
    post_mean_plx: np.ndarray  # (n_star,)
    post_var_plx: np.ndarray   # (n_star,) posterior variance of parallax
    w_trunc: np.ndarray        # (n_star,) posterior weight next to the parallax truncation
    ok: np.ndarray             # (n_star,) False where the star had no support
    theta: np.ndarray = None   # (total, d) each row's labels, for a flow conditioned on θ

    @property
    def n_star(self):
        return len(self.ess)

    def summary(self):
        good = self.ok
        return {
            "n_star": int(self.n_star),
            "n_rows": int(len(self.eta)),
            "n_dropped": int((~good).sum()),
            "draws_per_star_mean": float(self.n_draws[good].mean()),
            "ess_mean": float(self.ess[good].mean()),
            "ess_median": float(np.median(self.ess[good])),
            "ess_p10": float(np.percentile(self.ess[good], 10)),
            "needy_frac": float(np.mean(self.ess[good] < 4.0)),
            "mean_log_evidence": float(self.log_evidence[good].mean()),
            "mean_post_var_plx": float(self.post_var_plx[good].mean()),
            "solver_fail_frac": float(self.n_failed.sum()
                                      / max(self.n_draws.sum() + self.n_failed.sum(), 1)),
            "w_trunc_mean": float(self.w_trunc[good].mean()),
            "w_trunc_p99": float(np.percentile(self.w_trunc[good], 99)),
        }


def _weights_and_stats(log_w, plx):
    """Self-normalize per star. Returns (w, ess, log_mean_w, post_mean, post_var).

    `log_w` is (n, m) with -inf in unused slots. A star whose draws are all invalid gets
    ESS 0 rather than nan, so one bad star cannot poison an aggregate.
    """
    log_norm = logsumexp(log_w, axis=1)
    finite = np.isfinite(log_norm)
    safe = np.where(finite, log_norm, 0.0)[:, None]
    w = np.exp(log_w - safe)
    w = np.where(np.isfinite(w), w, 0.0)
    m = np.isfinite(log_w).sum(axis=1)
    log_mean_w = np.where(finite, log_norm - np.log(np.maximum(m, 1)), -np.inf)
    ess = np.where(finite, 1.0 / np.maximum((w ** 2).sum(axis=1), 1e-300), 0.0)
    mean = (w * plx).sum(axis=1)
    var = (w * (plx - mean[:, None]) ** 2).sum(axis=1)
    return w, ess, log_mean_w, mean, var


def _impute_chunk(model, astrom, err, n_draws, rng, cfg, plx_lower=None, theta_obs=None,
                  theta_names=()):
    """One chunk of stars, dense. Returns (eta, draws, log_w, failed, theta), per star and
    draw; `theta` is (n, m, d), or None without `theta_obs`.

    `failed` marks draws with no finite log density, i.e. whose ODE solve hit the step cap.
    They get log weight -inf here, and the caller counts them.
    """
    draws, log_extra, ok = proposal.draw(
        astrom, err, n_draws, rng, d_max_kpc=cfg["d_max_kpc"],
        sample_v_los=cfg["sample_v_los"], sample_pm=cfg["sample_pm"], plx_lower=plx_lower,
    )
    n, m = draws.shape[:2]
    eta = astrometry.astrometry_to_eta(draws.reshape(-1, 6)).reshape(n, m, 6)
    theta = None
    if theta_obs is not None:
        theta = astrometry.theta_for_draws(theta_obs, theta_names, astrom[:, 2], draws[:, :, 2]).astype("f4")
    theta_kw = {} if theta is None else {"theta": theta.reshape(n * m, -1)}
    lnf, _ = flow_sampling.batched_log_prob(
        model, eta.reshape(-1, 6).astype("f4"),
        batch_size=cfg["log_prob_batch"], which="full", progress=False, **theta_kw,
    )
    lnf = lnf.reshape(n, m).astype(np.float64)
    # A flow's log density is finite for any finite input, so a non-finite one is a capped
    # solve. It does not arrive as NaN: flowjax's `Transformed` maps a NaN log density to
    # -inf, which is how the capped draw at 7.6 kpc came back. Test finiteness.
    failed = ~np.isfinite(lnf) & ok[:, None]
    log_w = np.where(np.isfinite(lnf), lnf, -np.inf) + log_extra
    log_w = np.where(ok[:, None], log_w, -np.inf)
    return eta, draws, log_w, failed, theta


def impute(model, astrom, astrom_err, cfg, seed, out_dir=None, model_version="",
           time_logger=None, progress=True, plx_lower=None, theta_obs=None, theta_names=None, shard=None):
    """Impute every star. Writes one file per star chunk if `out_dir` is given.

    Args:
        astrom, astrom_err: (n_star, 6) observed astrometry and per-star 1-sigma errors.
        theta_obs, theta_names: (n_star, d) observed labels θ and their names, for a flow
            conditioned on θ; each draw's θ is `astrometry.theta_for_draws`.
        plx_lower: optional (n_star,) lower bound on the true parallax per star, see
            `proposal.draw`.
        cfg: the `estep` config block. `ode_max_steps` and `max_fail_frac` set the solver
            cap and how many capped draws a chunk may have; `ode_rtol` and `ode_atol` the
            solver tolerance, the flow's own when absent. See the module docstring.
        seed: base seed. The draws depend on it and on the chunk index only, never on the
            EM iteration, unless the caller folds the iteration in. Passing a fixed seed
            therefore gives common random numbers across iterations, which is what the
            shrinkage and held-out-likelihood metrics want; passing a per-iteration seed
            gives fresh draws, which is what training wants so the flow cannot lock onto
            a fixed set of imputed points.
        shard: (r, n) to compute and write only the chunks whose index is r modulo n, and
            return None. n processes, one per GPU, so share one E-step; the unsharded call
            that follows finds every chunk on disk and only assembles. A chunk's draws depend
            on the seed and its index alone, so the chunks are those one process would write.
            Needs `out_dir`.
    """
    if shard is not None and out_dir is None:
        raise ValueError("a sharded E-step writes its chunks to out_dir; none given")
    n_star = len(astrom)
    chunk = int(cfg["star_chunk"])
    n_draws = int(cfg["n_draws"])
    ess_min = float(cfg["ess_min"])
    topup_frac = float(cfg["topup_max_frac"])
    max_fail_frac = float(cfg["max_fail_frac"])
    theta_names = list(theta_names or [])
    if (theta_obs is None) != (getattr(model, "theta_dim", 0) == 0):
        raise ValueError(f"the flow takes theta {getattr(model, 'theta_names', [])}; "
                         f"theta_obs is {'missing' if theta_obs is None else 'given'}")
    if theta_obs is not None and theta_names != list(model.theta_names):
        raise ValueError(f"theta_obs has columns {theta_names}, the flow takes {list(model.theta_names)}")
    # The labels are part of what wrote a chunk; a run without θ keeps its old stamp.
    stamp = json.dumps({**cfg, "proposal_version": proposal.VERSION,
                        **({"theta_names": theta_names} if theta_obs is not None else {})},
                       sort_keys=True, default=str)

    # Same parameters, but every ODE solve stops at the cap and returns NaN instead of
    # raising, at the E-step's looser tolerance. The module docstring says why for both.
    model = with_solver_limits(model, int(cfg["ode_max_steps"]), throw=False,
                               rtol=cfg.get("ode_rtol"), atol=cfg.get("ode_atol"))

    # ESS is bounded above by the draw count, so an absolute threshold at or near it makes
    # every star "needy" and the top-up fires unconditionally -- it stops being adaptive
    # and just doubles the E-step bill.
    if ess_min >= 0.9 * n_draws:
        print(f"  warning: ess_min={ess_min} against n_draws={n_draws}; the top-up will "
              f"fire for nearly every star. Use ess_min <~ {0.5 * n_draws:.0f}.", flush=True)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    parts, per_star = [], []
    starts = list(range(0, n_star, chunk))
    for ci, lo in enumerate(starts):
        if shard is not None and ci % shard[1] != shard[0]:
            continue
        hi = min(lo + chunk, n_star)
        fname = None if out_dir is None else out_dir / f"chunk_{ci:04d}.h5"
        if fname is not None and fname.exists():
            with h5py.File(fname, "r") as f:
                if (int(f.attrs["seed"]), str(f.attrs.get("config", ""))) != (int(seed), stamp):
                    raise RuntimeError(
                        f"{fname} was written with a different seed, E-step config or "
                        "proposal, and mixing it in would combine two different imputations. "
                        "Resume with what wrote it, or start a new run directory.")
                if shard is not None:
                    continue
                parts.append((f["eta"][:], f["w"][:], f["star_id"][:],
                              f["theta"][:] if "theta" in f else None))
                per_star.append({k: f[k][:] for k in STAR_FIELDS})
            continue

        if time_logger is not None:
            time_logger.start("E-step | log_prob")
        rng = np.random.default_rng([seed, ci])
        a, e = astrom[lo:hi], astrom_err[lo:hi]
        pl = None if plx_lower is None else np.asarray(plx_lower[lo:hi], dtype=np.float64)
        th = None if theta_obs is None else np.asarray(theta_obs[lo:hi])
        eta, draws, log_w, failed, theta = _impute_chunk(model, a, e, n_draws, rng, cfg, plx_lower=pl,
                                                         theta_obs=th, theta_names=theta_names)

        # One top-up round: the neediest stars get their draw count doubled. Capped, so a
        # pathological iteration cannot blow up the E-step budget.
        _, ess0, _, _, _ = _weights_and_stats(log_w, draws[:, :, 2])
        needy = ess0 < ess_min
        max_needy = int(topup_frac * (hi - lo))
        if needy.sum() > max_needy:
            keep = np.argsort(ess0)[:max_needy]
            needy = np.zeros_like(needy)
            needy[keep] = True
        if needy.any():
            idx = np.flatnonzero(needy)
            extra = _impute_chunk(model, a[idx], e[idx], n_draws,
                                  np.random.default_rng([seed, ci, 1]), cfg,
                                  plx_lower=None if pl is None else pl[idx],
                                  theta_obs=None if th is None else th[idx], theta_names=theta_names)
            padded = [np.zeros_like(eta), np.zeros_like(draws), np.full(log_w.shape, -np.inf),
                      np.zeros_like(failed)]
            for pad, x in zip(padded, extra):
                pad[idx] = x
            eta, draws, log_w, failed = (np.concatenate([old, pad], axis=1)
                                         for old, pad in zip((eta, draws, log_w, failed), padded))
            if theta is not None:
                pad = np.zeros_like(theta)
                pad[idx] = extra[4]
                theta = np.concatenate([theta, pad], axis=1)
        if time_logger is not None:
            time_logger.stop("E-step | log_prob")

        # Zero weight is a safe stand-in for a stray capped draw, not for many.
        n_fail = int(failed.sum())
        n_try = int(np.isfinite(log_w).sum()) + n_fail
        if n_fail > max_fail_frac * n_try:
            raise RuntimeError(
                f"E-step chunk {ci}: {n_fail} of {n_try} draws hit the ODE step cap of "
                f"{cfg['ode_max_steps']} (allowed fraction {max_fail_frac:g}). The proposal "
                "reaches where the flow has no data: lower estep.d_max_kpc and start a new "
                "run directory.")

        w, ess, log_mean_w, pmean, pvar = _weights_and_stats(log_w, draws[:, :, 2])
        near_trunc = draws[:, :, 2] < TRUNC_BAND / float(cfg["d_max_kpc"])

        # The constant part of the Jacobian turns the self-normalized weight into an actual
        # marginal likelihood; the varying part is already in log_w.
        const = astrometry.log_det_jacobian(np.ones(hi - lo), a[:, 1])
        log_ev = log_mean_w + const

        alive = np.isfinite(log_w)
        star_local = np.repeat(np.arange(hi - lo), alive.sum(axis=1))
        rows_eta = eta[alive]
        rows_w = w[alive]
        rows_theta = None if theta is None else theta[alive]
        stats = {
            "ess": ess, "n_draws": alive.sum(axis=1).astype(np.int32),
            "n_failed": failed.sum(axis=1).astype(np.int32),
            "log_evidence": log_ev, "post_mean_plx": pmean, "post_var_plx": pvar,
            "w_trunc": (w * near_trunc).sum(axis=1), "ok": np.isfinite(log_mean_w),
        }

        if fname is not None:
            tmp = fname.with_suffix(".h5.tmp")
            with h5py.File(tmp, "w") as f:
                f.create_dataset("eta", data=rows_eta.astype("f4"), compression="lzf")
                f.create_dataset("w", data=rows_w.astype("f8"), compression="lzf")
                f.create_dataset("star_id", data=(star_local + lo).astype("i4"),
                                 compression="lzf")
                if rows_theta is not None:
                    f.create_dataset("theta", data=rows_theta.astype("f4"), compression="lzf")
                    f["theta"].attrs["names"] = theta_names
                for k, v in stats.items():
                    f.create_dataset(k, data=v)
                f.attrs.update({"star_lo": lo, "star_hi": hi, "seed": seed,
                                "model_version": model_version, "n_draws": n_draws,
                                "config": stamp})
            os.replace(tmp, fname)
        parts.append((rows_eta, rows_w, star_local + lo, rows_theta))
        per_star.append(stats)
        if progress:
            print(f"  E-step chunk {ci + 1}/{len(starts)}  stars {lo}-{hi}  "
                  f"ESS med {np.median(ess):.1f}  capped draws {n_fail}", flush=True)

    if shard is not None:
        return None
    imp = Imputation(
        eta=np.concatenate([p[0] for p in parts]).astype("f4"),
        w=np.concatenate([p[1] for p in parts]),
        star_id=np.concatenate([p[2] for p in parts]).astype("i4"),
        **{k: np.concatenate([d[k] for d in per_star]) for k in STAR_FIELDS},
        theta=None if theta_obs is None else np.concatenate([p[3] for p in parts]).astype("f4"),
    )
    if out_dir is not None:
        (out_dir / "manifest.json").write_text(json.dumps({
            "n_star": n_star, "n_chunks": len(starts), "star_chunk": chunk,
            "seed": seed, "model_version": model_version, "config": cfg,
            "proposal_version": proposal.VERSION, "summary": imp.summary(),
        }, indent=2) + "\n")
    return imp
