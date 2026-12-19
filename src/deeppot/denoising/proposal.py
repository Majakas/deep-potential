"""The E-step proposal: where to put a star's imputed draws.

The posterior over a star's true astrometry is

    p(omega | omega_obs) ~ N(omega_obs | omega, Sigma) * f(T(omega)) * |det J_T(omega)|

Draw from the first factor and the likelihood cancels, leaving `f * |det J|` as the
importance weight, with |det J| ~ parallax^-6 (see `deeppot.astrometry.log_det_jacobian`).
The parallax is drawn from its Gaussian truncated below at 1/d_max, by inverse CDF. The
radial velocity is drawn from its Gaussian, or held at the observed value. The proper
motions carry ~0.05% of the blur here, so `sample_pm=False` is the default; it is a flag
rather than a hardcoded choice because a fainter sample may differ.

WHY THE JACOBIAN SITS IN THE WEIGHT. An earlier version drew parallax from
N(plx) * plx^-6, so that the weight collapsed to `f`. That is only an improvement if `f` is
flat along a star's line of sight, and it is not. A flow fitted to stars has
f ~ h(plx) * plx^6, where h is the smooth parallax density, so `f * plx^-6` is itself
nearly flat and the plain Gaussian is already close to the posterior. The tilted proposal
sat about 6 sigma^2 / plx too far out, and self-normalized importance sampling with few
draws is biased toward its proposal. Measured on the x2 parallaxes in 1D, with the TRUE
prior and 8 draws: the imputed fraction beyond 4 kpc came out 4.5% (tilted) and 2.6%
(Gaussian), against 2.0% for the exact posterior, 1.8% true and 5.2% observed. In a 6D
run at that noise the far tail did not move in 16 iterations.

WHY THE PARALLAX DRAWS ARE STRATIFIED. Each star gets one draw per equal-probability slice
of its proposal, at a random point inside the slice. Self-normalized importance sampling is
biased toward the proposal, i.e. toward the data, by an amount set by the variance of the
weight normalizer. That per-step bias is small, but EM steps near convergence close only a
fraction of the remaining gap, so it shifts the fixed point by several times itself.
Stratifying shrinks the normalizer's variance and with it the bias. Measured on the x2
parallaxes in 1D, 20 EM iterations with an ideal M-step, fraction beyond 4 kpc (true 1.83%):
16 iid draws plateau at 3.15% -- which is where a 6D run with iid draws stalled, at 3.2% -- 64 iid at
2.69%, 16 stratified at 2.59%, an exact E-step at 2.53%.
"""
import numpy as np
from scipy.special import ndtr, ndtri

from deeppot import astrometry

# Bump when the draws or the weights change meaning. The E-step stamps it into every chunk
# file, so resume refuses a chunk written by a different proposal.
VERSION = 4     # 4: per-star lower parallax bound (`plx_lower`) honoured in the truncation


def _truncated_gaussian(mean, sigma, lower, n_draws, rng):
    """Stratified draws from N(mean, sigma^2) truncated below at `lower`, by inverse CDF.

    Draw j of each star lies in the j-th of `n_draws` equal-probability slices. Returns
    (draws (n_star, n_draws), log kept mass (n_star,), ok (n_star,)). `ok` is False where
    essentially no mass lies above `lower`; such a star carries no information.
    """
    lower = np.broadcast_to(np.asarray(lower, dtype=np.float64), mean.shape)
    below = ndtr((lower - mean) / sigma)
    ok = below < 1.0 - 1e-12
    slices = (np.arange(n_draws)[None, :] + rng.random((len(mean), n_draws))) / n_draws
    u = below[:, None] + (1.0 - below[:, None]) * slices
    draws = mean[:, None] + sigma[:, None] * ndtri(np.clip(u, 1e-16, 1.0 - 1e-16))
    return np.maximum(draws, lower[:, None]), np.log(np.maximum(1.0 - below, 1e-300)), ok


def draw(astrom_obs, astrom_err, n_draws, rng, d_max_kpc=8.0, sample_v_los=True,
         sample_pm=False, plx_lower=None):
    """Draw `n_draws` imputations per star, in astrometry space.

    Args:
        astrom_obs: (n_star, 6) observed astrometry.
        astrom_err: (n_star, 6) per-star 1-sigma errors, as applied.
        n_draws: draws per star.
        rng: a numpy Generator. The caller owns the seed, so common random numbers
            across EM iterations are had by passing the same seed.
        d_max_kpc: truncation. Draws are confined to parallax >= 1/d_max_kpc.
        sample_v_los, sample_pm: whether to perturb those coordinates at all.
        plx_lower: optional (n_star,) per-star lower bound on the TRUE parallax, applied
            on top of the d_max truncation. A sample whose membership was decided on
            another measurement of the same stars (a cut inherited from a different noise
            level) implies such a bound; ignoring it truncates the posterior silently.

    Returns:
        draws: (n_star, n_draws, 6) astrometry.
        log_w_extra: (n_star, n_draws) what the importance weight needs besides log f:
            the varying part of log|det J|, -6 log(parallax), plus the log of the Gaussian
            mass above the truncation. The latter is constant per star, so it cancels in the
            self-normalized weights and matters only for the marginal likelihood.
        ok: (n_star,) False where the star has no support above the truncation.
    """
    astrom_obs = np.asarray(astrom_obs, dtype=np.float64)
    astrom_err = np.asarray(astrom_err, dtype=np.float64)
    n_star = len(astrom_obs)

    draws = np.repeat(astrom_obs[:, None, :], n_draws, axis=1)
    lower = np.full(n_star, 1.0 / d_max_kpc)
    if plx_lower is not None:
        lower = np.maximum(lower, np.asarray(plx_lower, dtype=np.float64))
    plx, log_mass, ok = _truncated_gaussian(astrom_obs[:, 2], astrom_err[:, 2], lower, n_draws, rng)
    draws[:, :, 2] = plx

    if sample_v_los:
        draws[:, :, 5] += astrom_err[:, 5][:, None] * rng.standard_normal((n_star, n_draws))
    if sample_pm:
        for col in (3, 4):
            draws[:, :, col] += astrom_err[:, col][:, None] * rng.standard_normal((n_star, n_draws))

    return draws, -6.0 * np.log(plx) + log_mass[:, None], ok


def blur_fraction(astrom_obs, astrom_err):
    """Share of the 1-sigma phase-space displacement variance carried by each coordinate.

    A cheap check on `sample_v_los` / `sample_pm`: a coordinate contributing a negligible
    share can be held at its observed value without measurable loss. Returns a dict keyed
    by column name.
    """
    eta0 = astrometry.astrometry_to_eta(astrom_obs)
    out, var = {}, {}
    for col in astrometry.NOISE_COLS:
        bumped = np.asarray(astrom_obs, dtype=np.float64).copy()
        bumped[:, col] += astrom_err[:, col]
        var[col] = ((astrometry.astrometry_to_eta(bumped) - eta0) ** 2).sum(axis=1)
    total = sum(var.values())
    for col in astrometry.NOISE_COLS:
        out[astrometry.COLS[col]] = float(np.mean(var[col] / total))
    return out
