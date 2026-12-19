"""4D mock dataset for the denoising flow-matching experiment.

Phase space: 4D Cartesian (x, y, vx, vy), modelled as n(x, y) * p(vx, vy | x, y).

Ground truth is generated in polar coordinates (d, phi, v_r, v_t):
  - 80% smooth disk: phi ~ Uniform(0, 2pi), d ~ TruncNormal(2.0, 1.0, [0.1, 6.0])
  - 20% spiral arm: a trailing Archimedean arm where the ridge distance grows with angle,
        d_ridge(phi) = ARM_INNER + (ARM_OUTER - ARM_INNER) * phi / (2 pi),
    with d ~ TruncNormal(d_ridge(phi), ARM_STD, [0.1, 6.0]) and phi ~ Uniform(0, 2pi).
    This is a genuine 2D structure (a d-phi correlation) rather than an axisymmetric ring.
  - v_r | d ~ Normal(10 sin(2pi d / 4), 20 + 5 d / 4)
  - v_t | d ~ Normal(0,           15 + 3 d / 4)

Observables (varpi, phi, v_r, v_t):
  - varpi = 1/d + N(0, sigma_varpi),  with a fractional parallax error (1/SNR)
    f = sigma_varpi/varpi_true ~ U(0.02, 0.20), i.e. sigma_varpi = f / d.
    Modelling the SNR rather than an absolute sigma keeps the error a clean 2-20%
    and makes negative parallaxes a >5-sigma event (effectively never).
  - v_r_obs = v_r + N(0, sigma_vr),   sigma_vr   ~ U(0.5, 3.0)     (km/s)
  - phi and v_t are exact.

The 2D error distribution lives in (varpi, v_r); the Cartesian phase space is 4D.
"""
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm as jstats_norm
from jax.scipy.special import ndtr

# Ground-truth distribution parameters.
D_MIN, D_MAX = 0.1, 6.0
DISK_FRAC = 0.8
DISK_MEAN, DISK_STD = 2.0, 1.0
# Spiral arm overdensity: ridge distance sweeps from ARM_INNER to ARM_OUTER over one turn.
ARM_INNER, ARM_OUTER = 1.5, 4.0
ARM_STD = 0.3


def _arm_ridge(phi):
    """Ridge distance of the spiral arm as a function of azimuth phi in [0, 2pi)."""
    return ARM_INNER + (ARM_OUTER - ARM_INNER) * (phi / (2.0 * jnp.pi))

FRAC_PARALLAX_RANGE = (0.02, 0.20)   # fractional parallax error f = sigma_varpi / varpi (1/SNR)
SIGMA_VR_RANGE = (0.5, 3.0)


# ----------------------------------------------------------------------------------------
# Conditional velocity moments
# ----------------------------------------------------------------------------------------
def vr_mean(d):
    return 10.0 * jnp.sin(2.0 * jnp.pi * d / 4.0)


def vr_std(d):
    return 20.0 + 5.0 * d / 4.0


def vt_std(d):
    return 15.0 + 3.0 * d / 4.0


# ----------------------------------------------------------------------------------------
# Truncated-normal sampling and pdf
# ----------------------------------------------------------------------------------------
def _truncnorm_sample(key, mean, std, lower, upper, shape):
    a, b = (lower - mean) / std, (upper - mean) / std
    z = jax.random.truncated_normal(key, a, b, shape=shape)
    return mean + std * z


def _truncnorm_logpdf(x, mean, std, lower, upper):
    a, b = (lower - mean) / std, (upper - mean) / std
    z = (x - mean) / std
    log_phi = jstats_norm.logpdf(z) - jnp.log(std)
    log_Z = jnp.log(ndtr(b) - ndtr(a))
    logp = log_phi - log_Z
    return jnp.where((x >= lower) & (x <= upper), logp, -jnp.inf)


def _spatial_logpdf_dphi(d, phi):
    """log p(d, phi) for the disk + spiral-arm mixture.

    Both components are uniform in phi (factor 1/2pi); the arm's distance distribution is
    centred on the phi-dependent ridge, which is what makes it a 2D structure.
    """
    log_uniform_phi = -jnp.log(2.0 * jnp.pi)
    lp_disk = jnp.log(DISK_FRAC) + _truncnorm_logpdf(d, DISK_MEAN, DISK_STD, D_MIN, D_MAX) + log_uniform_phi
    lp_arm = jnp.log(1.0 - DISK_FRAC) + _truncnorm_logpdf(d, _arm_ridge(phi), ARM_STD, D_MIN, D_MAX) + log_uniform_phi
    return jnp.logaddexp(lp_disk, lp_arm)


# ----------------------------------------------------------------------------------------
# Coordinate transform: observables -> Cartesian
# ----------------------------------------------------------------------------------------
def obs_to_cartesian(varpi, phi, v_r, v_t):
    d = 1.0 / varpi
    x = d * jnp.cos(phi)
    y = d * jnp.sin(phi)
    vx = v_r * jnp.cos(phi) - v_t * jnp.sin(phi)
    vy = v_r * jnp.sin(phi) + v_t * jnp.cos(phi)
    return jnp.stack([x, y, vx, vy], axis=-1)


def log_jacobian(varpi):
    """log|det dT/d(varpi, v_r)| at fixed (phi, v_t) = log(d^2) = -2 log(varpi).

    Returns -inf for unphysical (varpi <= 0) samples so they get zero weight.
    """
    return jnp.where(varpi > 0, -2.0 * jnp.log(jnp.where(varpi > 0, varpi, 1.0)), -jnp.inf)


# ----------------------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------------------
def generate_truth(key, N):
    """Sample N ground-truth stars. Returns a dict of polar coords and Cartesian eta."""
    k_mix, k_disk, k_arm, k_phi, k_vr, k_vt = jax.random.split(key, 6)

    # phi is uniform for both components; the arm's distance depends on phi.
    phi = jax.random.uniform(k_phi, (N,), minval=0.0, maxval=2.0 * jnp.pi)
    d_disk = _truncnorm_sample(k_disk, DISK_MEAN, DISK_STD, D_MIN, D_MAX, (N,))
    d_arm = _truncnorm_sample(k_arm, _arm_ridge(phi), ARM_STD, D_MIN, D_MAX, (N,))
    is_arm = jax.random.uniform(k_mix, (N,)) > DISK_FRAC
    d = jnp.where(is_arm, d_arm, d_disk)
    v_r = vr_mean(d) + vr_std(d) * jax.random.normal(k_vr, (N,))
    v_t = vt_std(d) * jax.random.normal(k_vt, (N,))

    varpi_true = 1.0 / d
    eta = obs_to_cartesian(varpi_true, phi, v_r, v_t)
    return {'d': d, 'phi': phi, 'v_r': v_r, 'v_t': v_t, 'eta': eta}


def observe(key, truth):
    """Apply the observation model. Returns observables + per-star error sigmas + noisy eta."""
    N = truth['d'].shape[0]
    k_sv, k_svr, k_nv, k_nvr = jax.random.split(key, 4)

    varpi_true = 1.0 / truth['d']
    frac = jax.random.uniform(k_sv, (N,), minval=FRAC_PARALLAX_RANGE[0], maxval=FRAC_PARALLAX_RANGE[1])
    sigma_varpi = frac * varpi_true     # known per-star error scale (1/SNR)
    sigma_vr = jax.random.uniform(k_svr, (N,), minval=SIGMA_VR_RANGE[0], maxval=SIGMA_VR_RANGE[1])

    varpi_obs = varpi_true + sigma_varpi * jax.random.normal(k_nv, (N,))
    v_r_obs = truth['v_r'] + sigma_vr * jax.random.normal(k_nvr, (N,))

    eta_noisy = obs_to_cartesian(varpi_obs, truth['phi'], v_r_obs, truth['v_t'])
    return {
        'varpi_obs': varpi_obs, 'phi': truth['phi'], 'v_r_obs': v_r_obs, 'v_t': truth['v_t'],
        'sigma_varpi': sigma_varpi, 'sigma_vr': sigma_vr, 'eta_noisy': eta_noisy,
    }


# ----------------------------------------------------------------------------------------
# Exact analytic Cartesian log-density (ground-truth benchmark)
# ----------------------------------------------------------------------------------------
def truth_log_n(eta):
    """Exact spatial log-density log n(x, y) = log p(d, phi) - log d."""
    x, y = eta[..., 0], eta[..., 1]
    d = jnp.sqrt(x ** 2 + y ** 2)
    phi_wrapped = jnp.mod(jnp.arctan2(y, x), 2.0 * jnp.pi)   # arm ridge uses [0, 2pi)
    return _spatial_logpdf_dphi(d, phi_wrapped) - jnp.log(d)


def truth_log_pv_given_x(eta):
    """Exact conditional velocity log-density log p(vx, vy | x, y).

    p(vx,vy|x,y) = N(v_r; mu_r(d), sig_r) * N(v_t; 0, sig_t)   (rotation Jacobian = 1).
    """
    x, y, vx, vy = eta[..., 0], eta[..., 1], eta[..., 2], eta[..., 3]
    d = jnp.sqrt(x ** 2 + y ** 2)
    phi = jnp.arctan2(y, x)
    v_r = vx * jnp.cos(phi) + vy * jnp.sin(phi)
    v_t = -vx * jnp.sin(phi) + vy * jnp.cos(phi)
    log_vr = jstats_norm.logpdf(v_r, loc=vr_mean(d), scale=vr_std(d))
    log_vt = jstats_norm.logpdf(v_t, loc=0.0, scale=vt_std(d))
    return log_vr + log_vt


def truth_log_prob(eta):
    """Exact log p(x, y, vx, vy) = log n(x, y) + log p(vx, vy | x, y)."""
    return truth_log_n(eta) + truth_log_pv_given_x(eta)


def cartesian_to_polar(eta):
    """Inverse of obs_to_cartesian for plotting: returns (d, phi, v_r, v_t)."""
    x, y, vx, vy = eta[..., 0], eta[..., 1], eta[..., 2], eta[..., 3]
    d = jnp.sqrt(x ** 2 + y ** 2)
    phi = jnp.arctan2(y, x)
    v_r = vx * jnp.cos(phi) + vy * jnp.sin(phi)
    v_t = -vx * jnp.sin(phi) + vy * jnp.cos(phi)
    return d, phi, v_r, v_t
