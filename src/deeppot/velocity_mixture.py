"""Smooth conditional Gaussian base for the Cartesian velocity flow.

The mixture lives in Galactocentric cylindrical velocity coordinates. The
FlowJAX adapter includes the trainer's standardization in both directions so
sampling and the spatial score use the same physical velocity distribution.

Whitening (`spec["whiten"]`). The global standardization is the same at every position,
but the velocity distribution is not: in the barred mock the vertical dispersion grows
from 0.5 to 2.8 (standardized units) from the plane to 3 kpc, so the vector field's
regression target x1 - x0 (variance 2 sigma_local^2 for a matched base) spans a factor of
~18 in E|u|^2 and its input is centred on the local streaming velocity. With `whiten` the
flow works in w = T(x)^-1 (u - m(x)), with u the cylindrical velocity, m the mixture's
total mean and T the Cholesky factor of its total covariance (within plus between
components). The base is the same mixture in w, still K Gaussians (means T^-1 (mu_k - m),
factors T^-1 L_k), with total mean 0 and covariance I at every position, so a flow that
matches it keeps unit-scale inputs and targets everywhere. The model applies the map and
adds ln|det dw/dv| = -sum ln diag T (see `ConditionalPhaseSpaceFlow._frame_u`); it is
differentiable in x, so d ln p / dx stays exact. The global affine of the velocity flow
is then the identity.
"""
from typing import ClassVar

import equinox as eqx
import flowjax.distributions as dist
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import optax
from scipy.special import expit


def position_features(x, observer):
    """Local radial and azimuthal distances (2 kpc units) and signed-height terms."""
    X = x + observer
    R = jnp.hypot(X[..., 0], X[..., 1])
    R0 = jnp.hypot(observer[0], observer[1])
    c, s = X[..., 0] / R, X[..., 1] / R
    angle = jnp.arctan2(observer[0]*s - observer[1]*c, observer[0]*c + observer[1]*s)
    r, a, z = (R - R0) / 2, R0 * angle / 2, X[..., 2]
    # Centered cubic B-splines are C2 at knots, including the Galactic plane.
    t = jnp.abs((z[..., None] - jnp.array([-1., 0., 1.])) / 0.75)
    splines = jnp.where(t < 1, 2/3 - t**2 + t**3/2, jnp.maximum(2-t, 0)**3/6)
    h = jnp.sqrt(z*z + 0.1**2) - 0.1
    features = jnp.stack([jnp.ones_like(z), r, a, z, h, r*h, a*h], axis=-1)
    return jnp.concatenate([features, splines], axis=-1), c, s


def components(params, f):
    """Return log fractions, bulk velocities and the lower Cholesky factors.

    A neural arm learns extra smooth features of (radial offset, arc length,
    signed height). Both full covariance options represent Σ = L Lᵀ. The
    original uses marginal widths and row-normalized dimensionless shears.
    The direct version predicts the three off-diagonals in velocity units.
    """
    z = f[..., 3]
    cross_features = jnp.stack([jnp.ones_like(z), z], axis=-1)
    means = params["offset"] + (f[..., 1:] @ params["stream"])[..., None, :]
    # The weight name records the activation in the parameter tree, including
    # when a caller passes the bare tree into a jitted diagnostic. Checkpoints
    # written before SiLU support stored the tanh kernel as "hidden_weight".
    if "silu_hidden_weight" in params or "hidden_weight" in params:
        if "silu_hidden_weight" in params:
            hidden = jax.nn.silu(f[..., 1:4] @ params["silu_hidden_weight"] + params["hidden_bias"])
        else:
            hidden = jnp.tanh(f[..., 1:4] @ params["hidden_weight"] + params["hidden_bias"])
        means = means + jnp.einsum("...h,hkj->...kj", hidden, params["mean_head"])
        f = jnp.concatenate([f, hidden], axis=-1)
        cross_features = jnp.concatenate([cross_features, hidden], axis=-1)
    logits = f @ params["logits"]
    logits = jnp.concatenate([jnp.zeros_like(f[..., :1]), logits], axis=-1)
    widths = 0.02 + jax.nn.softplus(jnp.einsum("...f,fkj->...kj", f, params["width"]))
    zero = jnp.zeros_like(widths[..., 0])
    direct = "chol_cross" in params
    if direct or "cross" in params:
        coeff = params["chol_cross"] if direct else params["cross"]
        cross = jnp.einsum("...f,fkj->...kj", cross_features, coeff)
        b, d, e = jnp.moveaxis(cross, -1, 0)
    else:
        b = d = e = zero
    diagonal = widths if direct else jnp.ones_like(widths)
    dr, dp, dz = jnp.moveaxis(diagonal, -1, 0)
    entries = jnp.stack([dr, zero, zero, b, dp, zero, d, e, dz], axis=-1)
    L = entries.reshape((*zero.shape, 3, 3))
    if not direct:
        L = L * (widths / jnp.linalg.norm(L, axis=-1))[..., None]
    return jax.nn.log_softmax(logits), means, L


def log_density(log_weights, means, L, velocity):
    delta = (velocity[..., None, :] - means)[..., None]
    white = jax.lax.linalg.triangular_solve(L, delta, left_side=True, lower=True)
    logdet = jnp.sum(jnp.log(jnp.diagonal(L, axis1=-2, axis2=-1)), axis=-1)
    return jsp.special.logsumexp(log_weights - logdet - 0.5 * (
        jnp.sum(white**2, axis=(-2, -1)) + 3*jnp.log(2*jnp.pi)), axis=-1)


def cylindrical(v, c, s):
    return jnp.stack([c*v[..., 0] + s*v[..., 1], -s*v[..., 0] + c*v[..., 1], v[..., 2]], -1)


def solve_lower(T, b):
    """T^-1 b for lower triangular T (..., 3, 3) and b (..., 3)."""
    return jax.lax.linalg.triangular_solve(T, b[..., None], left_side=True, lower=True)[..., 0]


def total_moments(mixture):
    """Mean m and lower Cholesky factor T of the covariance of the whole mixture, per position.

    The covariance is sum_k pi_k (L_k L_k^T + (mu_k - m)(mu_k - m)^T): the components'
    own spread plus the spread of their means.
    """
    logw, means, L = mixture
    w = jnp.exp(logw)
    m = jnp.einsum("...k,...kj->...j", w, means)
    d = means - m[..., None, :]
    cov = jnp.einsum("...k,...kij,...klj->...il", w, L, L) + jnp.einsum("...k,...ki,...kj->...ij", w, d, d)
    return m, jnp.linalg.cholesky(cov)


def whitened(mixture):
    """((log weights, means, factors) in w = T^-1 (u - m), m, T) for a mixture in u.

    Gaussians stay Gaussians under an affine map, so this is the same K-component mixture
    with means T^-1 (mu_k - m) and factors T^-1 L_k (lower triangular, positive diagonal);
    its total mean is 0 and its total covariance I.
    """
    logw, means, L = mixture
    m, T = total_moments(mixture)
    Tk = jnp.broadcast_to(T[..., None, :, :], L.shape)
    means_w = jax.lax.linalg.triangular_solve(
        Tk, (means - m[..., None, :])[..., None], left_side=True, lower=True)[..., 0]
    return (logw, means_w, jax.lax.linalg.triangular_solve(Tk, L, left_side=True, lower=True)), m, T


class VelocityMixture(dist.AbstractDistribution):
    """The base of the velocity flow, in the trainer's globally standardized units.

    `spec` holds `observer`, `observer_v` and the fitted `params`; `spec["whiten"]` (default
    False) puts the flow in the locally whitened coordinates w of the module docstring, in
    which `center` and `scale` standardize w (the trainer fixes them at 0 and 1). `condition`
    is the standardized position, as everywhere else in the flow.
    """
    shape: ClassVar = (3,)
    cond_shape: ClassVar = (3,)
    params: dict
    observer: jax.Array
    observer_v: jax.Array
    center: jax.Array
    scale: jax.Array
    whiten: bool = eqx.field(static=True)

    def __init__(self, spec, center, scale):
        self.params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in spec["params"].items()}
        self.observer = jnp.asarray(spec["observer"])
        self.observer_v = jnp.asarray(spec["observer_v"])
        self.center, self.scale = jnp.asarray(center), jnp.asarray(scale)
        self.whiten = bool(spec.get("whiten", False))

    def _local(self, condition):
        x = self.center[:3] + condition*self.scale[:3]
        f, c, s = position_features(x, self.observer)
        mixture = components(self.params, f)
        return (whitened(mixture)[0] if self.whiten else mixture), c, s

    def _log_prob(self, x, condition=None):
        mixture, c, s = self._local(condition)
        v = self.center[3:] + self.scale[3:]*x
        if not self.whiten:
            v = cylindrical(v + self.observer_v, c, s)
        return log_density(*mixture, v) + jnp.log(self.scale[3:]).sum()

    def _sample(self, key, condition=None):
        (logw, means, L), c, s = self._local(condition)
        comp_key, noise_key = jax.random.split(key)
        k = jax.random.categorical(comp_key, logw)
        u = means[k] + L[k] @ jax.random.normal(noise_key, (3,), dtype=L.dtype)
        if self.whiten:
            return (u - self.center[3:]) / self.scale[3:]
        v = cylindrical(u, c, -s) - self.observer_v
        return (v - self.center[3:]) / self.scale[3:]

    def _frame(self, x):
        f, c, s = position_features(x, self.observer)
        return (*total_moments(components(self.params, f)), c, s)

    def whiten_velocity(self, x, v):
        """(w, ln|det dw/dv|) of catalogue velocities v at positions x (physical, (..., 3))."""
        m, T, c, s = self._frame(x)
        w = solve_lower(T, cylindrical(v + self.observer_v, c, s) - m)
        return w, -jnp.sum(jnp.log(jnp.diagonal(T, axis1=-2, axis2=-1)), axis=-1)

    def unwhiten_velocity(self, x, w):
        """The catalogue velocities v whose whitened coordinates at x are w."""
        m, T, c, s = self._frame(x)
        return cylindrical(m + jnp.einsum("...ij,...j->...i", T, w), c, -s) - self.observer_v


# ----------------------------------------------------------------------------------------
# Fitting the base. Unlabelled stars only; the base is frozen while the flow trains.
# ----------------------------------------------------------------------------------------
# The recipe selected on a barred-galaxy mock: four full-covariance components with a 16-unit SiLU layer, 4,800 updates
# of the velocity flow's clipped RAdam cosine schedule at its own peak, and a smooth
# weight of 4 on stars off the plane (it raises the weight of the thick-disk/halo crossover).
# A velocity flow's learning rate is a poor guide for the base: 1.4e-4 left the base 4x worse
# in the transition score than 6e-3, so the peak is the recipe's own.
BASE_RECIPE = dict(components=4, hidden=16, steps=4800, batch=4096, covariance="direct", penalty=1e-4,
                   offplane_gain=4.0, offplane_height=1.0, offplane_width=0.25, peak_lr=0.006,
                   network_seed=17, rng_seed=17)
RECIPE_KEYS = set(BASE_RECIPE) | {"observer", "observer_v", "whiten"}
LR_TEMPLATE = dict(type="CosineAnnealing", lr_factor=1e-07, num_cycles=1, decay_factor=0.5,
                   warmup_fraction=2/697)


def base_lr_options(steps, peak=BASE_RECIPE["peak_lr"], template=LR_TEMPLATE):
    """`fit_all.get_optimizer_and_schedule` options for `steps` updates, one per scheduler unit.

    The warm-up keeps its fraction of the schedule (the v38 flow's 2 of 697 epochs).
    """
    options = {k: v for k, v in template.items() if k != "warmup_fraction"}
    options["init"] = peak
    options["warmup_epochs"] = min(steps - 1, round(steps * template["warmup_fraction"]))
    return options


@jax.jit
def prepare(eta, observer, observer_v):
    """Position features and cylindrical Galactocentric velocities of eta (n, 6)."""
    f, c, s = position_features(eta[:, :3], observer)
    return f, cylindrical(eta[:, 3:] + observer_v, c, s)


def fit(k, covariance, eta, weights, *, observer, observer_v, steps, batch, optimizer, hidden=0,
        network_seed=17, start=None, penalty_weight=1e-4, activation="silu", rng_seed=None):
    """Fit a K-component base by weighted maximum likelihood; returns the parameter tree (numpy).

    covariance: "diag", "full" (marginal widths and row-normalized shears) or "direct"
    (unrestricted lower-triangular entries). hidden > 0 adds a shared layer on the local
    radial offset, arc length and height (`activation` "silu", or "tanh" for the checkpoints
    written before SiLU). `start` warm-starts from a fitted tree of the same shape.
    Each update uses `batch` rows drawn at random from eta; `rng_seed` None is the historical
    17 (117 with a start). `optimizer` is an optax transformation, one update per step.
    """
    observer, observer_v = jnp.asarray(observer, jnp.float32), jnp.asarray(observer_v, jnp.float32)
    # Warm starts use only the training velocities, without catalogue labels.
    rng = np.random.default_rng((17 if start is None else 117) if rng_seed is None else rng_seed)
    f, v = prepare(eta[rng.choice(len(eta), min(len(eta), 16384), replace=False)], observer, observer_v)
    center, scale = np.mean(v, axis=0), np.std(v, axis=0)
    factors = np.geomspace(.65, 2.5, k) if k > 1 else np.ones(1)
    p = dict(logits=np.zeros((f.shape[1], k-1)), offset=np.tile(center, (k, 1)),
             width=np.zeros((f.shape[1], k, 3)), stream=np.zeros((f.shape[1]-1, 3)))
    p["width"][0] = np.log(np.expm1(np.maximum(factors[:, None]*scale - .02, .02)))
    if hidden:
        init = np.random.default_rng(network_seed)
        p["hidden_weight" if activation == "tanh" else "silu_hidden_weight"] = init.normal(0, 1/np.sqrt(3), (3, hidden))
        p["hidden_bias"] = init.uniform(-.5, .5, hidden)
        p["mean_head"] = np.zeros((hidden, k, 3))
        p["logits"] = np.pad(p["logits"], ((0, hidden), (0, 0)))
        p["width"] = np.pad(p["width"], ((0, hidden), (0, 0), (0, 0)))
    if covariance != "diag":
        key = "chol_cross" if covariance == "direct" else "cross"
        p[key] = np.zeros((2 + hidden, k, 3))
    if start is not None:
        for name, values in start.items():
            values = np.asarray(values)
            if name not in p or p[name].shape != values.shape:
                raise ValueError(f"Starting diagonal model is incompatible at {name}")
            p[name] = values
    p = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), p)
    state = optimizer.init(p)

    def loss(p, eta, w):
        f, v = prepare(eta, observer, observer_v)
        ll = log_density(*components(p, f), v)
        # Weak shrinkage on interactions and spline coefficients.
        penalty = sum(jnp.sum(a*a) for a in (p["width"][5:], p["logits"][5:], p["stream"][4:]))
        if hidden:
            penalty += jnp.sum(p["mean_head"]**2)
            if covariance != "diag":
                penalty += jnp.sum(p[key][2:]**2)
        return -jnp.average(ll, weights=w) + penalty_weight*penalty

    @jax.jit
    def step(p, state, eta, w):
        g = jax.grad(loss)(p, eta, w)
        updates, state = optimizer.update(g, state)
        return optax.apply_updates(p, updates), state

    for _ in range(steps):
        rows = rng.integers(len(eta), size=batch)
        p, state = step(p, state, eta[rows], weights[rows])
    return jax.tree.map(np.asarray, p)


def fit_spec(eta, weights, recipe):
    """The `velocity_base` spec of `recipe` fitted on training rows (eta (n, 6), catalogue weights).

    `recipe` needs `observer` (the position of the data's origin in the Galactocentric frame,
    kpc) and `observer_v` (its velocity, data units); every other key of `BASE_RECIPE` is
    optional, and `whiten` (default False) is carried into the spec. The stars off the plane
    count `offplane_gain` times as much, through a logistic in |z| about `offplane_height`.
    The returned spec holds the fitted `params` and, as provenance, the resolved recipe.
    """
    from deeppot.fit_all import get_optimizer_and_schedule
    unknown = set(recipe) - RECIPE_KEYS
    if unknown or not {"observer", "observer_v"} <= set(recipe):
        raise ValueError(f"A velocity_base recipe takes observer and observer_v plus any of "
                         f"{sorted(RECIPE_KEYS - {'observer', 'observer_v'})}; got {sorted(recipe)}.")
    r = {**BASE_RECIPE, **recipe}
    observer = np.asarray(r["observer"], "f4")
    height = np.abs(eta[:, 2] + observer[2])
    w = (np.asarray(weights, "f4")
         * (1 + (r["offplane_gain"] - 1) * expit((height - r["offplane_height"]) / r["offplane_width"]))).astype("f4")
    optimizer, _ = get_optimizer_and_schedule(base_lr_options(r["steps"], r["peak_lr"]),
                                              steps_per_epoch=1, epochs=r["steps"])
    p = fit(r["components"], r["covariance"], eta, w, observer=observer, observer_v=r["observer_v"],
            steps=r["steps"], batch=r["batch"], optimizer=optimizer, hidden=r["hidden"],
            network_seed=r["network_seed"], penalty_weight=r["penalty"], rng_seed=r["rng_seed"])
    return dict(observer=observer.tolist(), observer_v=np.asarray(r["observer_v"], "f4").tolist(),
                params={n: a.tolist() for n, a in p.items()}, whiten=bool(r.get("whiten", False)),
                fit={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()})


def whiten_eta(spec, eta, chunk=1 << 18):
    """eta (n, 6) with its velocities replaced by the whitened w of the spec's base (numpy in and out)."""
    base = VelocityMixture(spec, np.zeros(6, "f4"), np.ones(6, "f4"))
    whiten = eqx.filter_jit(lambda b, x, v: b.whiten_velocity(x, v)[0])
    out = np.array(eta, copy=True)
    for i in range(0, len(eta), chunk):
        block = jnp.asarray(eta[i:i+chunk], jnp.float32)
        out[i:i+chunk, 3:] = np.asarray(whiten(base, block[:, :3], block[:, 3:]), dtype=out.dtype)
    return out
