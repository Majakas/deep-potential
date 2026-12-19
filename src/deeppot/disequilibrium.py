"""Experimental disequilibrium terms of the CBE residual. On trial, not production.

The frame (`potential.FrameShift`) states how f changes in time: it turns at Omega(R) and tilts at omega_perp(r).
Each term here is one more such statement, a rate T added to the residual, R = R_0 + T, with T the d ln f / dt that
the term assigns. With g_p = d ln p / dq, s = d ln p / dv, g_n = d ln n / dq, G = g_p + g_n, the Galactocentric
cylindrical (R, phi) of the frame (phi right-handed, atan2(Y, X) about +z), and zeta the height above the layer's mid-plane:

    split     T = -dOmega(R) d ln n / dphi                       n's pattern turns at Omega + dOmega; p's at Omega
    shear     T = -gamma(R) W(zeta) (V_phi - mu_phi) s_R         dV_R/dt = gamma (V_phi - mu_phi): the velocity ellipsoid
                                                                 shears, d Cov(V_R, V_phi)/dt = gamma Var(V_phi)
    bend      T = -B(R, phi) G_z                                 the layer moves vertically at B (u_z of the frame)
    breathe   T = -kappa(R) [zeta G_z - (V_z - mu_z) s_z]        dzeta/dt = kappa zeta, dV_z/dt = -kappa (V_z - mu_z)

mu(x) is the local mean velocity. With it, shear changes neither n nor the mean velocity (its zeroth and first
velocity moments vanish), so it cannot pass as a force; -gamma V_phi s_R without the mean is the canonical frame's
-L_z Omega'(R) term (gamma = -R Omega'), whose mean Phi absorbs. Breathing is a volume-preserving flow in (zeta, V_z).
Bending is the tilt rate's u_z without its m = 1 shape and without the turn of the velocities. Split is the one term
that acts on n alone, so it needs the conditional fit (ln p from the flow, ln n a network).

Everything is off unless `frameshift_opts` has a `disequilibrium` block, the keyword arguments of `Disequilibrium`:

    "disequilibrium": {"shear": 0.0, "shear_taper": [0.2, 0.6]}          # one scalar gamma, initial value 0
    "disequilibrium": {"bend_m": [0], "knots": [2.3, 4.3, ..., 14.3]}    # B(R), a cubic B-spline

A float is one number for the whole volume; a list is the coefficients of a B-spline in R on `knots`. Rates are in
units of `scale` (0.01: 1 km/s/kpc in Gaia units, 1.0227 per Gyr) and B in `scale` velocity units (1 km/s), so the
optimiser moves them as it moves the tilt coefficients.

mu is a table on a heliocentric grid, the mean of the training rows' velocities (`mean_velocity_table`), filled by
`prepare` when training starts and saved with the checkpoint. It is NaN until then, so a residual from an unprepared
model is NaN and not silently wrong.

To walk back: delete this module, tests/test_disequilibrium.py and the four places in potential.py marked
`disequilibrium`. With no block the frame has no leaf from here, so checkpoints are as they were.
"""
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates
from jaxtyping import Array

TERMS = ("split", "shear", "bend", "breathe")


class Disequilibrium(eqx.Module):
    """The terms of the module docstring. A term is None when off. Held by `FrameShift.diseq`.

    Args:
        split, shear, breathe (float, list or None): the initial value, a number or B-spline coefficients.
        bend_m (list of int or None): the azimuthal orders of B(R, phi) = sum_m [c_m(R) cos m phi + s_m(R) sin m phi],
            each profile a B-spline on `knots`; m = 0 has no sine. m = 1 is the tilt rate's shape: leave it to the tilt.
        bend (list or None): its initial coefficients, flat, (components * basis functions,); zeros by default.
        <term>_trainable (bool): False holds the term at its initial value.
        knots (list): breakpoints in R (kpc) of every spline here; `spline_degree` 3.
        shear_taper ([a, b] or None): W = 1 for |zeta| <= a, 0 for |zeta| >= b (kpc), a smooth step between; None: W = 1.
        layer_r, layer_tilt_x, layer_tilt_y: the mid-plane's tilt t(r) at spherical radii r, as FrameShift's `warp_r`
            (height z0 = -(t_x X + t_y Y)); None: a flat plane. `z_sun`: the Sun's height above it (kpc).
        mean_extent, mean_cell (kpc): the table's half-size and node spacing, about the heliocentric origin.
        scale: the unit of the coefficients.
    """
    split: Optional[Array] = None
    shear: Optional[Array] = None
    bend: Optional[Array] = None
    breathe: Optional[Array] = None
    mean_v: Optional[Array] = None
    split_trainable: Optional[bool] = None
    shear_trainable: Optional[bool] = None
    bend_trainable: Optional[bool] = None
    breathe_trainable: Optional[bool] = None
    mean_v_trainable: Optional[bool] = None     # False: `build_trainable_filter` then holds the table
    knots: Optional[tuple] = eqx.field(static=True, default=None)
    spline_degree: int = eqx.field(static=True, default=3)
    bend_m: Optional[tuple] = eqx.field(static=True, default=None)
    shear_taper: Optional[tuple] = eqx.field(static=True, default=None)
    layer_r: Optional[tuple] = eqx.field(static=True, default=None)
    layer_tilt_x: Optional[tuple] = eqx.field(static=True, default=None)
    layer_tilt_y: Optional[tuple] = eqx.field(static=True, default=None)
    z_sun: float = eqx.field(static=True, default=0.0208)
    mean_extent: float = eqx.field(static=True, default=6.0)
    mean_cell: float = eqx.field(static=True, default=0.5)
    scale: float = eqx.field(static=True, default=0.01)

    def __init__(self, split=None, shear=None, bend=None, breathe=None, bend_m=None,
                 split_trainable=True, shear_trainable=True, bend_trainable=True, breathe_trainable=True,
                 knots=None, spline_degree=3, shear_taper=None, layer_r=None, layer_tilt_x=None, layer_tilt_y=None,
                 z_sun=0.0208, mean_extent=6.0, mean_cell=0.5, scale=0.01):
        self.knots = None if knots is None else tuple(float(k) for k in knots)
        self.spline_degree = int(spline_degree)
        n_basis = None if self.knots is None else len(self.knots) - 1 + self.spline_degree
        self.bend_m = None if bend_m is None else tuple(int(m) for m in bend_m)
        if self.bend_m is None and bend is not None:
            raise ValueError("bend is given without bend_m")
        if self.bend_m is not None:
            if n_basis is None or len(self.bend_m) == 0 or min(self.bend_m) < 0 or len(set(self.bend_m)) != len(self.bend_m):
                raise ValueError(f"bend_m must be distinct orders >= 0 and needs knots, not {bend_m} with knots {knots}")
            n_bend = sum(1 if m == 0 else 2 for m in self.bend_m) * n_basis
            bend = np.zeros(n_bend) if bend is None else bend
        given = dict(split=split, shear=shear, bend=bend, breathe=breathe)
        flags = dict(split=split_trainable, shear=shear_trainable, bend=bend_trainable, breathe=breathe_trainable)
        if all(v is None for v in given.values()):
            raise ValueError(f"a disequilibrium block turns on at least one of {TERMS}")
        for name, value in given.items():
            if value is not None:
                value = jnp.asarray(value, dtype=jnp.float32)
                size = n_bend if name == "bend" else n_basis
                if value.shape != (size,) and (name == "bend" or value.ndim != 0):
                    raise ValueError(f"{name} has shape {value.shape}: give {'' if name == 'bend' else 'a number or, with knots, '}"
                                     f"({size},) coefficients")
            setattr(self, name, value)
            setattr(self, f"{name}_trainable", None if value is None else bool(flags[name]))
        self.shear_taper = None if shear_taper is None else tuple(float(v) for v in shear_taper)
        if self.shear_taper is not None and not 0 <= self.shear_taper[0] < self.shear_taper[1]:
            raise ValueError(f"shear_taper must be [a, b] with 0 <= a < b, not {shear_taper}")
        layer = (layer_r, layer_tilt_x, layer_tilt_y)
        if any(v is None for v in layer) != all(v is None for v in layer):
            raise ValueError("give layer_r, layer_tilt_x and layer_tilt_y together")
        self.layer_r, self.layer_tilt_x, self.layer_tilt_y = (None if v is None else tuple(float(x) for x in v) for v in layer)
        if self.layer_r is not None and not len(self.layer_r) == len(self.layer_tilt_x) == len(self.layer_tilt_y) >= 2:
            raise ValueError("layer_r, layer_tilt_x and layer_tilt_y must share a length of at least 2")
        self.z_sun, self.mean_extent, self.mean_cell, self.scale = float(z_sun), float(mean_extent), float(mean_cell), float(scale)
        if self.shear is None and self.breathe is None:
            self.mean_v = self.mean_v_trainable = None
        else:
            n = self.n_nodes
            self.mean_v, self.mean_v_trainable = jnp.full((n, n, n, 3), jnp.nan, dtype=jnp.float32), False

    @property
    def n_nodes(self):
        return int(round(2 * self.mean_extent / self.mean_cell)) + 1

    def profile(self, coef, R):
        """A coefficient's value at R, in model units: the number itself, or its B-spline on `knots`."""
        if coef.ndim == 0:
            return self.scale * coef + jnp.zeros_like(R)
        from deeppot.potential import bspline_basis      # potential imports this module
        return self.scale * (bspline_basis(R, self.knots, self.spline_degree)[0] @ coef)

    def bend_of(self, R, phi):
        """B(R, phi), the layer's vertical speed in model velocity units."""
        from deeppot.potential import bspline_basis
        basis = bspline_basis(R, self.knots, self.spline_degree)[0]
        coef = self.bend.reshape(-1, basis.shape[-1])
        shapes = [f(m * phi) for m in self.bend_m for f in ((jnp.cos,) if m == 0 else (jnp.cos, jnp.sin))]
        return self.scale * sum(a * (basis @ c) for a, c in zip(shapes, coef))

    def zeta(self, X, Y, z):
        """Height above the layer's mid-plane, from the Galactocentric X, Y and the heliocentric z."""
        zeta = z + self.z_sun
        if self.layer_r is not None:
            r, knots = jnp.sqrt(X**2 + Y**2 + zeta**2), jnp.asarray(self.layer_r, dtype=jnp.float32)
            tx = jnp.interp(r, knots, jnp.asarray(self.layer_tilt_x, dtype=jnp.float32))
            ty = jnp.interp(r, knots, jnp.asarray(self.layer_tilt_y, dtype=jnp.float32))
            zeta = zeta + tx * X + ty * Y
        return zeta

    def mean(self, q):
        """The local mean velocity (n, 3) at heliocentric q, linear between the table's nodes, constant beyond them."""
        c = (q + self.mean_extent) / self.mean_cell
        table = jax.lax.stop_gradient(self.mean_v)
        return jnp.stack([map_coordinates(table[..., k], [c[:, 0], c[:, 1], c[:, 2]], order=1, mode="nearest")
                          for k in range(3)], axis=1)

    def rate(self, frame, q, p, gq, gp, gn=None):
        """T (n,), to add to the CBE residual. `frame` gives r0; gq, gp are the gradients of ln p (of ln f without an
        ln n network) and gn that of ln n, or None without one."""
        X, Y, z = q[:, 0] - frame.r0, q[:, 1], q[:, 2]
        R = jnp.sqrt(X**2 + Y**2 + 1e-12)
        Gz = gq[:, 2] if gn is None else gq[:, 2] + gn[:, 2]
        T = jnp.zeros_like(R)
        if self.split is not None:
            if gn is None:
                raise ValueError("the split term acts on ln n: it needs the conditional fit with an ln n network")
            T = T - self.profile(self.split, R) * (X * gn[:, 1] - Y * gn[:, 0])
        if self.bend is not None:
            T = T - self.bend_of(R, jnp.arctan2(Y, X)) * Gz
        if self.mean_v is not None:
            dV, zeta = p - self.mean(q), self.zeta(X, Y, z)      # the frame's v0 cancels in V - mu
            if self.shear is not None:
                W = 1.0
                if self.shear_taper is not None:
                    a, b = self.shear_taper
                    t = jnp.clip((b - jnp.abs(zeta)) / (b - a), 0.0, 1.0)
                    W = t * t * (3 - 2 * t)
                T = T - self.profile(self.shear, R) * W * (X * dV[:, 1] - Y * dV[:, 0]) * (X * gp[:, 0] + Y * gp[:, 1]) / R**2
            if self.breathe is not None:
                T = T - self.profile(self.breathe, R) * (zeta * Gz - dV[:, 2] * gp[:, 2])
        return T


def mean_velocity_table(q, p, extent, cell, min_weight=20.0):
    """The mean of p on the nodes of a cubic grid of spacing `cell` over [-extent, extent]^3: each row is shared
    between the eight nodes around it with the weights of linear interpolation, so `Disequilibrium.mean` reads back a
    smooth field. A node with less than `min_weight` rows takes the nearest supported node's mean. Returns (n, n, n, 3).
    """
    from scipy.ndimage import distance_transform_edt
    n = int(round(2 * extent / cell)) + 1
    c = np.clip((np.asarray(q, dtype=np.float64) + extent) / cell, 0, n - 1 - 1e-9)
    i0 = np.floor(c).astype(np.int64)
    f = c - i0
    p = np.asarray(p, dtype=np.float64)
    wsum, vsum = np.zeros(n**3), np.zeros((3, n**3))
    for corner in np.ndindex(2, 2, 2):
        w = np.prod([f[:, k] if d else 1 - f[:, k] for k, d in enumerate(corner)], axis=0)
        idx = np.ravel_multi_index(tuple(i0[:, k] + d for k, d in enumerate(corner)), (n, n, n))
        wsum += np.bincount(idx, w, minlength=n**3)
        for k in range(3):
            vsum[k] += np.bincount(idx, w * p[:, k], minlength=n**3)
    ok = (wsum >= min_weight).reshape(n, n, n)
    if not ok.any():
        raise ValueError(f"no node of the mean-velocity table has {min_weight} rows: {len(p)} rows, cell {cell} kpc")
    mean = (vsum / np.maximum(wsum, 1e-30)).T.reshape(n, n, n, 3)
    nearest = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return mean[tuple(nearest)].astype(np.float32)


def prepare(model, q, p):
    """`model` with its mean-velocity table filled from the training rows (q, p); `model` itself if it has none."""
    frame = model.frameshift_model
    d = None if frame is None else frame.diseq
    if d is None or d.mean_v is None:
        return model
    table = mean_velocity_table(q, p, d.mean_extent, d.mean_cell)
    print(f"Disequilibrium: mean-velocity table of {d.n_nodes}^3 nodes ({d.mean_cell} kpc) from {len(q):,} training rows.")
    return eqx.tree_at(lambda m: m.frameshift_model.diseq.mean_v, model, jnp.asarray(table))
