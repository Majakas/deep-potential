"""Parametric Milky Way potentials with trainable parameters, differentiable by JAX.

The few-parameter alternative to the network Phi: a sum of named components whose
parameters train alongside ln n(x) and Omega in the usual potential fit (PhiNN type
'Parametric'). Coordinates are those of every Phi in the library: heliocentric Galactic
Cartesian kpc (x towards the GC, y towards l = 90 deg, z towards the NGP), the GC at
(+r0, 0, 0), Phi in (100 km/s)^2. Inside, X = x - r0, Y = y, and Z = z + z_sun is the
height above the Galactic plane. z_sun is itself a parameter, 20.8 pc unless set (the
plots' convention, `utils.DEFAULT_Z_SUN`).

Why one parameter vector. `potential.build_trainable_filter` freezes leaves by field name
across the whole model, so two components of one kind (a thin and a thick disk) could not
be frozen independently. Here every parameter is an entry of one vector `u`, which starts
at zero: a positive parameter is init * exp(u), any other init + u, so Adam moves every
entry on the same O(1) scale and float32 loses no precision near the start. The free mask
is static, and frozen entries pass through `lax.stop_gradient`. Under the trainer's
optimizer (global-norm clip and RAdam, no weight decay) a zero gradient is a zero update,
so a frozen entry never moves.

Bounds. `bounds={'<component>.<parameter>': (lo, hi)}` keeps a parameter inside
(lo, hi), in ln(value) for a positive parameter and in the value otherwise. A fit on few or
noisy rows otherwise runs along a degenerate direction without end (a halo flattening of 28,
a scale height of zero). The entry u then acts through a saturating shift,
2h tanh(u / 2h) / (1 + tau tanh(u / 2h)), with h and tau set by the distances a and b from
the initial value to the two bounds (h = ab / (a + b), tau = (a - b) / (a + b)). It is zero
with unit slope at u = 0, so a bounded parameter starts where an unbounded one does and takes
the same first steps, and it tends to -a and +b. A parameter that ends at a bound has no
gradient left and was not constrained by the data: `at_bounds` names those, and a fit that has
any is reported with them. A model without bounds computes exactly what it did before.

Components, each `{"kind": ..., "name": ..., <parameter>: <initial value>}` (defaults in
`KINDS`; masses in Msun, lengths in kpc, angles in radians):

    mn3_exp_disk      M, h_R, h_z. An exponential disk with a sech^2 vertical profile as
                      three Miyamoto-Nagai disks: Smith et al. (2015)'s positive-density
                      coefficients, gala's MN3ExponentialDiskPotential(positive_density=True,
                      sech2_z=True). The expansion reproduces the one in
                      `reference_potentials` to machine precision.
    miyamoto_nagai    M, a, b.
    hernquist         M, c.
    nfw               M, r_s, q. gala's scale mass, Phi = -G M ln(1 + r/r_s)/r, with
                      r^2 = R^2 + Z^2/q^2: q < 1 flattens the potential.
    dehnen_bar        A, angle, R_b. galpy's DehnenBarPotential in 3D,
                      A cos 2(phi - phi_bar) (R/r)^2 U(r), U = -(R_b/r)^3 outside R_b and
                      (r/R_b)^3 - 2 inside. A in (100 km/s)^2; `angle` is that of the bar's
                      near end from the GC-Sun line towards l > 0.
    long_murali_bar   M, a, b, c, angle. Long & Murali (1992)'s softened needle: a uniform rod of
                      mass M and half-length a along the bar's major axis, softened by c (prolate)
                      and b (triaxial, 0 unless set), so its density is positive everywhere and it
                      tends to -GM/r. `angle` as for dehnen_bar. Written with asinh in place of the
                      paper's logarithm, whose argument cancels in float32 beside the rod.
    cox_gomez_spiral  rho0, pitch, phase, N, R_s, H, r_ref. Cox & Gomez (2002) as in
                      galpy's SpiralArmsPotential, with their three C_n. rho0 in Msun/kpc^3;
                      pitch > 0 is trailing for the Galaxy's rotation (clockwise from the
                      NGP); `phase` is an arm's azimuth at r_ref (the Sun's radius unless set),
                      measured like phi = atan2(Y, X), so the Sun is at pi. Keep N frozen: an
                      integer N keeps the potential continuous across phi = pi.
    warp              A, R_w, phi_w. No potential of its own: it moves the mid-plane of every
                      disk component (`WARPED_KINDS`) to z_w = A (R - R_w)_+^2 sin(phi - phi_w),
                      phi = atan2(Y, X) (the Sun at pi), so a disk is evaluated at Z - z_w. The
                      bulge, nucleus, halo, bar and spiral keep the flat plane. A is in 1/kpc and
                      may take either sign: with phi_w = pi (the line of nodes along the Sun-GC
                      line), A < 0 lifts the disk at Y > 0 (l = 90 deg) and lowers it at Y < 0, as
                      in the Galaxy. Exact for a slowly bending disk, whose potential follows its
                      mid-plane; the density's second derivative jumps at R_w.

The bars and the spiral are static in the frame of `FrameShift`, so they rotate at Omega, the
fit's one pattern speed.
"""
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from deeppot.utils import DEFAULT_Z_SUN

# Astropy's G, in kpc (100 km/s)^2 / Msun.
G_NATIVE = 4.300917270036279e-10

# Smith et al. (2015), positive density: rows give the masses (M) and radii (h_R) of the three
# Miyamoto-Nagai disks as polynomials in b/h_R, coefficients of (x^4, x^3, x^2, x, 1).
MN3_POSITIVE_DENSITY = np.array([
    [0.0036, -0.0330, 0.1117, -0.1335, 0.1749],
    [-0.0131, 0.1090, -0.3035, 0.2921, -5.7976],
    [-0.0048, 0.0454, -0.1425, 0.1012, 6.7120],
    [-0.0158, 0.0993, -0.2070, -0.7089, 0.6445],
    [-0.0319, 0.1514, -0.1279, -0.9325, 2.6836],
    [-0.0326, 0.1816, -0.2943, -0.6329, 2.3193],
])
COX_GOMEZ_C = (8 / (3 * math.pi), 0.5, 8 / (15 * math.pi))


def miyamoto_nagai(R2, z, gm, a, b):
    return -gm / jnp.sqrt(R2 + (a + jnp.sqrt(z * z + b * b))**2)


def hernquist(r, gm, c):
    return -gm / (r + c)


def nfw(r, gm, r_s):
    return -gm * jnp.log1p(r / r_s) / r


def mn3_expansion(M, h_R, h_z):
    """(masses (3,), radii (3,), b) of the three Miyamoto-Nagai disks of a sech^2
    exponential disk of mass M, scale length h_R and scale height h_z. Traced by JAX when any
    input is a jax array, else exact numpy float64."""
    xp = jnp if any(isinstance(v, jax.Array) for v in (M, h_R, h_z)) else np
    x = h_z / h_R
    b = h_R * (-0.033 * x**3 + 0.262 * x**2 + 0.659 * x)
    xb = b / h_R
    powers = xp.stack([xb**4, xb**3, xb**2, xb, xp.ones_like(xb)])
    k = xp.asarray(MN3_POSITIVE_DENSITY, dtype=powers.dtype)
    return M * (k[:3] @ powers), h_R * (k[3:] @ powers), b


def _mn3_exp_disk(X, Y, Z, M, h_R, h_z):
    masses, radii, b = mn3_expansion(M, h_R, h_z)
    R2 = X * X + Y * Y
    return sum(miyamoto_nagai(R2, Z, G_NATIVE * masses[i], radii[i], b) for i in range(3))


def _miyamoto_nagai(X, Y, Z, M, a, b):
    return miyamoto_nagai(X * X + Y * Y, Z, G_NATIVE * M, a, b)


def _hernquist(X, Y, Z, M, c):
    return hernquist(jnp.sqrt(X * X + Y * Y + Z * Z), G_NATIVE * M, c)


def _nfw(X, Y, Z, M, r_s, q):
    return nfw(jnp.sqrt(X * X + Y * Y + (Z / q)**2), G_NATIVE * M, r_s)


def _dehnen_bar(X, Y, Z, A, angle, R_b):
    # cos 2(phi - phi_bar) R^2 = (X^2 - Y^2) cos 2angle - 2XY sin 2angle, phi_bar = pi - angle.
    r2 = X * X + Y * Y + Z * Z
    r = jnp.sqrt(r2)
    U = jnp.where(r >= R_b, -(R_b / r)**3, (r / R_b)**3 - 2)
    return A * ((X * X - Y * Y) * jnp.cos(2 * angle) - 2 * X * Y * jnp.sin(2 * angle)) / r2 * U


def _long_murali_bar(X, Y, Z, M, a, b, c, angle):
    # x_b runs along the bar at phi_bar = pi - angle. With s^2 = y_b^2 + (b + sqrt(Z^2 + c^2))^2,
    # ln[(x_b - a + T_-) / (x_b + a + T_+)] = -asinh((a - x_b) / s) - asinh((a + x_b) / s).
    xb = -X * jnp.cos(angle) + Y * jnp.sin(angle)
    yb = X * jnp.sin(angle) + Y * jnp.cos(angle)
    s = jnp.sqrt(yb * yb + (b + jnp.sqrt(Z * Z + c * c))**2)
    return -G_NATIVE * M / (2 * a) * (jnp.arcsinh((a - xb) / s) + jnp.arcsinh((a + xb) / s))


def _warp_height(X, Y, A, R_w, phi_w):
    # sin(phi - phi_w) = (Y cos phi_w - X sin phi_w) / R, without atan2's undefined gradient at R = 0.
    R = jnp.sqrt(X * X + Y * Y + 1e-12)
    return A * jnp.maximum(R - R_w, 0.)**2 * (Y * jnp.cos(phi_w) - X * jnp.sin(phi_w)) / R


def _logcosh(x):
    a = jnp.abs(x)
    return a + jnp.log1p(jnp.exp(-2 * a)) - math.log(2)


def _cox_gomez_spiral(X, Y, Z, rho0, pitch, phase, N, R_s, H, r_ref):
    R = jnp.sqrt(X * X + Y * Y)
    gamma = N * (jnp.arctan2(Y, X) - phase - jnp.log(R / r_ref) / jnp.tan(pitch))
    out = 0.
    for n, C in enumerate(COX_GOMEZ_C, start=1):
        K = n * N / (R * jnp.abs(jnp.sin(pitch)))
        KH = K * H
        beta = KH * (1 + 0.4 * KH)
        D = (1 + KH + 0.3 * KH**2) / (1 + 0.3 * KH)
        out = out + C / (K * D) * jnp.cos(n * gamma) * jnp.exp(-beta * _logcosh(K * Z / beta))
    return -4 * math.pi * G_NATIVE * H * rho0 * jnp.exp(-(R - r_ref) / R_s) * out


# kind: (function, ((parameter, positive, default), ...)). A default of None must be given;
# r_ref's None means the Sun's radius r0.
KINDS = {
    'mn3_exp_disk': (_mn3_exp_disk, (('M', True, None), ('h_R', True, None), ('h_z', True, None))),
    'miyamoto_nagai': (_miyamoto_nagai, (('M', True, None), ('a', True, None), ('b', True, None))),
    'hernquist': (_hernquist, (('M', True, None), ('c', True, None))),
    'nfw': (_nfw, (('M', True, None), ('r_s', True, None), ('q', True, 1.0))),
    'dehnen_bar': (_dehnen_bar, (('A', True, None), ('angle', False, None), ('R_b', True, None))),
    'long_murali_bar': (_long_murali_bar, (('M', True, None), ('a', True, None), ('b', False, 0.0), ('c', True, None),
                                           ('angle', False, None))),
    'cox_gomez_spiral': (_cox_gomez_spiral, (('rho0', True, None), ('pitch', False, None), ('phase', False, None),
                                             ('N', False, 2.0), ('R_s', True, 7.0), ('H', True, 0.18),
                                             ('r_ref', True, None))),
    'warp': (None, (('A', False, None), ('R_w', True, None), ('phi_w', False, None))),
}
WARPED_KINDS = ('mn3_exp_disk', 'miyamoto_nagai')

# gala 1.12's MilkyWayPotential(version='v2'), MilkyWayPotential2022.
MW2022 = (
    dict(kind='mn3_exp_disk', name='disk', M=4.7717e10, h_R=2.6, h_z=0.3),
    dict(kind='hernquist', name='bulge', M=5e9, c=1.0),
    dict(kind='hernquist', name='nucleus', M=1.8142e9, c=0.0688867),
    dict(kind='nfw', name='halo', M=5.5427e11, r_s=15.626),
)


class ParametricPotential(eqx.Module):
    """Phi(q) as a sum of named components; see the module docstring.

    Args:
        components: list of component dicts, each with `kind`, `name` and its parameters.
        r0: the GC's distance from the Sun (kpc), not a parameter.
        z_sun: the Sun's height above the plane (kpc), the parameter `z_sun`.
        free: names of the trainable parameters, `<component>.<parameter>` or `z_sun`.
        bounds: {name: (lo, hi)} for parameters kept inside (lo, hi); lo < initial value < hi.
    Other keyword arguments (PhiNN's `type`, fit_all's `scale`) are ignored.
    """
    u: jax.Array
    r0: float = eqx.field(static=True)
    names: tuple = eqx.field(static=True)
    init: tuple = eqx.field(static=True)
    positive: tuple = eqx.field(static=True)
    free: tuple = eqx.field(static=True)
    blocks: tuple = eqx.field(static=True)   # (kind, name, first index, n parameters)
    bounded: tuple = eqx.field(static=True)  # (index, a, b) per bounded parameter: its distances to lo and hi

    def __init__(self, components, r0=8.277, z_sun=DEFAULT_Z_SUN, free=(), bounds=None, **kwargs):
        self.r0 = float(r0)
        names, init, positive, blocks = ['z_sun'], [float(z_sun)], [False], []
        for comp in components:
            comp = dict(comp)
            kind, name = comp.pop('kind'), comp.pop('name')
            if kind not in KINDS:
                raise ValueError(f'unknown component kind {kind!r}; known: {sorted(KINDS)}')
            spec = KINDS[kind][1]
            unknown = set(comp) - {p for p, _, _ in spec}
            if unknown:
                raise ValueError(f'component {name!r} ({kind}) has unknown parameters {sorted(unknown)}')
            blocks.append((kind, name, len(names), len(spec)))
            for p, pos, default in spec:
                v = comp.get(p, default)
                if v is None and p == 'r_ref':
                    v = self.r0
                if v is None:
                    raise ValueError(f'component {name!r} ({kind}) needs {p}')
                if pos and not v > 0:
                    raise ValueError(f'{name}.{p} must be positive, not {v}')
                names.append(f'{name}.{p}')
                init.append(float(v))
                positive.append(pos)
        if len(set(names)) != len(names):
            raise ValueError(f'component names repeat: {names}')
        unknown = set(free) - set(names)
        if unknown:
            raise ValueError(f'free names unknown parameters {sorted(unknown)}; parameters: {names}')
        self.names, self.init, self.positive, self.blocks = tuple(names), tuple(init), tuple(positive), tuple(blocks)
        self.free = tuple(n in set(free) for n in names)
        self.u = jnp.zeros(len(names), dtype=jnp.float32)
        bounds = dict(bounds or {})
        unknown = set(bounds) - set(names)
        if unknown:
            raise ValueError(f'bounds names unknown parameters {sorted(unknown)}; parameters: {names}')
        bounded = []
        for i, n in enumerate(names):
            if n in bounds:
                lo, hi = (float(b) for b in bounds[n])
                if not (lo < init[i] < hi) or (positive[i] and lo <= 0):
                    raise ValueError(f'{n}: bounds ({lo}, {hi}) must contain the initial value {init[i]}'
                                     + (' and be positive' if positive[i] else ''))
                to = (lambda v: math.log(v)) if positive[i] else (lambda v: v)
                bounded.append((i, to(init[i]) - to(lo), to(hi) - to(init[i])))
        self.bounded = tuple(bounded)

    def _shift(self):
        """What is added to the initial value (to its logarithm, for a positive parameter): u, or the saturating
        shift of a bounded parameter."""
        u = jnp.where(jnp.array(self.free), self.u, jax.lax.stop_gradient(self.u))
        if self.bounded:
            idx, a, b = (np.array(c) for c in zip(*self.bounded))
            h2 = jnp.asarray(2 * a * b / (a + b), dtype=u.dtype)
            T = jnp.tanh(u[idx] / h2)
            u = u.at[idx].set(h2 * T / (1 + jnp.asarray((a - b) / (a + b), dtype=u.dtype) * T))
        return u

    def values(self):
        """The physical parameters, a vector in the order of `names`."""
        u = self._shift()
        init = jnp.array(self.init, dtype=u.dtype)
        return jnp.where(jnp.array(self.positive), init * jnp.exp(u), init + u)

    def at_bounds(self, tol=0.01):
        """{name: 'lower' or 'upper'} of the bounded parameters within `tol` of a bound, as a fraction of the
        bounded range (in ln(value) for a positive parameter). Such a parameter was stopped by its bound."""
        shift = np.asarray(self._shift(), dtype=float)
        out = {}
        for i, a, b in self.bounded:
            t = (shift[i] + a) / (a + b)
            if t < tol or t > 1 - tol:
                out[self.names[i]] = 'lower' if t < tol else 'upper'
        return out

    def __call__(self, q, only=None):
        """Phi at one point q (3,); with `only` (a component name) that component alone."""
        v = self.values()
        X, Y, Z = q[0] - self.r0, q[1], q[2] + v[0]
        Z_disk = Z
        for kind, _, i, n in self.blocks:
            if kind == 'warp':
                Z_disk = Z_disk - _warp_height(X, Y, *(v[i + k] for k in range(n)))
        phi = 0.
        for kind, name, i, n in self.blocks:
            if kind != 'warp' and (only is None or only == name):
                z = Z_disk if kind in WARPED_KINDS else Z
                phi = phi + KINDS[kind][0](X, Y, z, *(v[i + k] for k in range(n)))
        return phi

    def named_values(self):
        return dict(zip(self.names, np.asarray(self.values(), dtype=float).tolist()))

    def free_values(self):
        """{'phi.<name>': value} of the trainable parameters, logged per epoch by the trainer."""
        return {f'phi.{n}': v for (n, v), f in zip(self.named_values().items(), self.free) if f}

    def summary(self, halo='halo'):
        """Parameters and derived quantities at the Sun's (R, phi) in the plane: v_c (km/s),
        rho and the `halo` component's rho_dm (Msun/pc^3), and Sigma within |Z| < 1.1 kpc
        (Msun/pc^2, the integral of the Poisson density). A Dehnen bar also gets <name>.A_Rb3, its
        quadrupole A R_b^3 ((100 km/s)^2 kpc^3): beyond R_b the bar depends on A and R_b only through it."""
        v = self.named_values()
        in_plane = jnp.array([0., 0., -v['z_sun']])
        to_rho = 1 / (4 * math.pi * G_NATIVE) / 1e9          # Laplacian -> Msun/pc^3
        lap = lambda f: lambda q: jnp.trace(jax.hessian(f)(q))
        vc2 = self.r0 * -jax.grad(self)(in_plane)[0]           # R dPhi/dR, R-hat = -x-hat at the Sun
        z = jnp.linspace(-1.1, 1.1, 441)
        q = jnp.stack([jnp.zeros_like(z), jnp.zeros_like(z), z - v['z_sun']], axis=1)
        rho_z = jax.vmap(lap(self))(q) * to_rho
        out = dict(v)
        out.update(v_c_sun=float(np.sqrt(max(float(vc2), 0.)) * 100), rho_sun=float(lap(self)(in_plane) * to_rho),
                   Sigma_1p1=float(jnp.trapezoid(rho_z, z) * 1e3))
        for kind, name, _, _ in self.blocks:
            if kind == 'dehnen_bar':
                out[f'{name}.A_Rb3'] = v[f'{name}.A'] * v[f'{name}.R_b']**3
        if any(name == halo for _, name, _, _ in self.blocks):
            out['rho_dm_sun'] = float(lap(lambda x: self(x, only=halo))(in_plane) * to_rho)
        return out
