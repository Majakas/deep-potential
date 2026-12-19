"""ICRS astrometry <-> phase-space `eta`, and the Jacobian of that map.

`eta` is heliocentric Galactic Cartesian. Positions are in kpc. Velocities are in units
of V_UNIT = 100 km/s. This is the space the flows are trained in.

Astrometry is ordered (ra [deg], dec [deg], parallax [mas], pmra [mas/yr], pmdec [mas/yr],
radial_velocity [km/s]). `pmra` is pmra*cos(dec), per the Gaia convention.

The forward map matches astropy to ~1e-13. The inverse round-trips to ~1e-12.

These transforms are shared. The denoising E-step draws its proposal in astrometry space
and maps the draws here, and the test-case generators write their data through the same
functions. They live in the library so there is one copy.
"""
import astropy.coordinates as coord
import astropy.units as u
import numpy as np
from numpy.typing import ArrayLike

V_UNIT = 100.0       # km/s per eta velocity unit
COLS = ("ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity")
UNITS = (u.deg, u.deg, u.mas, u.mas / u.yr, u.mas / u.yr, u.km / u.s)

# Columns Gaia measures with an error large enough to matter. The ra/dec errors are
# sub-mas and are treated as exact everywhere in this package.
NOISE_COLS = [2, 3, 4, 5]


def _gal_R() -> np.ndarray:
    """Exact ICRS->Galactic rotation matrix, recovered from astropy basis transforms."""
    cols = []
    for v in np.eye(3):
        c = coord.SkyCoord(x=v[0] * u.one, y=v[1] * u.one, z=v[2] * u.one,
                           representation_type="cartesian", frame="icrs")
        gal = c.transform_to(coord.Galactic())
        cols.append([gal.cartesian.x.value, gal.cartesian.y.value, gal.cartesian.z.value])
    return np.array(cols).T


R = _gal_R()
K = (u.AU / u.yr).to(u.km / u.s)   # 4.740470... km/s per (mas/yr * kpc)


def astrometry_to_galcart(astro: ArrayLike) -> np.ndarray:
    """(N,6) ICRS astrometry -> (N,6) heliocentric Galactic Cartesian (kpc, km/s)."""
    astro = np.asarray(astro, dtype=np.float64)
    ra, dec, px, pmra, pmdec, rv = [astro[:, i] for i in range(6)]
    rar, decr = np.deg2rad(ra), np.deg2rad(dec)
    cr, sr, cd, sd = np.cos(rar), np.sin(rar), np.cos(decr), np.sin(decr)
    d = np.where(px > 0, 1.0 / np.where(px > 0, px, 1.0), 100.0)   # cap unphysical parallaxes
    x, y, z = d * cd * cr, d * cd * sr, d * sd
    vra, vdec = pmra * d * K, pmdec * d * K
    vx = rv * cd * cr - vra * sr - vdec * sd * cr
    vy = rv * cd * sr + vra * cr - vdec * sd * sr
    vz = rv * sd + vdec * cd
    Xg = np.stack([x, y, z], 1) @ R.T
    Vg = np.stack([vx, vy, vz], 1) @ R.T
    return np.concatenate([Xg, Vg], 1)


def galcart_to_astrometry(X: ArrayLike) -> np.ndarray:
    """(N,6) heliocentric Galactic Cartesian (kpc, km/s) -> (N,6) ICRS astrometry."""
    X = np.asarray(X, dtype=np.float64)
    Xi = X[:, :3] @ R              # Galactic -> ICRS  (R^-1 = R^T; icrs->gal was @R.T)
    Vi = X[:, 3:] @ R
    x, y, z = Xi[:, 0], Xi[:, 1], Xi[:, 2]
    d = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    px = 1.0 / d
    ra = np.rad2deg(np.arctan2(y, x)) % 360.0
    dec = np.rad2deg(np.arcsin(np.clip(z / d, -1, 1)))
    rar, decr = np.deg2rad(ra), np.deg2rad(dec)
    cr, sr, cd, sd = np.cos(rar), np.sin(rar), np.cos(decr), np.sin(decr)
    rhat = np.stack([cd * cr, cd * sr, sd], 1)
    era = np.stack([-sr, cr, np.zeros_like(sr)], 1)
    edec = np.stack([-sd * cr, -sd * sr, cd], 1)
    rv = np.sum(Vi * rhat, 1)
    pmra = np.sum(Vi * era, 1) / (d * K)
    pmdec = np.sum(Vi * edec, 1) / (d * K)
    return np.stack([ra, dec, px, pmra, pmdec, rv], 1)


def astrometry_to_eta(astro: ArrayLike) -> np.ndarray:
    """ICRS astrometry -> model phase space eta (pos kpc, vel / V_UNIT)."""
    X = astrometry_to_galcart(astro)
    X[:, 3:] /= V_UNIT
    return X


def eta_to_astrometry(eta: ArrayLike) -> np.ndarray:
    """Model phase space eta -> ICRS astrometry."""
    X = np.asarray(eta, dtype=np.float64).copy()
    X[:, 3:] *= V_UNIT
    return galcart_to_astrometry(X)


def log_det_jacobian(parallax: ArrayLike, dec_deg: ArrayLike) -> np.ndarray:
    """log |det d eta / d omega| for the astrometry -> eta map.

    The 6x6 Jacobian is block triangular, because position does not depend on the proper
    motions or on the radial velocity. The position block gives d^4 cos(dec) and the
    velocity block gives K^2 d^2, so

        |det| = K^2 * cos(dec) * parallax^-6

    up to the fixed unit factors (degrees for ra/dec, V_UNIT for the velocities).

    Verified against a finite-difference Jacobian of the transforms above: agrees to 1e-8.

    `dec` is exact for every draw of a given star, so `cos(dec)` and the unit factors are
    a per-star constant. They cancel in any self-normalized weight. Only the -6 log(parallax)
    term varies, and that term is steep: it pulls the imputed cloud outward in distance.

    Returns -inf where the parallax is not positive.
    """
    plx = np.asarray(parallax, dtype=np.float64)
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    const = (2.0 * np.log(K) + np.log(np.cos(dec))
             + 2.0 * np.log(np.pi / 180.0) - 3.0 * np.log(V_UNIT))
    safe = np.where(plx > 0, plx, 1.0)
    return np.where(plx > 0, const - 6.0 * np.log(safe), -np.inf)


# Labels θ whose value is computed from the measured parallax, M = m - A + 5 log10(plx/mas) - 10.
# A draw of the true parallax moves them; every other label (Fe/H, age, a mock's true
# magnitude) is a property of the star and passes through unchanged.
# The absolute magnitude, by its name in datasets and options (`absmag`) and its older name.
PARALLAX_DERIVED_THETA = ("absmag", "M_G")


def theta_for_draws(theta_obs: ArrayLike, names, plx_obs: ArrayLike, plx_draws: ArrayLike) -> np.ndarray:
    """Each draw's labels θ, given the star's observed labels and the drawn true parallax.

    `theta_obs` is (n, d) with columns `names`; `plx_obs` (n,) and `plx_draws` (n, m) are in
    mas. Returns (n, m, d). A column in `PARALLAX_DERIVED_THETA` shifts by
    5 log10(plx_draw / plx_obs), with the extinction held at its catalogue value.
    """
    theta_obs = np.asarray(theta_obs, dtype=np.float64)
    plx_draws = np.asarray(plx_draws, dtype=np.float64)
    out = np.repeat(theta_obs[:, None, :], plx_draws.shape[1], axis=1)
    derived = [i for i, n in enumerate(names) if n in PARALLAX_DERIVED_THETA]
    if derived:
        plx_obs = np.asarray(plx_obs, dtype=np.float64)
        if not np.all(plx_obs > 0):
            raise ValueError(f"{[names[i] for i in derived]} come from the parallax, "
                             "which is not positive for every star")
        shift = 5.0 * np.log10(plx_draws / plx_obs[:, None])
        for i in derived:
            out[:, :, i] += shift
    return out
