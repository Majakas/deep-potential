"""Projection figures of a tracer sample: the flow benchmark's 1D and 2D marginals, plus metallicity
and kinematic projections, drawn from the data alone or beside the flow's own draw.

Five families, one folder each:
  spatial  positions: x-y, R-z, R(phi - 180 deg)-z, r-l, l-cos(90 deg - b)
  6d       velocities against positions and each other, L_z-J_R, the r < zoom_radius zooms, the
           velocity dispersion maps and, with astrometry, the per-star velocity error maps
  feh      median [Fe/H] maps, the 1D [Fe/H] histogram, sliding-window [Fe/H] animations
  absmag   the same figures for the absolute magnitude M_G (`theta` column `absmag`)
  pop      the animations with a frame per population of a mixture run (one-hot `theta` columns `pop_<name>`)
The last three are label families (`LABEL_FAMILIES`): one set of figures for a column of `theta`, named
by the column (`1d_<label>`, `median_<label>_*`, `<label>/gifs/`). A new label is one entry there and,
for the GDR3 preset, one in `GAIA_LABEL_WINDOWS`. A categorical label (`pop`) needs no windows: its
frames are its categories.

Without a flow (`draw_figures(sample, ..., flow=None)`) each figure shows the data alone. Given the
flow's draw as a second `ProjectionSample`, every figure that has a flow counterpart is drawn as
data | flow | difference, on one canvas, one colour range and one set of bins, so the panels compare
pixel to pixel:
  - counts (`sample_counts_{pair}`, the L_z-J_R figures, the r < zoom_radius zooms, the [Fe/H]
    animation frames): the flow is scaled to the data's total, and the third panel is the benchmark's
    (dn = ns/n_sample - nt/n_train in pooled-rate units, coolwarm_r, +-5; a flow excess is blue). The
    animation frames (`sample_counts_{pair}_fraction`) show each panel as its fraction of its own stars per
    bin, on one log range for all frames, so a colour is the same density at every metallicity;
  - bin statistics (`sample_dispersion_*`, `median_feh_*`): a row per statistic, the flow on the
    data's colour range and the difference flow - data in units of its error (`statistic_difference`,
    the Gaussian estimator variance of a median or a 1.4826 MAD, so approximate for heavy tails);
  - 1D histograms (`1d_sample_counts_*`, `1d_feh`): log y, the flow's curve over the data's, and a row
    of Poisson significance beneath each row of panels.
What a draw cannot supply is skipped with a reason in the record, not an error: no [Fe/H] in the
flow's draw (the flows are not conditioned on it) leaves the Fe/H figures data-only, no member index
skips the spread, no draw row inside the zoom leaves the zooms data-only. The per-star velocity error
maps (`median_sigma_*`) are the data's alone.

The flow-to-flow spread (`spread_{pair}`, `settings['spread']`, off by default) needs the draw's
`member` column, the flow each row came from. In a bin it is R = sqrt(var(counts across flows) /
(mean count x (1 - mean/total))), the sd of the flows' counts over the Poisson sd of one flow's, so
R = 1 is the noise level and a mean R^2 of the drawn bins near 1 says the flows agree. With F flows R
scatters bin to bin by about 1/sqrt(2(F-1)) around 1. Flows need not have drawn the same number of
rows: each contributes its first n_min (`member_blocks`).

The flow's draw is proportional to the DF only if each flow drew its training-count share with no
uniform-position rows (`flow_sampling.sample_from_different_flows` with fraction 0). The df stage
(`diagnostics.py`, suites `projections_*`) reads such a draw from the rule `sample_for_plots` and
refuses one without the `n_uniform` and `member_counts` attributes or with uniform rows. No flow
or potential is ever evaluated here.

What differs from `flow_benchmarking.plot_simple_{1d,2d}_marginal`, on purpose (the production
module is not modified, so the figures of the papers stay reproducible):
  - without a flow the data figure has no flow curve and no pull row (they come with a flow);
  - counts are drawn with turbo on a logarithmic colour scale (1 star to the largest bin);
  - axis limits are fixed per survey (`PRESETS`), not taken from percentiles, so figures of the same
    survey line up. `auto` takes the benchmark's percentile rule for a dataset without a preset;
  - the Sun-centric angles are named as on the sky: phi is the Galactic longitude l, drawn from 180
    to -180 deg (decreasing to the right, as on a sky map), and theta is 90 deg - b;
  - minor ticks, five per major interval; spatial axes carry a label every 1 kpc and a minor tick
    every 200 pc (every 200 pc and 40 pc on an axis spanning 3 kpc or less, the zoom).
Coordinates and units are the benchmark's: `utils.calc_coords` with the Galactic centre at R0,
heliocentric velocities (x100 to km/s for physical input). cylvT is shown as -v_phi, positive for rotation:
phi is the right-handed Galactocentric azimuth, atan2(Y, X) about +z, so the disk's own v_phi is negative.

Only data and saved arrays are read here: nothing in this module loads a flow or a potential, so the
df diagnostics stage can use it (`test_df_cli_without_model_imports`).

J_R is the epicycle approximation about the guiding radius R_g = |L_z| / v_c with a flat rotation
curve (`Solar.v_c`); a Staeckel fudge or the potential's own actions would replace it. J_z is not
drawn. The Sun's position and velocity are inputs (`Solar`), not constants of the code.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from PIL import Image

from deeppot import utils

R0 = 8.277              # kpc, the benchmark's Galactic-centre distance
N_BINS = 64             # as in the benchmark
MIN_COUNT = 20          # stars a bin needs before its median is drawn
COUNT_CMAP = 'turbo'
STARS_PER_BIN = 'stars per bin'
SIGNIFICANCE_RANGE = 5.0        # colour range of the Poisson significance, as in the benchmark
DIFF_CMAP = 'coolwarm_r'        # a flow excess is blue, as in the benchmark
SPREAD_RANGE = (0.0, 3.0)       # colour range of the flow-to-flow spread; 1 is the sampling-noise level

# The labels with a family of figures: the `theta` column, its name in text, its TeX symbol, the colour-bar
# label of its median maps and how many decimals a window edge gets in a frame's title. A categorical label
# (`categorical`) is a set of one-hot θ columns `<label>_<category>` (`utils.category_columns`) rather than one
# column: its animations have a frame per category, titled by `names` (the category itself where it has none), and it
# has no median maps or 1D histogram, which mean nothing for a category.
LABEL_FAMILIES = {
    'feh': dict(text='[Fe/H]', symbol=r'[\mathrm{Fe/H}]', median_label=r'median $[\mathrm{Fe/H}]$', decimals=3,
                unit='dex'),
    'absmag': dict(text='M_G', symbol='M_G', median_label=r'median $M_G$ (mag)', decimals=2, unit='mag'),
    # The populations of a mixture run (`deeppot.populations`), each with its own flows.
    'pop': dict(text='population', categorical=True, names=dict(thin='thin disk', thick='thick disk', halo='halo')),
}
FAMILIES = ('spatial', '6d', *LABEL_FAMILIES)


# --- Units, labels, limits ---

SPATIAL = {'x', 'y', 'z', 'r', 'cylR', 'cylz', 'cylRphi'}
VELOCITY = {'cylvR', 'cylvz', 'cylvT', 'vx', 'vy', 'vz', 'vr', 'vth', 'vT'}
ANGLE = {'phi', 'cylphi'}

KM_S = r'\mathrm{\ (km/s)}'
KPC = r'\mathrm{\ (kpc)}'
LABELS = {
    'cylR': rf'$R{KPC}$', 'cylz': rf'$z{KPC}$', 'cylphi': r'cylindrical $\phi$ (deg)',
    'cylRphi': rf'$R\,(\phi - 180^\circ){KPC}$',
    'cylvR': rf'$v_R{KM_S}$', 'cylvz': rf'$v_z{KM_S}$', 'cylvT': rf'$-v_{{\phi}}{KM_S}$',
    'x': rf'$x{KPC}$', 'y': rf'$y{KPC}$', 'z': rf'$z{KPC}$',
    'vx': rf'$v_x{KM_S}$', 'vy': rf'$v_y{KM_S}$', 'vz': rf'$v_z{KM_S}$',
    'r': rf'$r{KPC}$', 'phi': r'$\ell\mathrm{\ (deg)}$', 'cth': r'$\cos(90^\circ - b)$',
    'vr': rf'$v_r{KM_S}$', 'vT': rf'$v_{{\ell}}{KM_S}$', 'vth': rf'$v_{{90^\circ - b}}{KM_S}$',
    'feh': r'$[\mathrm{Fe/H}]$', 'absmag': r'$M_G\mathrm{\ (mag)}$',
    'Lz': r'$L_z\mathrm{\ (kpc\ km/s)}$', 'JR': r'$J_R\mathrm{\ (kpc\ km/s)}$',
}
_UNITS = re.compile(r'\\mathrm\{\\ \((kpc|km/s|kpc\\ km/s)\)\}')
STEM = {'phi': 'l'}     # in file names the Sun-centric phi is the Galactic longitude l


def label(dim, physical=True):
    """Axis label; for input that is not in kpc and km/s (a mock in code units) without the units."""
    return LABELS[dim] if physical else _UNITS.sub('', LABELS[dim])


def stem(d1, d2):
    return f'{STEM.get(d1, d1)}_{STEM.get(d2, d2)}'


def display_values(values, dim, physical=True):
    """The benchmark's unit conversion: velocities x100 to km/s (physical input), angles to degrees,
    and cylvT shown as -v_phi, positive for rotation (phi right-handed)."""
    if dim in VELOCITY and physical:
        values = 100 * values
    if dim in ANGLE:
        values = values * 180 / np.pi
    if dim == 'cylvT':
        values = -values
    return values


def ordered(lim):
    return [float(min(lim)), float(max(lim))]


def gaia_4kpc_limits(r0=R0, z_sun=utils.DEFAULT_Z_SUN):
    """Display limits (kpc, km/s, deg; a decreasing pair draws the axis reversed) of the GDR3 4 kpc
    sample. The sample lies inside r < 4 kpc of the Sun, so R spans r0 +/- 4 kpc and Galactic
    height spans z_sun +/- 4 kpc. The velocities (heliocentric) are the 0.1 to 99.9 percentiles rounded outward,
    which leaves about 0.1% of the stars outside each (recorded as fraction_outside_limits)."""
    z_bounds = (z_sun - 4, z_sun + 4)
    return {
        'x': (-4, 4), 'y': (-4, 4), 'z': z_bounds,
        'r': (0, 4), 'phi': (180, -180), 'cth': (-1, 1),
        'cylR': (r0 - 4, r0 + 4), 'cylz': z_bounds, 'cylphi': (150, 210), 'cylRphi': (-4.5, 4.5),
        'vx': (-250, 250), 'vy': (-300, 100), 'vz': (-150, 150),
        'vr': (-250, 250), 'vT': (-200, 50), 'vth': (-200, 200),
        'cylvR': (-250, 250), 'cylvz': (-150, 150), 'cylvT': (-300, 100),
    }


# The r < 600 pc zoom: positions to +/- 0.6 kpc; the velocity ranges again leave about 0.1% of the
# stars outside (0.1 to 99.9 percentiles: v_R -132..154, -v_phi -216..42, v_z -98..84 km/s).
GAIA_ZOOM_RADIUS = 0.6
GAIA_600PC_LIMITS = {
    'x': (-0.6, 0.6), 'y': (-0.6, 0.6), 'z': (-0.6, 0.6), 'cylz': (-0.6, 0.6),
    'vz': (-100, 100), 'cylvz': (-100, 100), 'cylvR': (-150, 150), 'cylvT': (-200, 50),
}

# L_z and J_R in kpc km/s: the window of the Gaia RVS L_z-J_R figure (L_z 0.45 to 1.35 and J_R 0 to
# 0.14 in units of 8 kpc x 220 km/s = 1760 kpc km/s). The figure has 10 and 3.6 kpc km/s bins, half the
# RVS figure's resolution (5 and 1.8): at that one a 1M-row flow draw has about 20 rows per bin and the
# significance panel is shot noise. The r < 600 pc zoom has 1.5% of the stars and the same bins.
GAIA_ACTION_LIMITS = dict(Lz=(800, 2400), JR=(0, 250))
GAIA_ACTION_BINS = (160, 70)
GAIA_ACTION_BINS_ZOOM = (160, 70)

# Lowest colour of a count figure, where it is not 1. In x-y and r-l the bins under 50 stars are
# only the outskirts of the GDR3 volume (1.6% and 4.2% of the filled bins, 0.015% and 0.06% of the stars).
GAIA_COUNT_VMIN = {('x', 'y'): 50, ('r', 'phi'): 50}

# Sliding label windows of the animations and the axis of the 1D figure. M_G is the prototype's
# (gaia_release_explorations/flow_comparison_projections/plots_absmag.py): -3 to +3 mag holds 99.86% of the
# GDR3 4 kpc giants, in 23 windows.
GAIA_FEH = dict(window_range=(-2.0, 0.5), width=0.25, step=0.125, plot_range=(-2.5, 0.8))
GAIA_ABSMAG = dict(window_range=(-3.0, 3.0), width=0.5, step=0.25, plot_range=(-4.0, 4.0))
GAIA_LABEL_WINDOWS = dict(feh=GAIA_FEH, absmag=GAIA_ABSMAG)


def category_name(key, category):
    """How a frame's title names the category `category` of the categorical label `key`."""
    return LABEL_FAMILIES[key].get('names', {}).get(category, category)


def category_preset(sample, key):
    """The frames of the categorical label `key`: the sample's categories, in its θ column order, or None."""
    categories = sample.categories(key)
    return dict(categories=categories) if categories else None


def auto_limit(values, dim):
    """The benchmark's rule when it is not given limits: the 1st to 99th percentile plus 20% of the
    width on both sides, with the sky angles and a radius fixed by their meaning."""
    low, high = np.nanpercentile(values, [1, 99])
    margin = 0.2 * abs(high - low)
    lim = [float(low - margin), float(high + margin)]
    if dim == 'phi':
        lim = [180, -180]
    elif dim == 'cth':
        lim = [-1, 1]
    elif dim in ('cylR', 'JR'):
        lim[0] = max(0., lim[0])
    elif dim == 'r':
        lim[0] = 0.
    return tuple(lim)


# --- The sample ---

@dataclass(frozen=True)
class Solar:
    """Convert eta to Galactic heights and action coordinates. The defaults are the GDR3 baseline's:
    the Sun's height above the plane, its velocity in the frame of the fit, and the flat circular
    speed (the MilkyWayPotential2022 value at R0)."""
    z_sun: float = utils.DEFAULT_Z_SUN
    v_sun: tuple = (9.3, 251.5, 8.59)   # km/s
    v_c: float = 229.2                  # km/s
    rg_floor: float = 0.5               # kpc; the epicycle of a star with |L_z| below v_c * rg_floor has no meaning


class ProjectionSample:
    """A tracer sample and everything the figures derive from it, computed once.

    `eta` (n, 6) is heliocentric Cartesian, kpc and (physical input) 100 km/s. `weights` default to 1.
    `theta` (n, d) holds extra labels named by `theta_names`, NaN where a star has none (the label
    families, `LABEL_FAMILIES`, are the ones the figures use). `astrom` (n, 6) and `astrom_errors` (n, 6) are the catalogue astrometry and its
    errors (`deeppot.astrometry`), only needed for the velocity error maps. The caller selects the
    stars (train split, volume, mask); nothing is cut here.

    A flow's draw is a ProjectionSample too (no weights, no astrometry). `member` (n,) is then the index of
    the flow that drew each row (`member_of_rows`), which the flow-to-flow spread needs and nothing else does.
    """

    def __init__(self, eta, weights=None, theta=None, theta_names=(), astrom=None, astrom_errors=None,
                 r0=R0, physical=True, solar=None, member=None):
        self.eta = np.asarray(eta)
        self.weights = np.ones(len(self.eta)) if weights is None else np.asarray(weights)
        self.member = None if member is None else np.asarray(member)
        if self.member is not None and len(self.member) != len(self.eta):
            raise ValueError('member must give the flow of every row')
        self.theta = None if theta is None else np.asarray(theta)
        self.theta_names = list(theta_names)
        if self.theta is not None and self.theta.shape[1] != len(self.theta_names):
            raise ValueError('theta_names must name every column of theta')
        self.astrom, self.astrom_errors = astrom, astrom_errors
        self.r0, self.physical = r0, physical
        self.solar = solar or (Solar() if physical else Solar(z_sun=0.))
        self.coords = utils.plot_coords(self.eta, cylindrical_origin=(r0, 0, -self.solar.z_sun))
        self._display = {}
        self._actions = None

    @property
    def n(self):
        return len(self.eta)

    def label(self, name):
        """The label `name` of every star (NaN where it has none), or None for a sample without it. For a categorical
        label, the index in `categories(name)` of the column holding the star's 1 (NaN unless exactly one does)."""
        if name in self.theta_names:
            return self.theta[:, self.theta_names.index(name)]
        columns = [i for i, _ in utils.category_columns(self.theta_names, name)]
        if not LABEL_FAMILIES.get(name, {}).get('categorical') or not columns:
            return None
        hot = self.theta[:, columns] > 0.5
        return np.where(hot.sum(axis=1) == 1, np.argmax(hot, axis=1), np.nan)

    def categories(self, name):
        """The categories of the categorical label `name`, in θ column order ([] for a sample without it)."""
        return [c for _, c in utils.category_columns(self.theta_names, name)]

    def has_label(self, name):
        values = self.label(name)
        return None if values is None else np.isfinite(values)

    @property
    def feh(self):
        """[Fe/H] of every star (NaN where it has none), or None for a sample without it."""
        return self.label('feh')

    @property
    def has_feh(self):
        return self.has_label('feh')

    def actions(self):
        """dict(Lz, JR, fraction_floored); see `epicycle_actions`."""
        if self._actions is None:
            self._actions = epicycle_actions(self.eta, self.r0, self.solar)
        return self._actions

    def display(self, dim):
        """The values of a benchmark coordinate (or 'cylRphi', 'Lz', 'JR', a label family) in display units."""
        if dim not in self._display:
            if dim == 'cylRphi':        # arc length from the Sun's azimuth (cylindrical phi = 180 deg), kpc;
                values = self.coords['cylR'] * (self.coords['cylphi'] - np.pi)     # +x is near -y
            elif dim in ('Lz', 'JR'):
                values = self.actions()[dim]
            elif dim in LABEL_FAMILIES:
                values = self.label(dim)
            else:
                values = display_values(self.coords[dim], dim, self.physical)
            self._display[dim] = values
        return self._display[dim]


# --- Galactocentric quantities, J_R, per-star velocity errors ---

def galactocentric(eta, r0=R0, solar=Solar()):
    """R, z (kpc), v_R, v_z (km/s) and L_z (kpc km/s, positive for rotation) about the Galactic centre."""
    from deeppot import astrometry
    eta = eta.astype('f8')
    x, y, z = eta[:, 0] - r0, eta[:, 1], eta[:, 2] + solar.z_sun
    vx, vy, vz = (eta[:, 3:] * astrometry.V_UNIT + np.asarray(solar.v_sun)).T
    R = np.hypot(x, y)
    return dict(R=R, z=z, vR=(x * vx + y * vy) / R, vz=vz, Lz=y * vx - x * vy)


def epicycle_actions(eta, r0=R0, solar=Solar()):
    """L_z and J_R (kpc km/s) in the epicyclic approximation about the guiding radius R_g = |L_z| / v_c,
    with a flat rotation curve: kappa = sqrt(2) v_c / R_g and J_R = [v_R^2 + kappa^2 (R - R_g)^2] / (2 kappa).
    R_g is floored at `solar.rg_floor`; `fraction_floored` is the share of stars that it touches."""
    g = galactocentric(eta, r0, solar)
    Rg_raw = np.abs(g['Lz']) / solar.v_c
    Rg = np.maximum(Rg_raw, solar.rg_floor)
    kappa = np.sqrt(2) * solar.v_c / Rg
    JR = (g['vR'] ** 2 + kappa ** 2 * (g['R'] - Rg) ** 2) / (2 * kappa)
    return dict(Lz=g['Lz'], JR=JR, fraction_floored=float((Rg_raw < solar.rg_floor).mean()))


def cylindrical_velocities(astrom, r0=R0):
    """(v_R, -v_phi, v_z) in km/s of astrometry (n, 6), as the benchmark's cylvR, -cylvT, cylvz (rotation positive)."""
    from deeppot import astrometry
    eta = astrometry.astrometry_to_eta(astrom)
    x, y = eta[:, 0] - r0, eta[:, 1]
    R = np.hypot(x, y)
    vx, vy, vz = (eta[:, 3:] * astrometry.V_UNIT).T
    return np.stack([(x * vx + y * vy) / R, (y * vx - x * vy) / R, vz], axis=1)


def velocity_errors(astrom, errors, r0=R0, step=0.05, chunk=1_000_000):
    """First-order error of (v_R, -v_phi, v_z), km/s, from the catalogue errors of the parallax, the
    two proper motions and the radial velocity. The Jacobian is a central difference of the whole
    map astrometry -> eta -> cylindrical components, so the distance error enters through the
    velocities and through the cylindrical basis. The errors are taken as independent (the
    catalogue's correlations are not stored); ra and dec are exact."""
    from deeppot import astrometry
    out = np.empty((len(astrom), 3))
    for i in range(0, len(astrom), chunk):
        a = astrom[i:i + chunk].astype('f8')
        e = errors[i:i + chunk].astype('f8')
        var = 0.0
        for k in astrometry.NOISE_COLS:
            up, dn = a.copy(), a.copy()
            up[:, k] += step * e[:, k]
            dn[:, k] -= step * e[:, k]
            var = var + ((cylindrical_velocities(up, r0) - cylindrical_velocities(dn, r0)) / (2 * step)) ** 2
        out[i:i + chunk] = np.sqrt(var)
    return out


# --- Axes ---

# Geometry in inches. Every figure of a kind has the same canvas and panel position, so a series
# (the Fe/H animations) does not jump from frame to frame, and figures can be compared pixel to pixel.
LAYOUT = dict(left=0.85, right=0.3, bottom=0.55, gap=0.75, cbar_gap=0.11, cbar_height=0.08, top=0.56, title=0.3)
PANEL = {1: 3.6, 3: 2.3}


def fixed_axes(n, title=None, rows=1, panel=None, panel_height=None):
    """Figure with `rows` rows of n panels, each with a horizontal colourbar above it. Returns the axes
    and colourbar axes row by row. A figure of several rows takes the three-column panel size unless `panel`
    (inches) says otherwise, so its panels match those of a three-panel figure. Panels are square by default."""
    g = LAYOUT
    panel = panel or (PANEL[3] if rows > 1 else PANEL[n])
    panel_height = panel_height or panel
    width = g['left'] + n * panel + (n - 1) * g['gap'] + g['right']
    block = g['bottom'] + panel_height + g['cbar_gap'] + g['cbar_height'] + g['top']
    height = rows * block + (g['title'] if title else 0.0)
    fig = plt.figure(figsize=(width, height), dpi=200)
    axs, caxs = [], []
    for j in range(rows):
        y0 = (rows - 1 - j) * block + g['bottom']
        for i in range(n):
            x0 = (g['left'] + i * (panel + g['gap'])) / width
            axs.append(fig.add_axes([x0, y0 / height, panel / width, panel_height / height]))
            caxs.append(fig.add_axes([x0, (y0 + panel_height + g['cbar_gap']) / height,
                                      panel / width, g['cbar_height'] / height]))
    if title:
        fig.text(0.5, 1 - 0.5 * g['title'] / height, title, ha='center', va='center', fontsize=10)
    return fig, axs, caxs


def style_axis(axis, dim, lim):
    """Major ticks every 1 kpc on a spatial axis (so a number per kpc), every 90 deg on the longitude;
    five minor intervals per major one everywhere, i.e. 200 pc on a spatial axis. An axis spanning
    3 kpc or less (the 600 pc zoom) has a number per 200 pc and a minor tick every 40 pc."""
    if dim in SPATIAL:
        axis.set_major_locator(ticker.MultipleLocator(0.2 if abs(lim[1] - lim[0]) <= 3 else 1))
    elif dim == 'phi':
        axis.set_major_locator(ticker.MultipleLocator(90))
    axis.set_minor_locator(ticker.AutoMinorLocator(5))


def style_panel(ax, dims, lims, physical=True):
    ax.set_xlim(lims[0])        # a decreasing pair reverses the axis
    ax.set_ylim(lims[1])
    ax.set_box_aspect(1)
    style_axis(ax.xaxis, dims[0], lims[0])
    style_axis(ax.yaxis, dims[1], lims[1])
    ax.tick_params(which='major', labelsize=9)
    ax.set_xlabel(label(dims[0], physical), labelpad=0, fontsize=10)
    ax.set_ylabel(label(dims[1], physical), labelpad=2, fontsize=10)


def colorbar(fig, im, cax, text, extend='neither'):
    """Horizontal colourbar above a panel; `extend` draws an arrow where the colour range clips."""
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend=extend)
    cb.ax.xaxis.set_ticks_position('top')
    cb.ax.xaxis.set_minor_formatter(ticker.NullFormatter())     # a log bar over one decade would label 2e0, 3e0, ...
    cb.ax.tick_params(labelsize=9)
    cax.set_title(text, fontsize=10)
    return cb


def floor_ticks(cb, vmin, vmax):
    """On a log colourbar that starts at `vmin` > 1: a labelled tick at `vmin`, then the decades."""
    decades = [10.0 ** k for k in range(int(np.ceil(np.log10(vmin))), int(np.log10(vmax)) + 1) if 10.0 ** k > vmin]
    cb.set_ticks([vmin] + decades)
    cb.set_ticklabels([f'{vmin:g}'] + [rf'$10^{{{int(round(np.log10(t)))}}}$' for t in decades])


def member_of_rows(counts):
    """Index of the flow that drew each row of a draw made flow by flow: `counts` rows from flow 0, then
    flow 1, ... (`flow_sampling.flow_sample_counts` gives them)."""
    return np.repeat(np.arange(len(counts)), counts)


# --- Figures ---

def counts_figure(x, y, w, dims, lims, title=None, text=STARS_PER_BIN, vmin=1, bins=N_BINS, linear=False,
                  physical=True, fraction_range=None):
    """Counts in two display coordinates (`bins` per axis, or an (x, y) pair), turbo on a log scale
    from `vmin` to the largest bin;
    bins with no star are left white. A `vmin` above 1 is for a figure whose few-star bins are
    only its outskirts: those bins take the lowest colour, with a labelled tick at `vmin`.
    `linear` draws a linear scale from 0 to the 99th percentile of the filled bins, for ridges of
    low contrast that a log scale flattens. An arrow marks an end that clips filled bins. `fraction_range` (lo, hi)
    instead draws each bin's fraction of the stars (counts / sum of `w`) on that fixed log range, so frames of
    an animation share one scale (`text` should say so). Returns the figure and what was resolved."""
    lo = [ordered(l) for l in lims]
    nx, ny = (bins, bins) if np.isscalar(bins) else bins
    h = np.histogram2d(x, y, bins=(nx, ny), range=lo, weights=w)[0]
    if fraction_range is not None:
        return fraction_counts_figure(h, float(np.sum(w)), dims, lims, lo, title, text, fraction_range, physical)
    top = float(h.max())
    filled = h >= 1
    if linear:
        vmin, vmax = 0.0, float(np.percentile(h[filled], 99))
        norm = colors.Normalize(vmin, vmax)
    else:
        vmax = max(top, 10 * vmin)
        norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    fig, (ax,), (cax,) = fixed_axes(1, title)
    im = ax.pcolormesh(np.linspace(*lo[0], nx + 1), np.linspace(*lo[1], ny + 1), np.ma.masked_where(~filled, h).T, cmap=COUNT_CMAP,
                       norm=norm, rasterized=True)
    cb = colorbar(fig, im, cax, text, extend=clip_extend(h[filled], vmin, vmax))
    if linear:
        cb.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    elif vmin > 1:
        floor_ticks(cb, vmin, vmax)
    style_panel(ax, dims, lims, physical)
    clipped = filled & (h < vmin)
    return fig, dict(dims=list(dims), limits=[[float(v) for v in l] for l in lims], bins=[int(nx), int(ny)],
                     scale='linear' if linear else 'log', colour_min=float(vmin), colour_max=vmax if linear else top,
                     fraction_inside_limits=float(h.sum() / np.sum(w)),
                     fraction_of_stars_in_bins_below_colour_min=float(h[clipped].sum() / h.sum()))


def fraction_counts_figure(h, total, dims, lims, lo, title, text, fraction_range, physical):
    """`counts_figure` drawing the fractions h / `total` on the fixed log range `fraction_range`; bins with no star
    (h < 1) are white, and an arrow marks a clipped end."""
    nx, ny = h.shape
    shown = h / total
    vmin, vmax = (float(v) for v in fraction_range)
    filled = h >= 1
    fig, (ax,), (cax,) = fixed_axes(1, title)
    im = ax.pcolormesh(np.linspace(*lo[0], nx + 1), np.linspace(*lo[1], ny + 1), np.ma.masked_where(~filled, shown).T,
                       cmap=COUNT_CMAP, norm=colors.LogNorm(vmin=vmin, vmax=vmax), rasterized=True)
    colorbar(fig, im, cax, text, extend=clip_extend(shown[filled], vmin, vmax))
    style_panel(ax, dims, lims, physical)
    return fig, dict(dims=list(dims), limits=[[float(v) for v in l] for l in lims], bins=[int(nx), int(ny)],
                     scale='log fraction of the stars per bin', colour_min=vmin, colour_max=vmax,
                     largest_fraction=float(shown.max()), fraction_inside_limits=float(h.sum() / total))


def clip_extend(values, vmin, vmax):
    """The colourbar arrows for `values` drawn on vmin..vmax."""
    return {(0, 0): 'neither', (1, 0): 'min', (0, 1): 'max', (1, 1): 'both'}[
        (int(bool(np.any(values < vmin))), int(bool(np.any(values > vmax))))]


def robust_sigma(bins, values, median=None):
    """1.4826 MAD of `values` in each bin: the dispersion without the tails. `median` is the bins' median
    when the caller has it."""
    med = bins.statistic(values, 'median') if median is None else median
    dev = np.abs(values - med.ravel()[np.clip(bins.labels, 0, None)])
    return 1.4826 * bins.statistic(dev, 'median')


# Variance of each bin statistic's estimator for Gaussian values, in units of sigma^2 / N: the sample median
# (pi / 2) and the 1.4826 MAD (1 / (2 x 0.3675), the MAD's efficiency against the standard deviation).
ESTIMATOR_VARIANCE = dict(median=np.pi / 2, sigma=1 / (2 * 0.3675), mean=1.0)


def bin_statistic(x, y, values, lo, kind, min_count=MIN_COUNT, with_scale=False):
    """`kind` ('median', 'mean' or 'sigma') of `values` in N_BINS x N_BINS bins of (x, y) over `lo`, NaN in
    bins with fewer than `min_count` rows (or non-finite values). Returns the bin edges, the statistic, the
    rows per bin and, with `with_scale`, the robust sigma of the values in each bin (the statistic itself for
    'sigma'), which the error of the statistic needs."""
    edges = [np.linspace(*l, N_BINS + 1) for l in lo]
    values = np.asarray(values, 'f8')
    bins = utils.BinnedValues.from_coordinates([x, y], edges, valid=np.isfinite(values), min_count=min_count)
    median = bins.statistic(values, 'median') if kind == 'median' or with_scale and kind != 'sigma' else None
    stat = robust_sigma(bins, values) if kind == 'sigma' else median if kind == 'median' else bins.statistic(values, kind)
    scale = None
    if with_scale:
        scale = stat if kind == 'sigma' else robust_sigma(bins, values, median)
    return edges, stat, bins.counts.reshape(bins.shape).astype(float), scale


def statistic_difference(kind, stat, scale, n, flow_stat, flow_scale, flow_n):
    """Flow minus data of a bin statistic in units of its error: the statistics' variances add, each
    `ESTIMATOR_VARIANCE[kind] * scale^2 / n` (Gaussian values, so approximate for heavy tails). NaN where
    either side has no statistic."""
    var = ESTIMATOR_VARIANCE[kind] * (scale ** 2 / n + flow_scale ** 2 / flow_n)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (flow_stat - stat) / np.sqrt(var)


def clip_side(values, lo, hi):
    """The colourbar's `extend` for values (NaN ignored) that may fall outside [lo, hi]."""
    drawn = np.isfinite(values)
    return {(0, 0): 'neither', (1, 0): 'min', (0, 1): 'max', (1, 1): 'both'}[
        (int((drawn & (values < lo)).any()), int((drawn & (values > hi)).any()))]


def statistic_figure(panels, title=None, min_count=MIN_COUNT, physical=True, layout='row'):
    """A bin statistic of some value in two display coordinates, one panel each. A panel is a dict
    with dims, x, y, lims, values, kind ('median', 'mean' or 'sigma'), label (colourbar title) and
    cmap, and optionally vlim or percentiles (low, high) for the colour range. Without either the
    range is that of all drawn bins, so nothing saturates; a percentile range clips the bins
    outside it, and the colourbar then gets an arrow at that end. Bins with fewer than
    `min_count` stars are grey.

    `layout` 'row' puts the panels side by side (one or three), 'column' one above the other. If every
    panel also has `flow`, a dict of x, y and values of the flow's draw, each panel becomes a row of three:
    the data, the flow on the data's colour range and the difference flow minus data in units of its error
    (`statistic_difference`, coolwarm_r from -5 to 5). Returns the figure and one record per panel."""
    compare = ['flow' in p for p in panels]
    if any(compare) and not all(compare):
        raise ValueError('Either every panel has a flow or none')
    compare = all(compare)
    n_cols = 3 if compare else 1 if layout == 'column' else len(panels)
    n_rows = len(panels) if compare or layout == 'column' else 1
    fig, axs, caxs = fixed_axes(n_cols, title, rows=n_rows)
    record = []

    def draw(ax, cax, stat, vlim, cmap, text, extend):
        ax.set_facecolor('0.88')
        im = ax.pcolormesh(*edges, np.ma.masked_invalid(stat).T, cmap=cmap, vmin=vlim[0], vmax=vlim[1], rasterized=True)
        cb = colorbar(fig, im, cax, text, extend)
        cb.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))      # a linear colourbar has none by default
        return cb

    def saturated(stat, counts, vlim):
        drawn = np.isfinite(stat.ravel())
        below, above = drawn & (stat.ravel() < vlim[0]), drawn & (stat.ravel() > vlim[1])
        return drawn, dict(bins_below=int(below.sum()), bins_above=int(above.sum()),
                           stars_in_bins_below=int(counts.ravel()[below].sum()),
                           stars_in_bins_above=int(counts.ravel()[above].sum()))

    for r, p in enumerate(panels):
        lo = [ordered(l) for l in p['lims']]
        edges, stat, counts, scale = bin_statistic(p['x'], p['y'], p['values'], lo, p['kind'], min_count, with_scale=compare)
        if p.get('vlim'):
            vlim = tuple(p['vlim'])
        elif not np.isfinite(stat).any():       # no bin has min_count stars: an empty panel on a placeholder range
            vlim = (0.0, 1.0)
        elif p.get('percentiles'):
            vlim = tuple(np.nanpercentile(stat, p['percentiles']))
        else:
            vlim = (np.nanmin(stat), np.nanmax(stat))
        row, cbars = (axs[3 * r:3 * r + 3], caxs[3 * r:3 * r + 3]) if compare else (axs[r:r + 1], caxs[r:r + 1])
        drawn, sat = saturated(stat, counts, vlim)
        draw(row[0], cbars[0], stat, vlim, p['cmap'], f"data: {p['label']}" if compare else p['label'],
             clip_side(stat, *vlim))
        entry = dict(dims=list(p['dims']), label=p['label'], kind=p['kind'], limits=lo,
                     colour_range=[float(v) for v in vlim], n_stars=int(counts.sum()),
                     n_bins_drawn=int(drawn.sum()), saturated=sat)
        if compare:
            f = p['flow']
            _, fstat, fcounts, fscale = bin_statistic(f['x'], f['y'], f['values'], lo, p['kind'], min_count, with_scale=True)
            fdrawn, fsat = saturated(fstat, fcounts, vlim)
            draw(row[1], cbars[1], fstat, vlim, p['cmap'], f"flow: {p['label']}", clip_side(fstat, *vlim))
            z = statistic_difference(p['kind'], stat, scale, counts, fstat, fscale, fcounts)
            cb = draw(row[2], cbars[2], z, (-SIGNIFICANCE_RANGE, SIGNIFICANCE_RANGE), DIFF_CMAP,
                      r'significance (flow $-$ data, $\sigma$)', clip_side(z, -SIGNIFICANCE_RANGE, SIGNIFICANCE_RANGE))
            cb.set_ticks([-5, -2.5, 0, 2.5, 5])
            zdrawn = np.isfinite(z)
            entry['flow'] = dict(n_stars=int(fcounts.sum()), n_bins_drawn=int(fdrawn.sum()), saturated=fsat)
            entry['difference'] = dict(
                range=[-SIGNIFICANCE_RANGE, SIGNIFICANCE_RANGE], n_bins_drawn=int(zdrawn.sum()),
                bins_below=int((zdrawn & (z < -SIGNIFICANCE_RANGE)).sum()),
                bins_above=int((zdrawn & (z > SIGNIFICANCE_RANGE)).sum()),
                error='Gaussian estimator variance: pi/2 sigma^2/N for a median, 1.36 sigma^2/N for the 1.4826 MAD, '
                      'sigma the robust sigma of each side in the bin')
        for c, ax in enumerate(row):
            style_panel(ax, p['dims'], p['lims'], physical)
            if c:
                ax.set_ylabel('')
                ax.tick_params(labelleft=False)
        record.append(entry)
    return fig, record


def histogram_figure(values, w, dims, lims, n_rows=1, physical=True, flow_values=None):
    """The benchmark's 1D panels: counts per bin on a log scale, normalised to the data's largest bin. `values`
    maps each dim to its display-unit array. With `flow_values` (the same, for the flow's draw) the flow's
    counts, scaled to the data's total, are drawn in orange and a row beneath each row of panels shows
    the Poisson significance of flow minus data per bin (`significance`, as the 2D figures). Returns the figure
    and what was resolved."""
    edges = {d: np.linspace(*ordered(lims[d]), N_BINS + 1) for d in dims}
    counts = {d: np.histogram(values[d], bins=edges[d], weights=w)[0] for d in dims}
    flow_counts = None if flow_values is None else {
        d: np.histogram(flow_values[d], bins=edges[d])[0] for d in dims}
    n_sample = None if flow_values is None else len(flow_values[dims[0]])
    return histogram_from_counts(counts, float(np.sum(w)), dims, lims, n_rows, physical,
                                 flow_counts, n_sample)


def histogram_from_counts(counts, n_train, dims, lims, n_rows=1, physical=True,
                          flow_counts=None, n_sample=None, title=None):
    """Draw the 1D projection panels from counts on the standard uniform grid."""
    n_cols = -(-len(dims) // n_rows)
    compare = flow_counts is not None
    ratios = [1, 0.4] * n_rows if compare else [1] * n_rows
    fig, axs = plt.subplots(len(ratios), n_cols, figsize=(3 * n_cols, (3.5 if compare else 2.8) * n_rows), dpi=200,
                            layout='compressed', squeeze=False, gridspec_kw=dict(height_ratios=ratios))
    if title:
        fig.suptitle(title)
    record = {}
    for i, dim in enumerate(dims):
        row, col = divmod(i, n_cols)
        ax = axs[row * (2 if compare else 1), col]
        lo = ordered(lims[dim])
        edges = np.linspace(*lo, N_BINS + 1)
        mid = 0.5 * (edges[:-1] + edges[1:])
        nt = counts[dim]
        positive = nt[nt > 0]
        top = positive.max() if positive.size else 1
        shown = lambda counts: np.where(counts > 0, counts / top, np.nan)      # log axis: empty bins are gaps
        ax.step(mid, shown(nt), where='mid', color='C0', alpha=0.8, label='data')
        entry = dict(floor=float(positive.min() / top) if positive.size else 1.)
        if compare:
            ns = flow_counts[dim]
            ax.step(mid, shown(ns * (n_train / n_sample)), where='mid', color='C1', label='flow')
            z = significance(nt, ns, n_train, n_sample)
            pull = axs[2 * row + 1, col]
            pull.axhline(0, color='grey', lw=0.5)
            pull.scatter(mid, z, s=1.5, marker='o', color='C1')
            pull.set_xlim(lims[dim])
            pull.set_ylim(-5, 5)
            style_axis(pull.xaxis, dim, lims[dim])
            pull.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            pull.set_xlabel(label(dim, physical), labelpad=0, fontsize=10)
            ax.tick_params(labelbottom=False)
            drawn = np.isfinite(z)
            entry['significance'] = dict(range=[-5.0, 5.0], n_bins_drawn=int(drawn.sum()),
                                         bins_beyond=int((drawn & (np.abs(z) > 5)).sum()))
            if col == 0:
                pull.set_ylabel('significance', labelpad=2, fontsize=10)
            else:
                pull.tick_params(labelleft=False)
            if i == 0:
                ax.legend(fontsize=8)
        else:
            ax.set_xlabel(label(dim, physical), labelpad=0, fontsize=10)
        ax.set_yscale('log')
        ax.set_ylim(10.0 ** np.floor(np.log10(entry['floor'])), 2)
        ax.set_xlim(lims[dim])
        style_axis(ax.xaxis, dim, lims[dim])
        if col == 0:
            ax.set_ylabel('Normalized count', labelpad=2, fontsize=10)
        else:
            ax.tick_params(labelleft=False, which='both')
        record[dim] = entry
    for j in range(len(dims), n_rows * n_cols):
        for k in range(2 if compare else 1):
            axs[(j // n_cols) * (2 if compare else 1) + k, j % n_cols].set_axis_off()
    return fig, dict(dims=list(dims), y_scale='log', panels=record)


def significance(nt, ns, n_train, n_sample):
    """The benchmark's third panel: flow minus data per bin, in Poisson sigma. `nt` are the data's
    (weighted) counts and `ns` the flow's raw counts in the bins, of samples of `n_train` (the sum of
    the weights) and `n_sample` points. The noise of both is taken from the pooled rate; leaving out the
    flow's own noise would overstate |dn| by sqrt(1 + n_train / n_sample). Bins with no star in either
    are NaN."""
    dn = ns / n_sample - nt / n_train
    rate = (ns + nt) / (n_sample + n_train)
    with np.errstate(divide='ignore', invalid='ignore'):
        return dn / np.sqrt(rate * (1 / n_sample + 1 / n_train))


def density_figure(x, y, w, xs, ys, dims, lims, title=None, vmin=1, bins=N_BINS, physical=True, fraction_range=None):
    """The benchmark's three panels for one pair of coordinates: the data's counts, the flow draw's counts
    scaled to the data's total (same turbo log colour range, from `vmin` to the largest bin of either) and
    their Poisson significance (`significance`, coolwarm_r from -5 to 5, a flow excess in blue). `x`, `y`, `w`
    are the data in display units with weights, `xs`, `ys` the flow's draw (it may be empty, then its panel and
    the significance are blank). An arrow marks a clipped significance. `fraction_range` (lo, hi) instead draws
    each panel's fraction of its own total per bin (the data's weighted count, the draw's rows) on that fixed log
    range, so frames of an animation share one scale. Returns the figure and what was resolved."""
    lo = [ordered(l) for l in lims]
    nx, ny = (bins, bins) if np.isscalar(bins) else bins
    n_train, n_sample = float(np.sum(w)), len(xs)
    nt = np.histogram2d(x, y, bins=(nx, ny), range=lo, weights=w)[0]
    ns = np.histogram2d(xs, ys, bins=(nx, ny), range=lo)[0]
    return density_from_counts(nt, ns, n_train, n_sample, dims, lims, title, vmin, physical, fraction_range)


def density_from_counts(nt, ns, n_train, n_sample, dims, lims, title=None, vmin=1, physical=True,
                        fraction_range=None, count_max=None):
    """Draw the comparison from binned samples. `count_max` locks the count scale for a series."""
    lo = [ordered(l) for l in lims]
    nx, ny = nt.shape
    if fraction_range is not None:
        data_shown = nt / n_train if n_train else nt
        shown = ns / n_sample if n_sample else ns
        vmin, vmax = (float(v) for v in fraction_range)
        top = float(max(data_shown.max(), shown.max()))
        texts = ('data (fraction of its stars per bin)', 'flow (fraction of its rows per bin)')
    else:
        data_shown = nt
        shown = ns * (n_train / n_sample) if n_sample else ns
        top = float(max(nt.max(), shown.max()))
        vmax = max(top, 10 * vmin) if count_max is None else count_max
        texts = ('data (stars per bin)', 'flow (scaled to the data)')
    norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    edges = [np.linspace(*lo[0], nx + 1), np.linspace(*lo[1], ny + 1)]
    fig, axs, caxs = fixed_axes(3, title)
    for ax, cax, h, empty, text in [(axs[0], caxs[0], data_shown, nt < 1, texts[0]),
                                    (axs[1], caxs[1], shown, shown <= 0, texts[1])]:
        im = ax.pcolormesh(*edges, np.ma.masked_where(empty, h).T, cmap=COUNT_CMAP, norm=norm, rasterized=True)
        cb = colorbar(fig, im, cax, text, clip_extend(h[~empty], vmin, vmax))
        if vmin > 1 and fraction_range is None:
            floor_ticks(cb, vmin, vmax)
    dn = significance(nt, ns, n_train, n_sample) if n_sample and n_train else np.full(nt.shape, np.nan)
    drawn = np.isfinite(dn)
    below, above = drawn & (dn < -SIGNIFICANCE_RANGE), drawn & (dn > SIGNIFICANCE_RANGE)
    clip = {(0, 0): 'neither', (1, 0): 'min', (0, 1): 'max', (1, 1): 'both'}[(int(below.any()), int(above.any()))]
    im = axs[2].pcolormesh(*edges, np.ma.masked_invalid(dn).T, cmap=DIFF_CMAP, vmin=-SIGNIFICANCE_RANGE,
                           vmax=SIGNIFICANCE_RANGE, rasterized=True)
    cb = colorbar(fig, im, caxs[2], r'Poisson significance (flow $-$ data, $\sigma$)', clip)
    cb.set_ticks([-5, -2.5, 0, 2.5, 5])
    for ax in axs:
        style_panel(ax, dims, lims, physical)
    for ax in axs[1:]:
        ax.set_ylabel('')
        ax.tick_params(labelleft=False)
    return fig, dict(
        dims=list(dims), limits=lo, bins=[int(nx), int(ny)], n_data=n_train, n_flow=int(n_sample),
        colour_min=float(vmin), colour_max=float(vmax) if fraction_range is not None or count_max is not None else top,
        scale='log fraction per bin' if fraction_range is not None else 'log counts', largest_shown=top,
        fraction_inside_limits=dict(data=float(nt.sum() / n_train) if n_train else None,
                                    flow=float(ns.sum() / n_sample) if n_sample else None),
        significance=dict(range=[-SIGNIFICANCE_RANGE, SIGNIFICANCE_RANGE], n_bins_drawn=int(drawn.sum()),
                          bins_below=int(below.sum()), bins_above=int(above.sum())))


def flow_spread(counts, total):
    """Flow-to-flow spread of binned counts, in units of the Poisson sd of one flow's count.

    `counts` is (F, nx, ny): the bin counts of F flows' own samples, each of `total` points (bins
    outside the figure's limits are not in `counts`, so `total` is the whole sample's size).
    Returns R = s / sqrt(mean * (1 - mean / total)) and the mean count per flow, where s is the sd
    of the F counts in a bin (ddof=1) and the denominator is the multinomial sd of one flow's count. If the
    flows differ only by sampling noise, R^2 = chi2_{F-1} / (F-1): R is 1 on average and scatters
    by about 1 / sqrt(2 (F - 1)) bin to bin. A real difference between flows of sd d (counts) in
    a bin gives R^2 = 1 + d^2 / var, so R is each flow's Poisson significance against the other
    flows, taken as an RMS over the flows."""
    if counts.shape[0] < 2:
        raise ValueError('The flow-to-flow spread needs at least two flows')
    mean = counts.mean(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sqrt(counts.var(axis=0, ddof=1) / (mean * (1 - mean / total))), mean


def member_blocks(flow, d1, d2):
    """One (x, y) pair of display arrays per flow of a draw, each the first n rows of that flow's rows, n
    the size of the smallest. The draws are iid, so a leading block is a sample of the same size from the
    same density, which `flow_spread` needs when the flows' shares differ (flows trained on different n)
    or a mask has thinned them unevenly."""
    if flow.member is None:
        raise ValueError('The draw has no member index')
    rows = [np.flatnonzero(flow.member == m) for m in np.unique(flow.member)]
    n = min(len(r) for r in rows)
    x, y = flow.display(d1), flow.display(d2)
    return [(x[r[:n]], y[r[:n]]) for r in rows]


def spread_figure(members, dims, lims, bins=N_BINS, min_count=MIN_COUNT, title=None, physical=True):
    """The flow-to-flow spread (`flow_spread`) of the counts in two display coordinates. `members` is a
    list with one (x, y) pair of display-unit arrays per flow, each flow's own draws; the samples must
    have the same size (`member_blocks`). Bins whose mean count per flow is below `min_count` are grey.
    Linear colour from 0 to 3, with a line at 1 (sampling noise only) on the colourbar and an arrow
    above 3."""
    sizes = {len(x) for x, _ in members}
    if len(sizes) != 1:
        raise ValueError(f'The flows need equal sample sizes, got {sorted(sizes)}')
    total = sizes.pop()
    n_flows = len(members)
    lo = [ordered(l) for l in lims]
    nx, ny = (bins, bins) if np.isscalar(bins) else bins
    counts = np.stack([np.histogram2d(x, y, bins=(nx, ny), range=lo)[0] for x, y in members])
    spread, mean = flow_spread(counts, total)
    spread[mean < min_count] = np.nan
    fig, (ax,), (cax,) = fixed_axes(1, title)
    ax.set_facecolor('0.88')
    im = ax.pcolormesh(np.linspace(*lo[0], nx + 1), np.linspace(*lo[1], ny + 1), np.ma.masked_invalid(spread).T,
                       cmap='viridis', vmin=SPREAD_RANGE[0], vmax=SPREAD_RANGE[1], rasterized=True)
    drawn = np.isfinite(spread)
    above = drawn & (spread > SPREAD_RANGE[1])
    cb = colorbar(fig, im, cax, r'flow-to-flow spread ($\sigma$; 1 = sampling noise)', 'max' if above.any() else 'neither')
    cb.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    cb.ax.axvline(1.0, color='w', lw=1.5)
    style_panel(ax, dims, lims, physical)
    return fig, dict(dims=list(dims), limits=lo, bins=[int(nx), int(ny)], n_flows=n_flows, n_per_flow=int(total),
                     min_count_per_flow=float(min_count), colour_range=list(SPREAD_RANGE), sampling_noise_level=1.0,
                     sampling_noise_scatter=float(1 / np.sqrt(2 * (n_flows - 1))), n_bins_drawn=int(drawn.sum()),
                     bins_above_colour_max=int(above.sum()),
                     mean_R2_of_drawn_bins=float(np.mean(spread[drawn] ** 2)) if drawn.any() else None)


def save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)


def png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200)
    plt.close(fig)
    return buf.getvalue()


def gif(frames, path, ms=700, hold_ms=None):
    """Frames (PNG bytes) to a looping GIF with one palette for all, so colours do not flicker."""
    images = [Image.open(io.BytesIO(b)).convert('RGB') for b in frames]
    montage = Image.new('RGB', (images[0].width, images[0].height * 3))
    for k, i in enumerate([0, len(images) // 2, len(images) - 1]):
        montage.paste(images[i], (0, k * images[0].height))
    palette = montage.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    duration = ms if hold_ms is None else [ms] * (len(pal) - 1) + [hold_ms]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=duration, loop=0, disposal=2)


# --- What is drawn: limits per preset, then the three families ---

SPATIAL_PAIRS = [('x', 'y'), ('cylR', 'cylz'), ('cylRphi', 'cylz'), ('r', 'phi'), ('phi', 'cth')]
VELOCITY_PAIRS = [('cylvR', 'cylvT'), ('z', 'vz'), ('r', 'vr'), ('cylvz', 'cylvT')]
ZOOM_PAIRS = [('cylvR', 'cylvT'), ('z', 'vz')]      # also drawn for the r < zoom_radius stars
ONE_D = [('cartesian', ['x', 'y', 'z', 'vx', 'vy', 'vz']),
         ('spherical', ['r', 'phi', 'cth', 'vr', 'vT', 'vth']),
         ('cylindrical', ['cylR', 'cylz', 'cylphi', 'cylvR', 'cylvz', 'cylvT'])]
LABEL_MEDIANS = [('cylvz', 'cylvT', 'vz_vphi'), ('cylR', 'cylz', 'R_z'), ('x', 'y', 'x_y')]     # of every label family
LABEL_ANIMATIONS = [('x', 'y'), ('y', 'z'), ('cylR', 'cylz'), ('cylvR', 'cylvT'), ('z', 'vz')]
ALL_DIMS = ['x', 'y', 'z', 'r', 'phi', 'cth', 'cylR', 'cylz', 'cylphi', 'cylRphi', 'vx', 'vy', 'vz', 'vr', 'vT',
            'vth', 'cylvR', 'cylvz', 'cylvT']


def gaia_preset_radius(preset):
    """The sample radius in kpc of a `gaia_<R>kpc` preset (`gaia_4kpc`, `gaia_6kpc`, ...), or None."""
    m = re.fullmatch(r'gaia_(\d+(?:\.\d+)?)kpc', str(preset))
    return float(m.group(1)) if m else None


def is_gaia_preset(preset):
    return gaia_preset_radius(preset) is not None


def gaia_action_preset(radius):
    """L_z-J_R window and bins of a Gaia sample of this radius. At 4 kpc it is GDR3's table. Otherwise L_z
    is 200 km/s x (r0 -/+ R) rounded outward to 100 (400-2900 at 6 kpc; 800-2500 at 4, against GDR3's
    800-2400) and J_R is GDR3's 250 scaled with R, rounded up to 50, both at GDR3's bin widths (10 and 3.6
    kpc km/s). Placeholders until the DR4 percentiles are seen."""
    if radius == 4:
        return GAIA_ACTION_LIMITS, GAIA_ACTION_BINS
    lz = (100 * np.floor(2 * max(R0 - radius, 0)), 100 * np.ceil(2 * (R0 + radius)))
    jr = (0, 50 * np.ceil(5 * radius / 4))
    return dict(Lz=lz, JR=jr), (int(round((lz[1] - lz[0]) / 10)), int(round(jr[1] / 3.6)))


def em_limits(r0, z_sun, radius):
    """Use Gaia's velocity windows and extend the position axes for the full EM catalogue."""
    limits = gaia_4kpc_limits(r0, z_sun)
    if radius != 4:
        z_bounds = (z_sun - radius, z_sun + radius)
        angle = np.degrees(np.arcsin(radius / r0)) if radius < r0 else 180
        limits.update(x=(-radius, radius), y=(-radius, radius), z=z_bounds, cylz=z_bounds,
                      r=(0, radius), cylR=(max(0., r0 - radius), r0 + radius),
                      cylphi=(180 - angle, 180 + angle), cylRphi=(-1.125 * radius, 1.125 * radius))
    return {**limits, **GAIA_ACTION_LIMITS}


EM_PAIRS = {'spatial': [*SPATIAL_PAIRS, ('r', 'cth')],
            '6d': [*VELOCITY_PAIRS, ('vx', 'vy'), ('Lz', 'JR')]}


def em_projection_counts(chunks, limits, valid, r0, solar):
    """Bin saved EM draws or catalogue rows in chunks so the catalogue is transformed only once per footprint."""
    pairs = [pair for family in EM_PAIRS.values() for pair in family]
    bins = {pair: GAIA_ACTION_BINS if pair == ('Lz', 'JR') else (N_BINS, N_BINS) for pair in pairs}
    dims = dict.fromkeys(d for _, group in ONE_D for d in group)
    one_d = {d: np.zeros(N_BINS, dtype=np.int64) for d in dims}
    two_d = {pair: np.zeros(bins[pair]) for pair in pairs}
    bounds = {d: ordered(lim) for d, lim in limits.items()}
    edges = {d: np.linspace(*bounds[d], N_BINS + 1) for d in dims}
    n = 0
    for eta in chunks:
        keep = utils.finite_rows(eta)
        if valid is not None:
            keep &= valid(eta)
        if not keep.any():
            continue
        sample = ProjectionSample(eta[keep], r0=r0, solar=solar)
        n += sample.n
        for d in dims:
            one_d[d] += np.histogram(sample.display(d), bins=edges[d])[0]
        for a, b in pairs:
            two_d[a, b] += np.histogram2d(sample.display(a), sample.display(b), bins=bins[a, b],
                                         range=[bounds[a], bounds[b]])[0]
    if n == 0:
        raise ValueError('No finite rows in the selected EM projection footprint')
    return n, one_d, two_d


def render_em_projections(data, chains, limits, output, footprint):
    """Animate each projection per chain with a fixed comparison against the observed catalogue."""
    n_data, data_1d, data_2d = data
    scale = {}
    for pair, nt in data_2d.items():
        floor = GAIA_COUNT_VMIN.get(pair, 1)
        peak = max(ns[pair].max() * n_data / n for chain in chains.values() for n, _, ns in chain.values())
        scale[pair] = (floor, float(max(10 * floor, nt.max(), peak)))
    for name, chain in chains.items():
        root = output / name
        for family, pairs in EM_PAIRS.items():
            folder = root / family
            folder.mkdir(parents=True)
            for pair in pairs:
                floor, top = scale[pair]
                frames = []
                for k, (n, _, ns) in chain.items():
                    title = f'Chain {name} · EM iteration {k} · {footprint}'
                    fig, _ = density_from_counts(data_2d[pair], ns[pair], n_data, n, pair,
                                                  [limits[d] for d in pair], title, floor, count_max=top)
                    frames.append(png_bytes(fig))
                gif(frames, folder / f'sample_counts_{stem(*pair)}.gif', ms=1000, hold_ms=3000)
        for family, dims in ONE_D:
            frames = []
            for k, (n, ns, _) in chain.items():
                title = f'Chain {name} · EM iteration {k} · {footprint}'
                fig, _ = histogram_from_counts(data_1d, n_data, dims, limits, n_rows=2,
                                               flow_counts=ns, n_sample=n, title=title)
                frames.append(png_bytes(fig))
            gif(frames, root / '6d' / f'1d_sample_counts_{family}.gif', ms=1000, hold_ms=3000)
    return {stem(*pair): value for pair, value in scale.items()}


def resolve_preset(preset, sample, zoom_radius=None):
    """The limits, bins and colour floors every figure of a run shares. `gaia_4kpc` is the fixed table
    of the GDR3 4 kpc sample (it needs physical units); `gaia_<R>kpc` is that table with the position axes
    of a sample of radius R (`em_limits`) and a wider action window (`gaia_action_preset`); `auto` takes the benchmark's percentile rule
    from the sample itself, and the zoom's from the stars inside it."""
    near = None if zoom_radius is None else sample.coords['r'] < zoom_radius
    zoom_dims = sorted({d for pair in ZOOM_PAIRS for d in pair})
    zoom_auto = None if near is None or not near.any() else {
        d: auto_limit(sample.display(d)[near], d) for d in zoom_dims}
    radius = gaia_preset_radius(preset)
    if radius is not None:
        if not sample.physical:
            raise ValueError(f'The {preset} limits preset requires physical kpc / 100 km/s input units')
        # The fixed zoom table is that of the 600 pc zoom; another radius takes the percentile rule.
        zoom = zoom_auto
        if zoom_radius == GAIA_ZOOM_RADIUS and near is not None and near.any():
            z_bounds = (sample.solar.z_sun - zoom_radius, sample.solar.z_sun + zoom_radius)
            zoom = {**GAIA_600PC_LIMITS, 'z': z_bounds, 'cylz': z_bounds}
        limits = em_limits(sample.r0, sample.solar.z_sun, radius)
        actions, action_bins = gaia_action_preset(radius)
        return dict(preset=preset, limits={d: limits[d] for d in ALL_DIMS}, zoom_limits=zoom,
                    count_vmin=GAIA_COUNT_VMIN, action_limits=actions, action_bins=action_bins,
                    action_bins_zoom=GAIA_ACTION_BINS_ZOOM, **GAIA_LABEL_WINDOWS,
                    **{k: category_preset(sample, k) for k, v in LABEL_FAMILIES.items() if v.get('categorical')})
    if preset != 'auto':
        raise ValueError(f"Unknown limits preset {preset!r}; use 'auto' or 'gaia_<R>kpc' (gaia_4kpc, gaia_6kpc)")
    limits = {d: auto_limit(sample.display(d), d) for d in ALL_DIMS}
    zoom = zoom_auto
    windows = {}
    for name, spec in LABEL_FAMILIES.items():
        windows[name] = None
        has = sample.has_label(name)
        if spec.get('categorical'):
            windows[name] = category_preset(sample, name)
        elif has is not None and has.any():
            lo, hi = (float(v) for v in np.percentile(sample.label(name)[has], [0.5, 99.5]))
            windows[name] = dict(window_range=(lo, hi), width=(hi - lo) / 10, step=(hi - lo) / 20, plot_range=(lo, hi))
    actions = None
    if sample.physical:
        actions = {d: auto_limit(sample.display(d), d) for d in ('Lz', 'JR')}
    return dict(preset=preset, limits=limits, zoom_limits=zoom, count_vmin={}, action_limits=actions,
                action_bins=N_BINS, action_bins_zoom=N_BINS, **windows)


def label_windows(window_range, width, step):
    lows = np.arange(window_range[0], window_range[1] - width + 1e-9, step)
    return [(float(l), float(l + width)) for l in lows]


class _Run:
    """What the three families share: the sample, the flow's draw if there is one, the preset, the output
    folder and a record of what was skipped and why."""

    def __init__(self, sample, output, preset, settings, flow=None):
        self.sample, self.flow, self.output, self.p = sample, flow, Path(output), preset
        self.limits = preset['limits']
        self.zoom_radius = settings.get('zoom_radius', 0.6)
        self.zoom_flow = bool(settings.get('zoom_flow', True)) and flow is not None
        self.with_spread = bool(settings.get('spread', False))
        self.wanted = settings.get('figures')       # None: every figure of the family
        self.skipped = {}
        self.near = None if self.zoom_radius is None else sample.coords['r'] < self.zoom_radius
        self.flow_near = None if flow is None or self.zoom_radius is None else flow.coords['r'] < self.zoom_radius
        self.zoom_limits = preset['zoom_limits'] if self.near is not None and self.near.any() else None
        if self.zoom_flow and self.zoom_limits is not None and not self.flow_near.any():
            self.zoom_flow = False
            self.skipped['zoom_flow'] = f"The flow's draw has no row inside r < {self.zoom_radius} kpc: the zooms show the data alone"

    def want(self, name):
        return self.wanted is None or name in self.wanted

    def skip(self, key, reason, *names):
        """Record a skip, unless figures were selected by name and none of `names` (file-name prefixes) is among them."""
        if self.wanted is None or any(w.startswith(n) for w in self.wanted for n in names):
            self.skipped[key] = reason

    def folder(self, family):
        path = self.output / family
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f'{path} already exists; choose a fresh output directory')
        path.mkdir(parents=True, exist_ok=True)
        return path

    def counts(self, folder, d1, d2, name, keep=None, lims=None, **kw):
        """Counts of the sample in two benchmark coordinates; returns what was resolved."""
        s = self.sample
        keep = slice(None) if keep is None else keep
        lims = lims or [self.limits[d1], self.limits[d2]]
        kw.setdefault('vmin', self.p['count_vmin'].get((d1, d2), 1))
        fig, rec = counts_figure(s.display(d1)[keep], s.display(d2)[keep], s.weights[keep], (d1, d2), lims,
                                 physical=s.physical, **kw)
        save(fig, folder / f'{name}.png')
        return rec

    def compared(self, folder, d1, d2, name, keep=None, flow_keep=None, lims=None):
        """The data's counts, the flow draw's and their significance in two benchmark coordinates."""
        s, f = self.sample, self.flow
        keep = slice(None) if keep is None else keep
        flow_keep = slice(None) if flow_keep is None else flow_keep
        lims = lims or [self.limits[d1], self.limits[d2]]
        fig, rec = density_figure(s.display(d1)[keep], s.display(d2)[keep], s.weights[keep],
                                  f.display(d1)[flow_keep], f.display(d2)[flow_keep], (d1, d2), lims,
                                  vmin=self.p['count_vmin'].get((d1, d2), 1), physical=s.physical)
        save(fig, folder / f'{name}.png')
        return rec

    def spread(self, folder, d1, d2, name):
        """The flow-to-flow spread of one pair, when the draw says which flow drew each row."""
        f = self.flow
        if f.member is None or len(np.unique(f.member)) < 2:
            self.skipped['spread'] = 'The flow-to-flow spread needs a draw with a member index and at least two flows'
            return None
        fig, rec = spread_figure(member_blocks(f, d1, d2), (d1, d2), [self.limits[d1], self.limits[d2]],
                                 physical=self.sample.physical)
        save(fig, folder / f'{name}.png')
        return rec

    def pairs(self, folder, pairs, zoom=()):
        """The benchmark's 2D figures of `pairs`, sample_counts_*: the data's counts, or with a flow draw three
        panels (data, flow, significance), and with `spread` a spread figure beside each. The zooms have the
        flow too unless `zoom_flow` is false."""
        figures = {}
        for d1, d2 in pairs:
            name = f'sample_counts_{stem(d1, d2)}'
            if self.want(name):
                figures[name] = (self.compared if self.flow is not None else self.counts)(folder, d1, d2, name)
            spread = f'spread_{stem(d1, d2)}'
            if self.flow is not None and self.with_spread and self.want(spread):
                rec = self.spread(folder, d1, d2, spread)
                if rec is not None:
                    figures[spread] = rec
        if self.near is None:
            return figures
        if self.zoom_limits is None:
            self.skipped['zoom'] = f'No star inside r < {self.zoom_radius} kpc'
            return figures
        for d1, d2 in zoom:
            lims = [self.zoom_limits[d1], self.zoom_limits[d2]]
            r = f'r{round(1000 * self.zoom_radius)}pc'
            name = f'sample_counts_{stem(d1, d2)}_{r}'
            if not self.want(name):
                continue
            if self.zoom_flow:
                figures[name] = dict(self.compared(folder, d1, d2, name, keep=self.near, flow_keep=self.flow_near,
                                                   lims=lims), n_stars=int(self.near.sum()))
            else:
                figures[name] = dict(self.counts(folder, d1, d2, name, keep=self.near, lims=lims),
                                     n_stars=int(self.near.sum()))
        return figures


def spatial_figures(run):
    folder = run.folder('spatial')
    return dict(figures=run.pairs(folder, SPATIAL_PAIRS))


def six_d_figures(run, settings):
    s, folder = run.sample, run.folder('6d')
    figures = {}
    for name, dims in ONE_D:
        if run.want(f'1d_sample_counts_{name}'):
            fig, rec = histogram_figure({d: s.display(d) for d in dims}, s.weights, dims, run.limits, n_rows=2,
                                        physical=s.physical,
                                        flow_values=None if run.flow is None else {d: run.flow.display(d) for d in dims})
            save(fig, folder / f'1d_sample_counts_{name}.png')
            figures[f'1d_sample_counts_{name}'] = rec
    figures.update(run.pairs(folder, VELOCITY_PAIRS, zoom=ZOOM_PAIRS))
    record = dict(figures=figures)

    if s.physical and run.p['action_limits'] is not None:
        record['actions'] = actions_figures(run, folder, settings)
    else:
        run.skip('actions', 'L_z and J_R need physical kpc and km/s input units', 'sample_counts_Lz_JR')

    if s.physical:
        record['maps'] = dispersion_and_error_maps(run, folder)
    else:
        run.skip('velocity_errors', 'The dispersion and error maps are in km/s: they need physical units',
                 'sample_dispersion', 'median_sigma')
    return record


def actions_figures(run, folder, settings):
    """L_z (x) and J_R (y): the data's counts, or with a flow draw its three panels, for all stars and for
    the r < zoom_radius zoom (with the flow unless `zoom_flow` is false; an extra linear copy of the data's zoom
    when settings['linear_zoom'])."""
    s, f, p = run.sample, run.flow, run.p
    a = s.actions()
    Lz, JR = s.display('Lz'), s.display('JR')
    ok = np.isfinite(JR) & (JR > 0)
    Lz, JR, w = Lz[ok], JR[ok], s.weights[ok]
    near = None if run.near is None else run.near[ok]
    if f is not None:
        fLz, fJR = f.display('Lz'), f.display('JR')
        fok = np.isfinite(fJR) & (fJR > 0)
        fLz, fJR = fLz[fok], fJR[fok]
        fnear = None if run.flow_near is None else run.flow_near[fok]
    window = [p['action_limits']['Lz'], p['action_limits']['JR']]
    # (file name, data rows, flow rows, bins, linear scale, with the flow)
    jobs = [('sample_counts_Lz_JR', slice(None), slice(None), p['action_bins'], False, f is not None)]
    if near is not None:
        z = f'Lz_JR_r{round(1000 * run.zoom_radius)}pc'
        with_flow = run.zoom_flow and fnear.any()
        jobs.append((f'sample_counts_{z}', near, fnear if with_flow else None, p['action_bins_zoom'], False, with_flow))
        if settings.get('linear_zoom', False):
            jobs.append((f'sample_counts_{z}_linear', near, None, p['action_bins_zoom'], True, False))
    figures = {}
    for name, keep, fkeep, bins, linear, with_flow in jobs:
        if not run.want(name):
            continue
        if with_flow:
            fig, rec = density_figure(Lz[keep], JR[keep], w[keep], fLz[fkeep], fJR[fkeep], ('Lz', 'JR'), window,
                                      bins=bins, physical=s.physical)
        else:
            fig, rec = counts_figure(Lz[keep], JR[keep], w[keep], ('Lz', 'JR'), window, bins=bins, linear=linear,
                                     physical=s.physical)
        figures[name] = rec
        rec['n_stars'] = len(Lz[keep])
        save(fig, folder / f'{name}.png')
    percentiles = {n: [float(v) for v in np.percentile(x, [1, 10, 50, 90, 99])] for n, x in [('Lz', Lz), ('JR', JR)]}
    return dict(figures=figures, v_c_flat_km_s=s.solar.v_c, R_g_floor_kpc=s.solar.rg_floor,
                fraction_floored=a['fraction_floored'], stars_without_positive_JR=int((~ok).sum()),
                percentiles_1_10_50_90_99_kpc_km_s=percentiles, limits=p['action_limits'],
                method='epicycle about R_g = |L_z| / v_c with a flat rotation curve; J_z not drawn',
                solar_velocity_km_s=list(s.solar.v_sun), z_sun_kpc=s.solar.z_sun)


def dispersion_and_error_maps(run, folder):
    """The velocity dispersion the stars actually have (1.4826 MAD per bin, observational error included)
    in R-z and x-y for v_phi, v_z and v_R, `sample_dispersion_phi_z_R_in_*`: with a flow draw one row per
    velocity of data | flow | difference in sigmas (the flow on the data's colour range; the draw has no
    observational error), without it the three velocities one above the other. With astrometry also the
    per-star velocity error (median per bin), `median_sigma_phi_z_R_in_*`, of the data alone."""
    s, f = run.sample, run.flow
    have_errors = s.astrom is not None and s.astrom_errors is not None
    sig = None
    if have_errors:
        check = cylindrical_velocities(s.astrom[:2000].astype('f8'), s.r0)
        ref = np.stack([s.display('cylvR')[:2000], s.display('cylvT')[:2000], s.display('cylvz')[:2000]], 1)
        if np.abs(check - ref).max() >= 0.5:
            raise ValueError('The error propagation uses another velocity basis than the benchmark')
        sig = velocity_errors(s.astrom, s.astrom_errors, s.r0)
    else:
        run.skip('velocity_errors', 'The per-star error maps need astrom and astrom_errors', 'median_sigma')

    def velocities(sample):      # display(cylvT) is -v_phi
        return np.stack([sample.display('cylvR'), sample.display('cylvT'), sample.display('cylvz')], 1)

    vel = velocities(s)
    fvel = None if f is None else velocities(f)
    names = [(r'$-v_\phi$', 1), (r'$v_z$', 2), (r'$v_R$', 0)]
    unit = ' (km/s)'
    maps = {}
    for (d1, d2), tag in [(('cylR', 'cylz'), 'R_z'), (('x', 'y'), 'x_y')]:
        lims = [run.limits[d1], run.limits[d2]]
        for kind, what, source in [('median', 'median error of', sig), ('sigma', 'dispersion of', vel)]:
            name = f'median_sigma_phi_z_R_in_{tag}' if kind == 'median' else f'sample_dispersion_phi_z_R_in_{tag}'
            if source is None or not run.want(name):
                continue
            compared = kind == 'sigma' and f is not None
            panels = []
            for v, i in names:
                panel = dict(dims=(d1, d2), x=s.display(d1), y=s.display(d2), lims=lims, values=source[:, i],
                             kind=kind, cmap='magma', percentiles=(2, 98), label=rf'{what} {v}{unit}')
                if compared:
                    panel['flow'] = dict(x=f.display(d1), y=f.display(d2), values=fvel[:, i])
                panels.append(panel)
            title = 'per-star velocity error, median per bin' if kind == 'median' else (
                'sample dispersion, 1.4826 MAD per bin; the data include observational error' if compared
                else 'sample dispersion, 1.4826 MAD per bin, observational error included')
            fig, rec = statistic_figure(panels, title=title, physical=s.physical,
                                        layout='row' if kind == 'median' else 'column')
            save(fig, folder / f'{name}.png')
            maps[name] = rec
    out = dict(figures=maps, min_count=MIN_COUNT)
    if sig is not None:
        out.update(method='first-order, central differences of astrometry -> eta -> (v_R, v_phi, v_z), independent errors',
                   median_over_stars_km_s=[float(np.median(sig[:, i])) for i in range(3)])
    return out


def label_figures(run, key):
    """Median maps of the label `key` (a `LABEL_FAMILIES` entry), its 1D histogram and the sliding-window
    animations, into the folder `key`. With a flow draw that has the label each is drawn beside the draw's: the
    median maps as data | flow | difference in sigmas, the histogram with the flow's curve and a significance row,
    the animations as three panels per window."""
    s, f = run.sample, run.flow
    spec, preset = LABEL_FAMILIES[key], run.p[key]
    values, has = s.label(key), s.has_label(key)
    if has is None or not has.any():
        lacks = f'{key}_<category> columns' if spec.get('categorical') else key
        run.skipped[key] = f'The sample has no {spec["text"]} (theta_names lacks {lacks}, or every value is NaN)'
        return None
    if preset is None:
        run.skipped[key] = f'The limits preset has no {spec["text"]} windows'
        return None
    if spec.get('categorical'):
        return category_figures(run, key)
    fh = None if f is None else f.has_label(key)
    with_flow = fh is not None and bool(fh.any())
    if f is not None and not with_flow:
        run.skipped[f'{key}_flow'] = (f"The flow's draw has no {spec['text']}: the flows are not conditioned on it, "
                                      f"or their theta distribution was not trained: the {spec['text']} figures show "
                                      'the data alone')
    folder = run.folder(key)
    w = s.weights
    one_d = {}
    if run.want(f'1d_{key}'):
        fig, one_d[f'1d_{key}'] = histogram_figure(
            {key: values[has]}, w[has], [key], {key: preset['plot_range']}, physical=s.physical,
            flow_values={key: f.label(key)[fh]} if with_flow else None)
        save(fig, folder / f'1d_{key}.png')

    median = {}
    for d1, d2, tag in LABEL_MEDIANS:
        name = f'median_{key}_{tag}'
        if not run.want(name):
            continue
        panel = dict(dims=(d1, d2), x=s.display(d1)[has], y=s.display(d2)[has], lims=[run.limits[d1], run.limits[d2]],
                     values=values[has], kind='median', cmap='viridis', label=spec['median_label'])
        if with_flow:
            panel['flow'] = dict(x=f.display(d1)[fh], y=f.display(d2)[fh], values=f.label(key)[fh])
        fig, rec = statistic_figure([panel], physical=s.physical)
        save(fig, folder / f'{name}.png')
        median[name] = rec[0]

    # How many stars have the label. A rate that varies in position leaves p(v | x, theta) alone,
    # but the conditioned flow's n(x | theta) inherits it.
    R, z = s.display('cylR'), s.display('cylz')
    inner = (R < 6) & (np.abs(z) < 0.3)
    label_fraction = dict(overall=float(has.mean()), R_below_6_kpc_and_abs_z_below_0p3_kpc=float(has[inner].mean()),
                          abs_z_above_1_kpc=float(has[np.abs(z) > 1].mean()), n_stars_in_inner_box=int(inner.sum()))

    animations = []
    for d1, d2 in LABEL_ANIMATIONS:
        name = f'sample_counts_{d1}_{d2}_fraction'
        if run.want(name):
            animations.append(label_gif(run, folder / 'gifs', d1, d2, name, key))
    return {'one_d': one_d, f'median_{key}': median,
            f'{key}_windows': label_windows(preset['window_range'], preset['width'], preset['step']),
            'min_count': MIN_COUNT, 'label_fraction': label_fraction, 'animations': animations}


def category_figures(run, key):
    """The figures of the categorical label `key`: its animations, a frame per category, beside the flow's draw when
    the draw has the same categories in the same order. The record counts each category's stars and rows."""
    s, f, spec = run.sample, run.flow, LABEL_FAMILIES[key]
    categories = run.p[key]['categories']
    fh = None if f is None else f.has_label(key)
    with_flow = fh is not None and bool(fh.any())
    if f is not None and not with_flow:
        run.skipped[f'{key}_flow'] = f"The flow's draw has no {spec['text']}: the {spec['text']} figures show the data alone"
    elif with_flow and f.categories(key) != categories:
        run.skipped[f'{key}_flow'] = (f"The flow's draw has the {spec['text']} categories {f.categories(key)}, the data "
                                      f"{categories}: the {spec['text']} figures show the data alone")
        with_flow = False
    folder = run.folder(key)
    counts = {c: dict(n_stars=int(s.weights[s.label(key) == k].sum()),
                      **({'n_flow': int(np.sum(f.label(key) == k))} if with_flow else {}))
              for k, c in enumerate(categories)}
    animations = []
    for d1, d2 in LABEL_ANIMATIONS:
        name = f'sample_counts_{d1}_{d2}_fraction'
        if run.want(name):
            animations.append(label_gif(run, folder / 'gifs', d1, d2, name, key, use_flow=with_flow))
    return {'categories': categories, 'names': [category_name(key, c) for c in categories], 'counts': counts,
            'note': f'{spec["text"]} is categorical: a frame per category, and no median maps or 1D histogram',
            'min_count': MIN_COUNT, 'animations': animations}


def label_frames(key, preset):
    """The frames of the animations of the label `key`: (low, high, title, record) for each sliding window, or for
    each category of a categorical label (its index ± 0.5, titled by `category_name`)."""
    spec = LABEL_FAMILIES[key]
    if spec.get('categorical'):
        return [(k - .5, k + .5, category_name(key, c), {key: c}) for k, c in enumerate(preset['categories'])]
    d = spec['decimals']
    return [(a, b, rf'${spec["symbol"]} \in [{a:+.{d}f},\ {b:+.{d}f})$', {f'{key}_window': [a, b]})
            for a, b in label_windows(preset['window_range'], preset['width'], preset['step'])]


def label_gif(run, folder, d1, d2, name, key, use_flow=True):
    """Counts in d1-d2 for the stars in each frame of the label `key` (a sliding window, or a category: `label_frames`),
    each panel drawn as the fraction of its own stars (rows, for the flow) per bin: the data alone, or with a flow
    draw that has the label (and `use_flow`) data | flow | significance per frame. All frames share one turbo log
    range, from one star of the most populous frame to the largest fraction in any frame, so a colour is the same
    density in every frame and a population that spreads out dims. A per-frame range would hang on each frame's
    single largest bin, which is shot noise in a sparse window. The title says how many stars the frame holds."""
    s, f, p = run.sample, run.flow, run.p[key]
    values, has = s.label(key), s.has_label(key)
    fvalues, fhas = (None, None) if f is None else (f.label(key), f.has_label(key))
    with_flow = use_flow and fhas is not None and bool(fhas.any())
    folder.mkdir(parents=True, exist_ok=True)
    lims = [run.limits[d1], run.limits[d2]]
    lo = [ordered(l) for l in lims]
    x, y = s.display(d1), s.display(d2)
    fx, fy = (f.display(d1), f.display(d2)) if with_flow else (None, None)
    windows, top, most = [], 0.0, 1.0
    for a, b, window, entry in label_frames(key, p):
        keep = has & (values >= a) & (values < b)
        fkeep = fhas & (fvalues >= a) & (fvalues < b) if with_flow else None
        windows.append((window, entry, keep, fkeep))
        n = float(s.weights[keep].sum())
        if n > 0:
            most = max(most, n)
            top = max(top, np.histogram2d(x[keep], y[keep], bins=N_BINS, range=lo, weights=s.weights[keep])[0].max() / n)
        if with_flow and fkeep.any():
            top = max(top, np.histogram2d(fx[fkeep], fy[fkeep], bins=N_BINS, range=lo)[0].max() / fkeep.sum())
    fraction_range = (1 / most, max(top, 10 / most))
    frames, records = [], []
    for window, entry, keep, fkeep in windows:
        if with_flow:
            fig, rec = density_figure(x[keep], y[keep], s.weights[keep], fx[fkeep], fy[fkeep], (d1, d2), lims,
                                      physical=s.physical, fraction_range=fraction_range,
                                      title=rf'{window}     $N_\mathrm{{data}} = {keep.sum():,}$     '
                                            rf'$N_\mathrm{{flow}} = {fkeep.sum():,}$')
            records.append({**entry, 'n_stars': int(keep.sum()), 'n_flow': int(fkeep.sum()),
                            'largest_fraction': rec['largest_shown']})
        else:
            fig, rec = counts_figure(x[keep], y[keep], s.weights[keep], (d1, d2), lims, physical=s.physical,
                                     fraction_range=fraction_range, text='fraction of the stars per bin',
                                     title=rf'{window}     $N = {keep.sum():,}$')
            records.append({**entry, 'n_stars': int(keep.sum()), 'largest_fraction': rec['largest_fraction']})
        frames.append(png_bytes(fig))
    gif(frames, folder / f'{name}.gif')
    return dict(file=f'{name}.gif', dims=[d1, d2], limits=[list(l) for l in lims], with_flow=with_flow,
                colour='turbo, logarithmic fraction of each panel\'s own stars per bin, one range for all frames',
                colour_range=[float(v) for v in fraction_range], frames=records)


def draw_figures(sample, output, preset='gaia_4kpc', settings=None, flow=None):
    """Draw the figures of the requested families into `output/<family>/` and return the record of
    what was drawn (limits, colour ranges, selection counts, what was skipped and why). `output` must
    have no folder of a requested family with files in it.

    `flow` is a ProjectionSample of a flow ensemble's draw (`member` set to say which flow drew each row,
    and the caller having applied the data's volume and mask). With it each pair is drawn in three panels,
    the data's counts, the draw's and their Poisson significance, the dispersion and median label maps
    show the flow and the difference in sigmas beside the data, the 1D histograms the flow's curve and a
    significance row, the label animations three panels per window, and the draw's L_z and J_R are
    computed like the data's. It must share the data's units, R0 and `Solar`. Without it the figures are
    the data alone.

    settings (all optional): families (default all of `FAMILIES`), figures (a list of file stems to draw),
    zoom_radius (kpc, default 0.6; None draws no zoom), zoom_flow (the zoom figures with the flow too, default
    on; a draw with no row inside the zoom leaves them data-only), spread (a flow-to-flow spread figure beside each
    pair's, needs `member`), linear_zoom (an extra linear-scale L_z-J_R zoom of the data).
    """
    settings = dict(settings or {})
    families = list(settings.get('families', FAMILIES))
    if set(families) - set(FAMILIES):
        raise ValueError(f'Unknown projection families: {sorted(set(families) - set(FAMILIES))}')
    if flow is not None and (flow.physical != sample.physical or flow.r0 != sample.r0 or flow.solar != sample.solar):
        raise ValueError("The flow's draw must share the data's units, R0 and Solar")
    run = _Run(sample, output, resolve_preset(preset, sample, settings.get('zoom_radius', 0.6)), settings, flow)
    record = {}
    if 'spatial' in families:
        record['spatial'] = spatial_figures(run)
    if '6d' in families:
        record['6d'] = six_d_figures(run, settings)
    for key in LABEL_FAMILIES:
        if key in families:
            labelled = label_figures(run, key)
            if labelled is not None:
                record[key] = labelled
    limits = run.limits
    outside = {d: float(np.mean((sample.display(d) < min(limits[d])) | (sample.display(d) > max(limits[d]))))
               for d in sorted(limits)}
    flow_record = None
    if flow is not None:
        members, counts = (None, None) if flow.member is None else np.unique(flow.member, return_counts=True)
        flow_record = dict(n_rows=flow.n, n_members=None if members is None else len(members),
                           rows_per_member=None if counts is None else [int(c) for c in counts],
                           zoom_with_flow=run.zoom_flow, spread=run.with_spread)
    return dict(
        preset=run.p['preset'], physical_units=sample.physical, galactic_centre_R0_kpc=sample.r0,
        z_sun=sample.solar.z_sun,
        stars_shown=sample.n,
        **{f'stars_with_{key}': None if sample.has_label(key) is None else int(sample.has_label(key).sum())
           for key in LABEL_FAMILIES},
        limits={d: list(limits[d]) for d in outside}, fraction_outside_limits=outside,
        zoom=None if run.zoom_limits is None else dict(
            heliocentric_r_below_kpc=run.zoom_radius, n_stars=int(run.near.sum()),
            limits={d: list(v) for d, v in run.zoom_limits.items()}),
        flow=flow_record,
        notes=dict(
            cylRphi="R (cylindrical phi - 180 deg) in kpc: zero at the Sun's azimuth, positive towards negative y",
            file_names='phi in a file name is the Galactic longitude l; the figures are labelled l',
            colour='turbo, logarithmic from 1 star to the largest bin of the figure (a floor where recorded)',
            significance='flow minus data per bin in Poisson sigma from the pooled rate (the benchmark\'s third panel); '
                         'the flow panel is scaled to the data\'s total'),
        families=record, skipped=run.skipped)
