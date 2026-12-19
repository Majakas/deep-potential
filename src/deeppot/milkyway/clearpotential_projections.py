"""Paper-style projections adapted from potential_analysis.ipynb (Gaia 202601).

Standalone renderers: no notebook globals, flow evaluation, or training dependencies.
Deterministic quadrature replaces random-bin noise. Every projection and radial
normalization is computed per potential BEFORE the ensemble median. R-z projections
average over the surveyed azimuth at fixed R,z; x-y projections average a stated slab.
Unsupported pixels remain blank; there is no nearest-fill across the survey mask.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from scipy.interpolate import PchipInterpolator
from scipy.stats import binned_statistic
from astropy import units as u

from deeppot import utils


GROUPS = ('rho_R_z', 'sigma_R_absz', 'acc_R_z', 'acc_x_y', 'n_R_z', 'n_x_y', 'rho_x_y',
          )
REFERENCES = {'MWPotential2014': '2014', 'MilkyWayPotential2022': '2022'}


def ratio_boundaries():
    """Eleven bands centred on 0.5, 0.6, ..., 1.5, including a neutral band at 1."""
    return np.linspace(.45, 1.55, 12)
RHO_MAJOR = np.array([.2, .3, .6, 1., 1.8, 3.2, 5.6, 10., 17.8])
# 0.25-dex bands over 0.001-178, the range of a 6 kpc sample (inner plane ~1.1 M_sun/pc^3).
RHO_COLORS = 10.**np.arange(-3, 2.26, .25)
ACC_LIMITS = ((-10.25, -3.75), (-1.625, 1.625), (-6.5, 6.5))
ACC_CMAPS = ('Blues', 'PuOr', 'RdBu')
ACC_UNIT = ((100*u.km/u.s)**2/u.kpc).to(u.mm/u.s/u.yr).value
_RHO_LABEL = r'$\rho$ ($10^{-2}$ M$_\odot$/pc$^3$)'
_MAJOR_XY = np.array([1., 1.8, 3.2, 5.6, 10., 17.8, 31.6, 56.2, 100.])
# Colour bands, black/white contour levels and colourbar of the density contour figures, by grid kind.
# Values are divided by `unit` first: rho in 0.01 M_sun/pc^3, Sigma(<|z|) in M_sun/pc^2.
CONTOUR_STYLES = {
    'R_z': dict(unit=.01, levels=RHO_COLORS, major=RHO_MAJOR, ticks=[.001, .01, .1, 1., 10., 100.],
                ticklabels=['0.001', '0.01', '0.1', '1', '10', '100'], label=_RHO_LABEL),
    # XY probes the dense midplane in finer 0.125-dex bands over 0.1-178, which 6 kpc
    # slabs need (0.5th percentile 0.02-0.06, maximum 126); the few pixels below take the lowest colour.
    'x_y': dict(unit=.01, levels=10.**np.arange(-1, 2.26, .125), major=np.r_[.32, .56, _MAJOR_XY, 178.],
                ticks=[.1, .31623, 1., 3.1623, 10., 31.6228, 100.],
                ticklabels=['0.1', '0.32', '1', '3.2', '10', '32', '100'], label=_RHO_LABEL),
    'R_absz': dict(unit=1., levels=10.**np.arange(0, 2.76, .125), major=np.r_[_MAJOR_XY, 178., 316., 562.],
                   ticks=[1., 10., 100.], ticklabels=['1', '10', '100'],
                   label=r'$\Sigma(<|z|)$ (M$_\odot$/pc$^2$)'),
}
# Sigma / Sigma_ref: 0.025 bands centred on 0.8, 0.825, ..., 1.2 (the column errors are a few per cent).
COLUMN_RATIO_BOUNDARIES = np.linspace(.7875, 1.2125, 18)


def acceleration_boundaries(key, projection='R_z'):
    if key == 'a_z' and projection == 'x_y':
        return np.linspace(-.55, .55, 12)
    index = {'a_R': 0, 'a_phi': 1, 'a_z': 2}[key]
    return np.linspace(*ACC_LIMITS[index], 14)


def projection_grid(kind, radius, r0, bins, nodes, valid, half_height=None, *,
                    clip_slab=False, z_sun=0., matched_azimuth=False, z_center=0., z_max=None):
    """Return pixel edges, quadrature positions and valid-volume weights.

    At fixed R,z the cylindrical Jacobian R cancels from the azimuthal mean. The
    permitted azimuth is derived from the heliocentric sphere, then the actual survey
    mask is applied at every node. XY columns have a fixed thickness and circular
    footprint, as in the notebook; Gauss-Legendre nodes resolve the thin midplane.
    With clip_slab, edge columns extend only as far as the sphere allows. A zero
    XY half-height requests an exact z=0 slice, with one node per pixel.
    Heights and slab limits refer to the Galactic plane. q remains heliocentric,
    so the validity mask sees the survey sphere centred at z_sun on the plot.
    With matched_azimuth, reflected R-z pixels share nodes inside both sightlines.
    An XY slab is centred at z_center above the Galactic plane (tomography); 0 is the midplane slab.
    An R-z grid spans |z| <= z_max above the Galactic plane when z_max is given (a zoom on the disk,
    still `bins` rows), else the whole sphere.
    """
    if kind == 'R_z':
        if r0 <= radius:
            raise ValueError('R-z survey projection requires r0 > survey radius')
        xe = np.linspace(r0-radius, r0+radius, bins+1)
    else:
        xe = np.linspace(-radius, radius, bins+1)
    if z_max is not None and kind != 'R_z':
        raise ValueError('z_max applies to R-z grids only')
    y_max = (radius + abs(z_sun) if z_max is None else float(z_max)) if kind == 'R_z' else radius
    ye = np.linspace(-y_max, y_max, bins+1)
    x, y = np.meshgrid((xe[:-1]+xe[1:])/2, (ye[:-1]+ye[1:])/2)
    t, w = np.polynomial.legendre.leggauss(nodes)
    if kind == 'R_z':
        z_helio = y-z_sun
        z2 = z_helio*z_helio
        if matched_azimuth:
            z2 = np.maximum(z2, z2[::-1])
        cosmax = (x*x+r0*r0+z2-radius*radius)/(2*x*r0)
        width = np.arccos(np.clip(cosmax, -1, 1))
        phi = width[..., None]*t
        q = np.stack([r0-x[..., None]*np.cos(phi), x[..., None]*np.sin(phi),
                      np.broadcast_to(z_helio[..., None], phi.shape)], axis=-1)
        footprint = (x-r0)**2+z2 < radius*radius
    elif kind == 'x_y':
        if half_height is None or not np.isfinite(half_height) or half_height < 0:
            raise ValueError('XY projection needs a finite nonnegative slab half-height')
        if not clip_slab and half_height >= radius:
            raise ValueError('XY projection needs a slab half-height below the radius for full columns')
        r2 = x*x+y*y
        if half_height == 0:
            nodes, t, w = 1, np.zeros(1), np.ones(1)
            footprint = r2+(z_center-z_sun)**2 < radius*radius
            mid, width = np.full(x.shape, z_center-z_sun), np.ones(x.shape)
        elif clip_slab:
            chord = np.sqrt(np.maximum(radius*radius-r2, 0.))
            low = np.maximum(-chord, z_center-half_height-z_sun)
            high = np.minimum(chord, z_center+half_height-z_sun)
            footprint = high > low
            mid, width = (low+high)/2, np.maximum(high-low, 0.)/2
        else:
            footprint = r2+(half_height+abs(z_center-z_sun))**2 < radius*radius
            mid, width = np.full(x.shape, z_center-z_sun), np.full(x.shape, half_height)
        q = np.stack([np.broadcast_to(x[..., None], (*x.shape, nodes)),
                      np.broadcast_to(y[..., None], (*y.shape, nodes)),
                      mid[..., None]+width[..., None]*t], axis=-1)
    else:
        raise ValueError(kind)
    shape = q.shape[:-1]
    q = q.reshape(-1, 3).astype('f4')
    support = valid(q).reshape(shape) & footprint[..., None]
    weights = width[..., None]*w*support
    return dict(kind=kind, edges=(xe, ye), x=x, y=y, q=q, shape=shape, weights=weights,
                support=weights.ravel() > 0, half_height=half_height, z_sun=z_sun, z_center=z_center)


def project(values, grid):
    """Volume mean at each pixel, preserving holes rather than inventing values."""
    a = np.asarray(values).reshape(grid['shape'])
    weights = np.where(np.isfinite(a), grid['weights'], 0.)
    numerator = np.sum(np.where(weights > 0, a, 0.)*weights, axis=-1)
    denominator = weights.sum(axis=-1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def column_density(maps, grid):
    """Sigma(R, <|z|) = integral of rho from -|z| to |z| at fixed R, in M_sun/pc^2, from azimuthal-mean rho maps
    (M_sun/pc^3; `project` on an R-z `grid`, rows z). The grid must be symmetric about the plotted z = 0 with an even
    number of rows. Midpoint rule over whole pixels, so the value at |z| is the integral up to that pixel edge. At a
    given R the integral is blank from the first unsupported pixel on either side outward, because the column is then
    incomplete. Returns the maps (..., nz/2, nR) and their grid (kind 'R_absz', |z| at the upper pixel edges)."""
    if grid['kind'] != 'R_z':
        raise ValueError('The column density needs an R-z grid')
    xe, ze = grid['edges']
    half, odd = divmod(len(ze)-1, 2)
    if odd or not np.allclose(ze, -ze[::-1]):
        raise ValueError('The column density needs an R-z grid symmetric about z=0 with an even number of rows')
    a = np.asarray(maps, dtype=float)
    both = a[..., half:, :]+a[..., :half, :][..., ::-1, :]
    sigma = np.cumsum(both*(ze[1]-ze[0])*1000., axis=-2)      # a NaN stays NaN further out
    x, y = np.meshgrid((xe[:-1]+xe[1:])/2, ze[half+1:])
    return sigma, dict(kind='R_absz', edges=(xe, ze[half:]), x=x, y=y, z_sun=abs(grid.get('z_sun', 0.)))


def north_south_grid(grid):
    """Use the same surveyed azimuth at z and -z, relative to the plotted z=0 plane."""
    if grid['kind'] != 'R_z' or not np.allclose(grid['y'], -grid['y'][::-1]):
        raise ValueError('North-south comparison requires an R-z grid symmetric about z=0')
    weights = np.minimum(grid['weights'], grid['weights'][::-1])
    return {**grid, 'weights': weights, 'support': weights.ravel() > 0}


def north_south_ratio(member_maps):
    """Per-member n(R,z) / mean(n(R,z), n(R,-z)); unsupported pairs stay blank."""
    values = np.asarray(member_maps, dtype=float)
    reflected = values[..., ::-1, :]
    denominator = .5*(values+reflected)
    good = np.isfinite(values) & np.isfinite(reflected) & (values > 0) & (reflected > 0)
    return np.divide(values, denominator, out=np.full_like(values, np.nan), where=good)


def evaluate(models, grid, quantities, origin, factors, theta=None, north_south=False):
    q, ok = grid['q'], grid['support']
    result = {k: [] for k in quantities}
    if north_south:
        if 'n' not in quantities:
            raise ValueError('North-south comparison requires n')
        paired_grid = north_south_grid(grid)
        result['n_north_south_ratio'] = []
    for j, model in enumerate(models):
        values = {}
        if set(quantities) & {'rho', 'a_R', 'a_phi', 'a_z'}:
            _, acc, rho = utils.get_phi_values(model, q[ok], batch_size=8192,
                disable_tqdm=True, convert_rho_to_msunpc3=True)
            values['rho'] = np.ravel(rho)
            if any(k.startswith('a_') for k in quantities):
                cyl = utils.calc_coords(q[ok], cylindrical_origin=origin, vector_field=acc)
                values.update(a_R=cyl['cylR']*ACC_UNIT, a_phi=cyl['cylphi']*ACC_UNIT,
                              a_z=cyl['cylz']*ACC_UNIT)
        if 'n' in quantities:
            th = None if theta is None else np.broadcast_to(theta, (ok.sum(), len(theta)))
            values['n'] = utils.get_n_values(model, q[ok], theta=th,
                batch_size=8192, disable_tqdm=True)[0]/factors[j]
        for k in quantities:
            full = np.full(len(q), np.nan)
            full[ok] = values[k]
            result[k].append(project(full, grid))
            if k == 'n' and north_south:
                # Reuse the evaluated n values; only the azimuthal weights change.
                paired = project(full, paired_grid)
                result['n_north_south_ratio'].append(north_south_ratio(paired))
    return {k: np.asarray(v) for k, v in result.items()}


def axisymmetric_ratio(member_maps, grid, r0, radius, radial_bins=64):
    """Remove each member's local annular mean, using only surveyed slab volume.

    This is a local axisymmetric reference, not a full-Galaxy azimuthal average.
    PCHIP avoids cubic-spline overshoot; no extrapolation or tiny-denominator fudge.
    Negative/zero annular densities cannot define a fractional density and are blank.
    """
    R = np.hypot(grid['x']-r0, grid['y']).ravel()
    weights = grid['weights'].sum(axis=-1).ravel()
    edges = np.linspace(r0-radius, r0+radius, radial_bins+1)
    centers = (edges[1:]+edges[:-1])/2
    result = []
    for member in member_maps:
        v = member.ravel()
        good = np.isfinite(v) & (weights > 0)
        numerator = binned_statistic(R[good], v[good]*weights[good], 'sum', bins=edges).statistic
        denominator = binned_statistic(R[good], weights[good], 'sum', bins=edges).statistic
        profile = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
        ok = np.isfinite(profile) & (profile > 0)
        ratio = np.full_like(v, np.nan)
        # Interpolate only within consecutive valid radial runs, never bridge an invalid annulus.
        for segment in np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1)+1):
            if len(segment) < 2:
                continue
            den = PchipInterpolator(centers[segment], profile[segment], extrapolate=False)(R)
            use = good & np.isfinite(den) & (den > 0)
            ratio[use] = v[use]/den[use]
        result.append(ratio.reshape(member.shape))
    return np.asarray(result)


def _axes(count=1, contour=False):
    if count == 2:
        # Fixed rectangles let density, dust and spiral figures be flicked between.
        fig = plt.figure(figsize=(10., 5.5))
        axs = [fig.add_axes([left, .12, .4, 4/5.5]) for left in (.07, .56)]
        caxs = [fig.add_axes([left, .88, .4, .035]) for left in (.07, .56)]
        return fig, axs, caxs
    width = (6. if contour else 5.) if count == 1 else 5.*count
    fig, axes = plt.subplots(2, count, figsize=(width, 6.6 if contour else 5.5),
        height_ratios=[.1, 2], squeeze=False, layout='compressed')
    return fig, axes[1], axes[0]


def _decorate(ax, grid, r0, title):
    xe, ye = grid['edges']
    ax.set(xlim=(xe[0], xe[-1]), ylim=(ye[0], ye[-1]),
           xlabel='$x$ (kpc)' if grid['kind'] == 'x_y' else '$R$ (kpc)',
           ylabel={'R_z': '$z$ (kpc)', 'R_absz': '$|z|$ (kpc)', 'x_y': '$y$ (kpc)'}[grid['kind']])
    ax.set_box_aspect(1)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    star = (0., 0.) if grid['kind'] == 'x_y' else (r0, grid.get('z_sun', 0.))
    ax.scatter(*star, color='black', marker='*', s=20)
    ax.text(.03, .97, title, transform=ax.transAxes, va='top', fontsize=8,
            bbox=dict(facecolor='white', alpha=.7, edgecolor='none'))


def _map(ax, cax, fig, values, grid, label, cmap='viridis', limits=None, log=False,
         boundaries=None, style='contours', continuous=False, color_refinement=1, ticks=None):
    v = np.asarray(values)
    if limits is None:
        finite = v[np.isfinite(v) & ((v > 0) if log else True)]
        if not len(finite):
            limits = (1e-4, 1.) if log else (0., 1.)
        else:
            limits = (float(finite.min()), float(finite.max()))
            if limits[0] == limits[1]:
                limits = (limits[0]*.99, limits[1]*1.01) if log else (limits[0]-.01, limits[1]+.01)
    if continuous and boundaries is not None:
        raise ValueError('Continuous maps cannot also specify discrete boundaries')
    if continuous:
        levels = np.linspace(*limits, 257)
        norm = colors.Normalize(*limits)
        cm = plt.get_cmap(cmap).with_extremes(bad='white')
        ticks = np.linspace(*limits, 5) if ticks is None else ticks
    else:
        if boundaries is None:
            if log:
                # Half-decade colour centres, with labelled integer decades.
                lo, hi = np.floor(2*np.log10(limits[0]))/2, np.ceil(2*np.log10(limits[1]))/2
                centres = np.arange(lo, hi+.01, .5)
                boundaries = 10.**np.r_[centres-.25, centres[-1]+.25]
            else:
                boundaries = np.linspace(*limits, 14)
        levels = np.asarray(boundaries)
        centres = np.sqrt(levels[:-1]*levels[1:]) if log else (levels[:-1]+levels[1:])/2
        ticks = (10.**np.arange(np.ceil(np.log10(centres[0])), np.floor(np.log10(centres[-1]))+1)
                 if log else centres[::2] if len(centres) > 11 else centres)
        if int(color_refinement) != color_refinement or color_refinement < 1:
            raise ValueError('color_refinement must be a positive integer')
        if color_refinement > 1:
            # Refine between colour centres so existing ticks (and unity) stay
            # centred. Eleven bands become 41 at factor four, with 0.025 steps.
            positions = np.log10(centres) if log else centres
            positions = np.linspace(positions[0], positions[-1],
                int(color_refinement)*(len(centres)-1)+1)
            half_step = (positions[1]-positions[0])/2
            levels = np.r_[positions-half_step, positions[-1]+half_step]
            if log:
                levels = 10.**levels
        cm = plt.get_cmap(cmap).resampled(len(levels)-1).with_extremes(bad='white')
        norm = colors.LogNorm(levels[0], levels[-1]) if log else colors.BoundaryNorm(levels, cm.N, clip=True)
    if style == 'pixels':
        im = ax.pcolormesh(*grid['edges'], np.ma.masked_invalid(v), cmap=cm, norm=norm, rasterized=True)
    elif style == 'contours':
        im = ax.contourf(grid['x'], grid['y'], np.ma.masked_invalid(v), levels=levels,
                         cmap=cm, norm=norm, corner_mask=False, extend='both')
    else:
        raise ValueError(f'Unknown map style: {style}')
    # A scalar mappable keeps continuous comparison bars genuinely continuous.
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cm) if continuous else im
    cb = fig.colorbar(mappable, cax=cax, orientation='horizontal', ticks=ticks)
    if log:
        cb.set_ticklabels([rf'$10^{{{int(round(np.log10(x)))}}}$' for x in ticks])
    else:
        cb.set_ticklabels([f'{0. if abs(x)<1e-10 else x:g}' for x in ticks])
    cb.ax.xaxis.set_ticks_position('top')
    cb.ax.xaxis.set_label_position('top')
    cb.set_label(label)
    cax.xaxis.get_offset_text().set_visible(False)
    return im


def n_xy_figure(values, ratio, grid, r0, title, refinement=4, n_limits=None):
    """The n_x_y layout: slab-mean n (left) and n/n_axi (right), ensemble medians of per-member maps.
    `ratio` None leaves the right axes empty for the caller; returns (fig, axs, caxs)."""
    fig, axs, caxs = _axes(2)
    _map(axs[0], caxs[0], fig, np.median(values, axis=0), grid, '$n$ (arbitrary units)', limits=n_limits, log=True,
         color_refinement=refinement)
    _decorate(axs[0], grid, r0, title)
    if ratio is not None:
        _map(axs[1], caxs[1], fig, np.median(ratio, axis=0), grid, r'$n/n_{\rm axi}$', 'coolwarm', (.5, 1.5),
             boundaries=ratio_boundaries(), color_refinement=refinement)
        _decorate(axs[1], grid, r0, title)
    return fig, axs, caxs


def reference_density(grid, r0, z_sun=utils.DEFAULT_Z_SUN, name='MWPotential2014', model=None):
    """Fixed reference with exactly the fitted map's slice/slab and survey support.

    A given `model` (Phi of the fit's own Sun-centred position) is used as it is; a named MW
    model is centred on the Galactic plane, so the Sun's height z_sun is added for it.
    """
    q = grid['q'][grid['support']].copy()
    if model is None:
        from deeppot.milkyway.reference_potentials import MWReferencePotential
        model = MWReferencePotential(name, r0=r0)
        q[:, 2] += z_sun
    values = np.full(len(grid['q']), np.nan)
    values[grid['support']] = utils.get_phi_values(
        model, q, disable_tqdm=True, batch_size=8192, convert_rho_to_msunpc3=True)[2]
    return project(values, grid)


def density_contours(member_maps, grid, reference, r0, title, reference_name='MWPotential2014',
                     axes=None):
    """Shared paper style: logarithmic bands, black fitted and dashed white reference contours.

    Bands, levels and units follow the grid kind (`CONTOUR_STYLES`): rho in 0.01 solar masses per cubic
    parsec on R-z and x-y grids, the column density Sigma(<|z|) in solar masses per square parsec on an
    R-|z| grid. Contours never bridge a masked grid vertex (corner_mask=False).
    """
    style = CONTOUR_STYLES[grid['kind']]
    levels, major = style['levels'], style['major']
    minor = np.concatenate([np.geomspace(a, b, 5)[1:-1] for a, b in zip(major[:-1], major[1:])])
    rho = np.ma.masked_invalid(np.median(member_maps, axis=0)/style['unit'])
    ref = np.ma.masked_where(np.ma.getmaskarray(rho), reference/style['unit'])
    if axes is None:
        fig, (ax,), (cax,) = _axes(contour=True)
    else:
        fig, ax, cax = axes
    # Out-of-range values take the end colours (the extend arrows), never a flag colour.
    cmap = plt.get_cmap('viridis').resampled(len(levels)-1)
    cf = ax.contourf(grid['x'], grid['y'], rho, levels=levels, cmap=cmap,
                    norm=colors.BoundaryNorm(levels, cmap.N), corner_mask=False, extend='both')
    ax.contour(grid['x'], grid['y'], rho, levels=minor, colors='black',
               linewidths=.3, corner_mask=False)
    cs = ax.contour(grid['x'], grid['y'], rho, levels=major, colors='black',
                    linewidths=.8, corner_mask=False)
    ax.clabel(cs, fontsize=7, fmt='%.1f')
    cr = ax.contour(grid['x'], grid['y'], ref, levels=major, colors='white',
                    linewidths=1., linestyles='dashed', corner_mask=False)
    ax.clabel(cr, fontsize=8, fmt='%.1f', colors='white')
    cb = fig.colorbar(cf, cax=cax, orientation='horizontal', ticks=style['ticks'])
    if style['ticklabels']:
        cb.set_ticklabels(style['ticklabels'])
    cax.xaxis.set_ticks_position('top')
    cax.xaxis.set_label_position('top')
    cb.set_label(style['label'])
    _decorate(ax, grid, r0, title+'\nWhite dashed: '+reference_name)
    return fig


def plot_suite(models, attrs, valid, origin, output, settings=None, normalization=None,
               theta=None, evaluation_cache=None, physical=True, reference_models=None):
    """Selected paper figures: paired references/slabs and compact two-panel n maps.

    The density contours are drawn once per reference: the named MW models of
    `settings['references']`, and each of `reference_models` ({name: Phi(q)}, e.g. a mock's
    true potential). With reference models, no MW model is drawn unless named.
    """
    if not physical:
        raise ValueError('Paper projections require physical kpc / 100 km/s input units')
    settings = settings or {}
    # The former ratio-only group now selects the combined density/ratio figure.
    groups = set(settings.get('plots', GROUPS))
    if 'n_over_axisymmetric_x_y' in groups:
        groups.discard('n_over_axisymmetric_x_y')
        groups.add('n_x_y')
    if 'rho_over_axisymmetric_x_y' in groups:
        groups.discard('rho_over_axisymmetric_x_y')
        groups.add('rho_x_y')
    if groups-set(GROUPS):
        raise ValueError(f'Unknown paper plots: {groups-set(GROUPS)}')
    reference_models = dict(reference_models or {})
    references = list(dict.fromkeys(settings.get('references', [] if reference_models else REFERENCES)))
    if set(references)-set(REFERENCES):
        raise ValueError(f'References must be selected from {list(REFERENCES)}')
    if not references and not reference_models:
        raise ValueError('The density contours need at least one reference')
    references = ([(name, REFERENCES[name], None) for name in references] +
                  [(name, name, model) for name, model in reference_models.items()])
    heights = settings.get('rho_xy_half_heights',
        [settings['rho_xy_half_height']] if 'rho_xy_half_height' in settings else [.5, .2, .05])
    heights = list(dict.fromkeys(map(float, heights)))
    if not heights or any(not 0 <= h < attrs['r_out'] for h in heights):
        raise ValueError('rho_xy_half_heights must contain values in [0, r_out)')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    radius, r0 = float(attrs['r_out']), float(origin[0])
    z_sun = float(settings.get('z_sun', -origin[2] or settings.get('reference_z_sun', utils.DEFAULT_Z_SUN)))
    factors = None
    gauge = f"inner-{1000*(normalization or {}).get('radius', .2):.0f}-pc"   # the n_normalization sphere
    if any(k.startswith('n_') for k in groups):
        factors, _ = utils.tracer_reference(models, valid, normalization, theta, evaluation_cache)
    records = []

    def save(fig, name, note):
        fig.savefig(output/(name+'.png'), dpi=200)
        plt.close(fig)
        records.append(dict(file=name+'.png', definition=note, z_sun_kpc=z_sun))
        print('Saved clearpotential_projections/'+name+'.png', flush=True)

    def reference_maps(grid):
        return {suffix: reference_density(grid, r0, z_sun, name, model)
                for name, suffix, model in references}

    def contours(values, grid, stem, description, refs=None):
        ratio = (axisymmetric_ratio(values, grid, r0, radius, int(settings.get('radial_bins',64)))
                 if grid['kind'] == 'x_y' else None)
        refs = refs or reference_maps(grid)
        for name, suffix, model in references:
            ref = refs[suffix]
            axes = None
            if ratio is not None:
                fig, axs, caxs = _axes(2)
                axes = (fig, axs[0], caxs[0])
                _map(axs[1], caxs[1], fig, np.median(ratio, axis=0), grid,
                     r'$\rho/\rho_{\rm axi}$', 'coolwarm', (.5, 1.5), boundaries=ratio_boundaries())
                _decorate(axs[1], grid, r0, description)
            fig = density_contours(values, grid, ref, r0, description, name, axes=axes)
            save(fig, stem+'_contours_'+suffix,
                 description+' per member, then median; matched '+name+' contours'+
                 ('; right: per-member rho/rho_axi' if ratio is not None else ''))

    rho_rz = groups & {'rho_R_z', 'sigma_R_absz'}
    if rho_rz or 'acc_R_z' in groups:
        grid = projection_grid('R_z', radius, r0, int(settings.get('rz_bins', 128)),
            int(settings.get('azimuth_nodes', 24)), valid, z_sun=z_sun)
        quantities = ['rho'] if rho_rz else []
        if 'acc_R_z' in groups:
            quantities += ['a_R', 'a_phi', 'a_z']
        fields = evaluate(models, grid, quantities, origin, factors, theta)
        if rho_rz:
            rho_bins = int(settings.get('rho_rz_bins', settings.get('rz_bins', 128)))
            if rho_bins != grid['x'].shape[0]:
                rho_grid = projection_grid('R_z', radius, r0, rho_bins,
                    int(settings.get('azimuth_nodes', 24)), valid, z_sun=z_sun)
                rho_values = evaluate(models, rho_grid, ['rho'], origin, None, theta)['rho']
            else:
                rho_grid, rho_values = grid, fields['rho']
            refs = reference_maps(rho_grid)
        if 'rho_R_z' in groups:
            contours(rho_values, rho_grid, 'rho_R_z', 'Azimuthal projection', refs)
        if 'sigma_R_absz' in groups:
            sigma, sigma_grid = column_density(rho_values, rho_grid)
            description = r'Column $\Sigma(<|z|)=\int_{-|z|}^{|z|}\bar\rho\,dz$'
            for name, suffix, model in references:
                ref = column_density(refs[suffix], rho_grid)[0]
                fig, axs, caxs = _axes(2)
                density_contours(sigma, sigma_grid, ref, r0, description, name, axes=(fig, axs[0], caxs[0]))
                _map(axs[1], caxs[1], fig, np.median(sigma, axis=0)/ref, sigma_grid,
                     r'$\Sigma/\Sigma_{\rm ref}$', 'coolwarm', boundaries=COLUMN_RATIO_BOUNDARIES)
                _decorate(axs[1], sigma_grid, r0, 'Ratio to '+name)
                save(fig, 'sigma_R_absz_contours_'+suffix,
                     'Sigma(R,<|z|) (M_sun/pc^2): the azimuthal-mean rho of rho_R_z integrated from -|z| to |z| about '
                     'the Galactic plane, per member, then median; blank beyond the first unsupported pixel; matched '
                     +name+' contours; right: median Sigma / reference Sigma')
        if 'acc_R_z' in groups:
            fig, axs, caxs = _axes(3)
            for ax, cax, key, label, cmap, limits in zip(axs, caxs, ('a_R','a_phi','a_z'),
                    ('$a_R$', r'$a_\phi$', '$a_z$'), ACC_CMAPS, ACC_LIMITS):
                _map(ax, cax, fig, np.median(fields[key], axis=0), grid, label+' (mm/s/yr)', cmap, limits,
                     boundaries=acceleration_boundaries(key, 'R_z'))
                _decorate(ax, grid, r0, 'Azimuthal projection')
            save(fig, 'accelerations_R_z', 'a_R, a_phi, a_z; per-member azimuthal means, then ensemble median')

    if 'n_R_z' in groups:
        bins = int(settings.get('n_rz_bins', settings.get('rz_bins', 128)))
        nodes = int(settings.get('azimuth_nodes', 24))
        grid = projection_grid('R_z', radius, r0, bins, nodes, valid, z_sun=z_sun)
        fields = evaluate(models, grid, ['n'], origin, factors, theta, north_south=(z_sun == 0.))
        if z_sun:
            shared = projection_grid('R_z', radius, r0, bins, nodes, valid, z_sun=z_sun, matched_azimuth=True)
            paired = evaluate(models, north_south_grid(shared), ['n'], origin, factors, theta)
            fields['n_north_south_ratio'] = north_south_ratio(paired['n'])
        fig, axs, caxs = _axes(2)
        _map(axs[0], caxs[0], fig, np.median(fields['n'], axis=0), grid, '$n$ (arbitrary units)', log=True)
        _decorate(axs[0], grid, r0, 'Azimuthal projection')
        _map(axs[1], caxs[1], fig, np.median(fields['n_north_south_ratio'], axis=0), grid,
             r'$2n(R,z)/[n(R,z)+n(R,-z)]$', 'coolwarm', (.5, 1.5), boundaries=ratio_boundaries())
        _decorate(axs[1], grid, r0, 'North-south ratio about the Galactic plane')
        save(fig, 'n_R_z', 'Left: azimuthal mean n; right: n/mean(n(z),n(-z)) with shared north-south '
             'azimuthal support about the Galactic plane at z=0. Each ratio is computed per member before '
             f'taking the ensemble median. n retains {gauge} normalization in arbitrary units.')

    if 'acc_x_y' in groups:
        grid = projection_grid('x_y', radius, r0, int(settings.get('xy_bins', 128)),
                               int(settings.get('slab_nodes', 16)), valid, .05, z_sun=z_sun)
        fields = evaluate(models, grid, ['a_R', 'a_phi', 'a_z'], origin, None, theta)
        fig, axs, caxs = _axes(3)
        for ax, cax, key, label, cmap, limits in zip(axs, caxs, ('a_R','a_phi','a_z'),
                ('$a_R$', r'$a_\phi$', '$a_z$'), ACC_CMAPS, ACC_LIMITS):
            _map(ax, cax, fig, np.median(fields[key], axis=0), grid, label+' (mm/s/yr)', cmap, limits,
                 boundaries=acceleration_boundaries(key, 'x_y'))
            _decorate(ax, grid, r0, 'Slab projection: |z| < 0.05 kpc')
        save(fig, 'accelerations_x_y_zmax_0p05kpc',
             'a_R, a_phi, a_z; per-member signed slab means |z|<0.05 kpc, then ensemble median')

    if 'n_x_y' in groups:
        grid = projection_grid('x_y', radius, r0, int(settings.get('xy_bins', 128)),
            int(settings.get('slab_nodes', 16)), valid, .1, z_sun=z_sun)
        values = evaluate(models, grid, ['n'], origin, factors, theta)['n']
        ratio = axisymmetric_ratio(values, grid, r0, radius, int(settings.get('radial_bins',64)))
        fig, _, _ = n_xy_figure(values, ratio, grid, r0, 'Slab projection: |z| < 0.1 kpc',
                                settings.get('n_xy_color_refinement', 4))
        save(fig, 'n_x_y', 'Left: slab mean n; right: n/n_axi in the same |z|<0.1 kpc slab. '
             f'Per-member means/ratios before ensemble median; n retains {gauge} normalization.')

    rho_heights = heights if 'rho_x_y' in groups else []
    for height in rho_heights:
        grid = projection_grid('x_y', radius, r0, int(settings.get('xy_bins', 128)),
            int(settings.get('slab_nodes', 16)), valid, height, z_sun=z_sun)
        values = evaluate(models, grid, ['rho'], origin, factors, theta)['rho']
        if 'rho_x_y' in groups and height in heights:
            description = 'Slice: z = 0 kpc' if height == 0 else f'Slab mean: |z| < {height:g} kpc'
            z_suffix = f'{height:g}'.replace('.', 'p')
            contours(values, grid, 'rho_x_y_zmax_'+z_suffix+'kpc', description)
    if settings.get('galactic_context'):
        from deeppot.milkyway.galactic_context import plot_context
        records += plot_context(attrs, valid, origin, output, settings['galactic_context'], settings, heights, z_sun)
    return records
