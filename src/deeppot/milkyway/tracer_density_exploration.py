"""Three-dimensional views of fitted tracer density and potential-derived fields.

Heights are measured from the Galactic plane. All reductions, apart from the
isosurfaces of the median field itself, are calculated within each normalized
member before taking the ensemble median.
"""
import io
from itertools import permutations
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, ticker
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import cumulative_trapezoid

from deeppot import utils
from deeppot.milkyway import clearpotential_projections as P, galactic_context as G


@eqx.filter_jit
def density_batch(selection, q, theta):
    # n is proportional to the reciprocal of the selection correction.
    log_selection = jax.vmap(selection)(q) if theta is None else jax.vmap(selection, (0, None))(q, theta)
    return jnp.exp(-log_selection)


def sample_density(models, factors, valid, xyz, z_sun, theta):
    """Evaluate only supported heliocentric coordinates, without computing gradients."""
    shape = xyz.shape[:-1]
    q = xyz.reshape(-1, 3).astype('f4', copy=True)
    q[:, 2] -= z_sun
    supported = valid(q)
    points = q[supported]
    values = np.full((len(models), len(q)), np.nan, dtype='f4')
    theta = None if theta is None else jnp.asarray(theta, dtype=jnp.float32)
    for i, (model, factor) in enumerate(zip(models, factors)):
        if not len(points):
            break
        member = np.concatenate([
            np.asarray(density_batch(model.log_selection_function_model, points[j:j+8192], theta))
            for j in range(0, len(points), 8192)
        ])/factor
        values[i, supported] = np.where(np.isfinite(member) & (member > 0), member, np.nan)
    return values.reshape(len(models), *shape)


def cartesian_grid(radius, z_sun, xy_bins, preview):
    xy = np.linspace(-radius, radius, xy_bins)
    heights = np.array([.25, .5, 1., 2., 4., 5.75])
    heights = heights[heights < radius-abs(z_sun)]
    # Resolve the plane and isosurface crossings, with coarser spacing in the tails.
    positive = np.r_[np.arange(0., 1., .05 if preview else .025),
                     np.arange(1., 3., .1 if preview else .05),
                     np.arange(3., radius+abs(z_sun), .2 if preview else .1)]
    positive = np.unique(np.round(np.r_[positive[positive < radius+abs(z_sun)], heights], 6))
    z = np.unique(np.r_[-positive, positive, z_sun-radius, z_sun+radius])
    z = z[(z >= z_sun-radius) & (z <= z_sun+radius)]
    return (xy, xy, z), heights


def grid_density(models, factors, valid, radius, z_sun, theta, xy_bins, preview):
    coords, heights = cartesian_grid(radius, z_sun, xy_bins, preview)
    xy, _, z = coords
    xyz = np.stack(np.meshgrid(xy, xy, z, indexing='ij'), axis=-1)
    print(f'Evaluating n on {len(xy)} × {len(xy)} × {len(z)} Cartesian nodes', flush=True)
    return coords, sample_density(models, factors, valid, xyz, z_sun, theta), heights


def vertical_moments(n, z, heights):
    """Integrals over complete [-H,H] columns (trapezoids on the actual z grid)."""
    use = (z >= -heights[-1]) & (z <= heights[-1])
    zz, n = z[use], n[..., use]
    zero = np.searchsorted(zz, 0.)
    idx = np.searchsorted(zz[zero:], heights)

    def integrate(profile):
        north = cumulative_trapezoid(profile[..., zero:], zz[zero:], axis=-1, initial=0.)
        south = cumulative_trapezoid(profile[..., :zero+1][..., ::-1], -zz[:zero+1][::-1],
                                    axis=-1, initial=0.)
        return north[..., idx] + south[..., idx]

    column = integrate(n)
    mean = integrate(zz*n)/column
    rms_width = np.sqrt(np.maximum(integrate(zz**2*n)/column - mean**2, 0.))
    return column, mean, rms_width


def iso_crossings(n, z, fraction=None, level=.3):
    """Nearest upper/lower threshold crossing around the near-plane peak.

    Outward scans stop at the first missing node. The same support rule holds
    for the fixed normalized density and for a fraction of each column's peak.
    """
    peak_window = (np.abs(z) <= 1.)
    peak = np.where(peak_window & np.isfinite(n), n, -np.inf).argmax(axis=-1)
    peak_valid = np.all(np.isfinite(n[..., peak_window]), axis=-1)
    peak_valid &= (np.abs(z[peak]) < 1.)
    peak_n = np.take_along_axis(n, peak[..., None], axis=-1)[..., 0]
    threshold = peak_n*fraction if fraction is not None else np.full_like(peak_n, level)
    eligible = peak_valid & (peak_n > threshold)
    index = np.arange(len(z))

    def crossing(direction):
        profile = n if direction == 1 else n[..., ::-1]
        zz = z if direction == 1 else z[::-1]
        center = peak if direction == 1 else len(z)-1-peak
        stop = np.argmax((index > center[..., None]) &
                         (~np.isfinite(profile) | (profile <= threshold[..., None])), axis=-1)
        after = np.take_along_axis(profile, stop[..., None], axis=-1)[..., 0]
        before = np.take_along_axis(profile, np.maximum(stop-1, 0)[..., None], axis=-1)[..., 0]
        good = eligible & (stop > center) & np.isfinite(after) & (before > after)
        weight = np.divide(before-threshold, before-after, out=np.zeros_like(after), where=good)
        return np.where(good, zz[stop-1] + weight*(zz[stop]-zz[stop-1]), np.nan)

    lower, upper = crossing(-1), crossing(1)
    paired = np.isfinite(lower) & np.isfinite(upper)
    return tuple(np.where(paired, a, np.nan) for a in (lower, upper, .5*(upper+lower), upper-lower))


def heliocentric_xy(r, phi, origin):
    """Heliocentric x, y of Galactocentric R and phi, the right-handed azimuth about the GC (+z to the NGP).

    origin is the GC in heliocentric coordinates, so the Sun is at phi = sun_azimuth(origin), pi when origin[1] = 0.
    The Galaxy rotates towards decreasing phi."""
    return origin[0] + r*np.cos(phi), origin[1] + r*np.sin(phi)


def sun_azimuth(origin):
    """The Sun's right-handed Galactocentric azimuth, in [0, 2 pi)."""
    return np.arctan2(-origin[1], -origin[0]) % (2*np.pi)


def unrolled_slabs(models, factors, valid, origin, radius, theta, preview):
    r0 = np.hypot(*origin[:2])
    if radius >= r0:
        raise ValueError('The unrolled survey projection requires the Galactic centre outside the survey sphere')
    z_sun = -origin[2]
    bins = (64, 40) if preview else (192, 128)
    phi_max = np.arcsin(radius/r0)
    pe = sun_azimuth(origin) + np.linspace(-phi_max, phi_max, bins[0]+1)
    re = np.linspace(np.log((r0-radius)/r0), np.log((r0+radius)/r0), bins[1]+1)
    p, log_r = np.meshgrid((pe[:-1]+pe[1:])/2, (re[:-1]+re[1:])/2)
    r = r0*np.exp(log_r)
    x, y = heliocentric_xy(r, p, origin)
    ze = np.r_[-3., -2., -1.25, -.75, -.375, -.125, .125, .375, .75, 1.25, 2., 3.]
    ze = ze[np.abs(ze)+abs(z_sun) < radius]
    t, w = np.polynomial.legendre.leggauss(4 if preview else 8)
    print(f'Evaluating n in {len(ze)-1} unrolled slabs', flush=True)
    density, contrast = [], []
    for lo, hi in zip(ze[:-1], ze[1:]):
        # A mask boundary can cross the slab between quadrature nodes. Probe it
        # independently at the vertical resolution of the near-plane cube.
        probe = np.linspace(lo, hi, int(np.ceil((hi-lo)/.025))+1)
        pz, px, py = np.broadcast_arrays(probe-z_sun, x[..., None], y[..., None])
        covered = valid(np.stack((px, py, pz), axis=-1).reshape(-1, 3)).reshape(pz.shape).all(axis=-1)
        zs = (hi+lo)/2 + (hi-lo)/2*t
        zz, xx, yy = np.broadcast_arrays(zs, x[covered, None], y[covered, None])
        values = sample_density(models, factors, valid, np.stack((xx, yy, zz), axis=-1), z_sun, theta)
        slab = np.full((len(models), *x.shape), np.nan)
        slab[:, covered] = (values @ w)/2
        # φ bins have equal angular width, and each row is at fixed R. Require
        # at least ~2 degrees of support for its azimuthal reference.
        count = np.isfinite(slab).sum(axis=-1, keepdims=True)
        enough = count*(pe[1]-pe[0]) >= np.deg2rad(2)
        ref = np.divide(np.nansum(slab, axis=-1, keepdims=True), count,
                        out=np.full_like(count, np.nan, dtype=float), where=enough)
        density.append(np.median(slab, axis=0))
        contrast.append(np.median(slab/ref, axis=0))
    return (pe, re, ze), np.asarray(density), np.asarray(contrast)


def mesh_triangles(n, coordinates, level):
    """Piecewise-linear isosurface on the six tetrahedra of each valid voxel."""
    corners = np.array(list(np.ndindex(2, 2, 2)))
    shape = np.array(n.shape)-1
    values = np.stack([n[i:i+shape[0], j:j+shape[1], k:k+shape[2]] for i, j, k in corners], axis=-1)
    cells = np.argwhere(np.isfinite(values).all(axis=-1) &
                        (values.min(axis=-1) <= level) & (values.max(axis=-1) > level))
    value = values[tuple(cells.T)]
    verts = cells[:, None, :] + corners
    points = np.stack([c[verts[..., i]] for i, c in enumerate(coordinates)], axis=-1)
    triangles = []
    for a, b, _ in permutations((1, 2, 4)):
        tet = [0, a, a+b, 7]
        above = value[:, tet] > level
        code = above @ np.array([1, 2, 4, 8])
        for state in range(1, 15):
            selected = code == state
            if not np.any(selected):
                continue
            inside = np.flatnonzero(state & (1 << np.arange(4)))
            outside = np.flatnonzero(~(state >> np.arange(4)) & 1)
            if len(inside) == 3:
                inside, outside = outside, inside
            v = value[selected][:, tet]
            p = points[selected][:, tet]
            def edge(i, j):
                weight = (level-v[:, i])/(v[:, j]-v[:, i])
                return p[:, i] + weight[:, None]*(p[:, j]-p[:, i])
            i = inside[0]
            if len(inside) == 1:
                triangles.append(np.stack([edge(i, j) for j in outside], axis=1))
            else:
                k, (j, l) = inside[1], outside
                p0, p1, p2, p3 = edge(i, j), edge(i, l), edge(k, l), edge(k, j)
                triangles.extend([np.stack((p0, p1, p2), axis=1), np.stack((p0, p2, p3), axis=1)])
    return np.concatenate(triangles) if triangles else np.empty((0, 3, 3))


_BLANK = '#ecedf0'
_COLUMN_LABEL = r'$\Sigma_n(H)$ ($n_{\rm ref}$ kpc)'


def _limits(values, symmetric=False):
    a = values[np.isfinite(values)]
    if symmetric:
        bound = np.percentile(np.abs(a), 99) if a.size else 1.
        bound = max(float(bound), 1e-4)
        return -bound, bound
    a = a[a > 0]
    lo, hi = np.percentile(a, [1, 99]) if a.size else (.01, 1.)
    return float(lo), float(max(lo*1.01, hi))


def _xy_panel(ax, xy, values, cmap, norm, title, contours=False):
    ax.set_facecolor(_BLANK)
    mesh = ax.pcolormesh(xy, xy, values.T, shading='nearest', cmap=cmap, norm=norm)
    if contours and np.isfinite(values).any():
        levels = ticker.MaxNLocator(7).tick_values(norm.vmin, norm.vmax)
        ax.contour(xy, xy, values.T, levels=levels[1:-1], colors='#263140', linewidths=.38, alpha=.42)
    ax.scatter(0, 0, marker='*', s=32, facecolor='white', edgecolor='#1c2531', linewidth=.65, zorder=5)
    ax.set(aspect='equal', xlim=xy[[0, -1]], ylim=xy[[0, -1]], title=title)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5, integer=True))
    ax.label_outer()
    return mesh


def _xy_labels(fig, title, caption):
    fig.suptitle(title, fontweight='semibold')
    fig.supxlabel('Heliocentric x toward the Galactic centre (kpc)  ·  ★ Sun', y=.048)
    fig.supylabel('Heliocentric y along rotation (kpc)')
    fig.text(.5, .016, caption, ha='center', color='#4c5664', fontsize=9)
    fig.get_layout_engine().set(rect=(0., .086, 1., .904))


def aperture_figure(xy, fields, heights, title, label, signed=False):
    panels = min(3, len(heights))
    rows = -(-len(heights)//panels)
    fig, axs = plt.subplots(rows, panels, figsize=(3.15*panels+1, 3.05*rows+.8),
                            squeeze=False, layout='constrained', sharex=True, sharey=True)
    lo, hi = _limits(fields, symmetric=signed)
    norm = colors.Normalize(lo, hi) if signed else colors.LogNorm(lo, hi)
    for ax, values, h in zip(axs.flat, np.moveaxis(fields, -1, 0), heights):
        image = _xy_panel(ax, xy, values, 'RdBu_r' if signed else 'viridis', norm, f'−{h:g} < z < +{h:g} kpc')
    for ax in axs.flat[len(heights):]:
        ax.set_visible(False)
    fig.colorbar(image, ax=axs.ravel().tolist(), shrink=.79, pad=.025, extend='both', label=label)
    _xy_labels(fig, title, 'Each aperture is centred on the Galactic plane. Grey marks incomplete columns.')
    return fig, [lo, hi]


def topography_figure(xy, fields, title, caption):
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 4.65), layout='constrained', sharex=True, sharey=True)
    bounds = _limits(fields[:2], symmetric=True)
    centre_limits = _limits(1000.*fields[2], symmetric=True)
    width_limits = _limits(fields[3])
    labels = (r'Lower crossing $z_-$', r'Upper crossing $z_+$',
              r'Centre $z_{\rm iso}=(z_+ + z_-)/2$', r'Thickness $h=z_+ - z_-$')
    lower, upper, centre, width = fields
    for i, (ax, values, name, limits) in enumerate(zip(
            axs, (lower, upper, centre*1000., width), labels, (bounds, bounds, centre_limits, width_limits))):
        im = _xy_panel(ax, xy, values, 'RdBu_r' if i < 3 else 'magma',
                       colors.Normalize(*limits), name, contours=True)
        if i > 0:
            clabel = ['Crossing height (kpc)', 'Midpoint height (pc)', 'Thickness (kpc)'][i-1]
            cb = fig.colorbar(im, ax=axs[:2] if i == 1 else ax, location='bottom', shrink=.9,
                             pad=.09, extend='both', label=clabel)
            cb.locator = ticker.MaxNLocator(5)
            cb.update_ticks()
    _xy_labels(fig, title, caption)
    return fig, dict(crossing_kpc=bounds, midpoint_pc=centre_limits, thickness_kpc=width_limits)


def vertical_density_style(values):
    """Shared logarithmic colors and three contours per density decade."""
    positive = values[np.isfinite(values) & (values > 0)]
    if not positive.size:
        raise ValueError('No supported positive tracer density in the vertical sections')
    lo, hi = np.percentile(positive, [.2, 99.8])
    log_lo, log_hi = int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi)))
    decades = 10.**np.arange(log_lo, max(log_lo+1, log_hi)+1)
    levels = (decades[:, None]*[1., 2., 5.]).ravel()
    levels = levels[(levels >= decades[0]) & (levels <= decades[-1]) &
                    (levels > positive.min()) & (levels < positive.max())]
    return colors.LogNorm(decades[0], decades[-1]), levels


def vertical_section_panel(ax, horizontal, z, field, norm, levels, cmap='viridis', mark_nonpositive=False):
    ax.set_facecolor(_BLANK)
    mesh = ax.pcolormesh(horizontal, z, field.T, shading='nearest', cmap=cmap, norm=norm)
    if mark_nonpositive:
        nonpositive = np.ma.masked_where(~(np.isfinite(field.T) & (field.T <= 0.)), np.ones_like(field.T))
        ax.pcolormesh(horizontal, z, nonpositive, shading='nearest', cmap=colors.ListedColormap(['#bd966e']))
    finite = field[np.isfinite(field)]
    visible = levels[(levels > finite.min()) & (levels < finite.max())] if finite.size else []
    if len(visible):
        if isinstance(norm, colors.LogNorm):
            major = np.isclose(np.log10(visible), np.rint(np.log10(visible)))
            ink = np.where(norm(visible) > .67, '#162334', '#f4f8ff')
        else:
            major = np.isclose(visible, 0.)
            rgb = plt.colormaps[cmap](norm(visible))[:, :3]
            ink = np.where(rgb @ [.2126, .7152, .0722] > .55, '#162334', '#f4f8ff')
        ax.contour(horizontal, z, field.T, levels=visible, colors=ink, linewidths=np.where(major, .78, .43),
                   corner_mask=False, alpha=.77)
    ax.axhline(0., color='#8592a4', ls='--', lw=.72)
    ax.set(aspect='equal', xlim=horizontal[[0, -1]], ylim=z[[0, -1]])
    return mesh


def section_offsets(y, radius):
    return [int(np.abs(y-y0).argmin()) for y0 in (-radius/2, 0., radius/2)]


def vertical_sections(values, x, y, z, z_sun):
    norm, levels = vertical_density_style(values)
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.1), sharex=True, sharey=True, layout='constrained')
    for ax, offset, field in zip(axs, y, values):
        im = vertical_section_panel(ax, x, z, field, norm, levels)
        ax.set_title(f'y = {offset:g} kpc')
        if abs(offset) < 1e-8:
            ax.scatter(0, z_sun, marker='*', s=32, facecolor='white', edgecolor='#1c2531', linewidth=.65)
    fig.colorbar(im, ax=list(axs), shrink=.8, extend='both', label=r'$n/n_{\rm ref}$')
    fig.suptitle('Vertical tracer-density sections', fontweight='semibold')
    fig.supxlabel('Heliocentric x toward the Galactic centre (kpc)')
    fig.supylabel('Height above Galactic plane (kpc)')
    return fig, dict(file='n_vertical_sections.png', y_kpc=y.tolist(),
                     definition='x-z sections of the median field at three heliocentric y coordinates. '
                                'Contours follow a 1–2–5 sequence in each decade. The dashed line marks z=0.',
                     limits=[float(norm.vmin), float(norm.vmax)], contour_levels=levels.tolist())


def rz_sweep_grid(origin, radius, preview, zmax=None):
    r0, z_sun = np.hypot(*origin[:2]), -origin[2]
    if radius >= r0:
        raise ValueError('The azimuth sweep requires the Galactic centre outside the survey sphere')
    phi_max = np.rad2deg(np.arcsin(radius/r0)) * .98
    phi_max = max(2.5*np.floor(phi_max/2.5), min(phi_max, 2.5))
    count = 9 if preview else 2*max(2, round(phi_max/2.5))+1
    phis = np.rad2deg(sun_azimuth(origin)) + np.linspace(-phi_max, phi_max, count)
    r = np.linspace(r0-radius, r0+radius, 81 if preview else 257)
    (_, _, z), _ = cartesian_grid(radius, z_sun, 3, preview)
    if zmax is not None:
        z = np.r_[-zmax, z[np.abs(z) < zmax], zmax]
    phi, rr, zz = np.meshgrid(np.deg2rad(phis), r, z, indexing='ij')
    xx, yy = heliocentric_xy(rr, phi, origin)
    return phis, r, z, np.stack((xx, yy, zz), axis=-1)


def save_rz_sweep(path, axes, fields, origin, norm, levels, title, label, cmap='viridis',
                  mark_nonpositive=False, zoom=False):
    from deeppot.projections import gif

    phis, r, z = axes
    r0, z_sun = np.hypot(*origin[:2]), -origin[2]
    frames = []
    for azimuth, field in zip(phis, fields):
        fig = plt.figure(figsize=(7.1, 6.35))
        ax = fig.add_axes([.12, .12, .73, .78])
        cax = fig.add_axes([.865, .22, .026, .57])
        image = vertical_section_panel(ax, r, z, field, norm, levels, cmap, mark_nonpositive)
        ax.set(xlabel='Galactocentric radius R (kpc)', ylabel='Height above Galactic plane (kpc)')
        ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
        if zoom:
            ax.set(aspect='auto', ylim=(z[0], z[-1]))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(6, symmetric=True))
        else:
            ax.set_ylim(z[0]-.05, z[-1]+.05)
            ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
        if np.isclose(azimuth, np.rad2deg(sun_azimuth(origin))):
            ax.scatter(r0, z_sun, marker='*', s=48, facecolor='white', edgecolor='#1c2531', linewidth=.7, zorder=5)
        ax.set_title(rf'Galactocentric azimuth $\phi = {azimuth:.4g}^\circ$', fontsize=12)
        fig.suptitle(title, fontsize=15, fontweight='semibold')
        bar = fig.colorbar(image, cax=cax, label=label, extend='both')
        bar.add_lines(levels, colors=['#627386']*len(levels), linewidths=[.5]*len(levels))
        caption = r'Right-handed $\phi$: Sun at 180$^\circ$, rotation towards lower $\phi$  ·  Grey outside fit mask'
        if mark_nonpositive:
            caption += r'  ·  Amber for $\rho\leq 0$'
        fig.text(.49, .027, caption, ha='center', color='#4c5664', fontsize=8)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=134)
        plt.close(fig)
        frames.append(buf.getvalue())

    gif(frames, path, ms=180)
    print(f'Saved {path.name}', flush=True)
    return dict(file=path.name, frames=len(frames), limits=[float(norm.vmin), float(norm.vmax)],
                contour_levels=levels.tolist())


def rz_sweep_metadata(phis, r, z):
    return dict(azimuths_deg=phis.tolist(), frame_azimuths_deg=phis.tolist(), frame_duration_ms=180,
                R_kpc=[float(r[0]), float(r[-1])], R_nodes=len(r), z_nodes_kpc=z.tolist())


def save_tracer_rz_sweep(axes, field, origin, output, reference=None, zoom=False):
    if reference is None:
        norm, levels = vertical_density_style(field)
    else:
        norm = colors.LogNorm(*reference['limits'])
        levels = np.asarray(reference['contour_levels'])
    record = save_rz_sweep(output/'n_R_z_azimuth_sweep.gif', axes, field, origin, norm, levels,
                           'Vertical tracer-density slice', r'$n/n_{\rm ref}$', zoom=zoom)
    return dict(record, quantity='n',
                definition='One fixed Galactocentric azimuth per frame, in increasing right-handed phi (Sun at 180 deg). '
                           'Density is evaluated directly at supported R,z nodes, normalized per member and combined '
                           'by the ensemble median.')


def draw_rz_sweep(models, factors, valid, origin, radius, theta, xy_bins, preview, output, redraw_cartesian=False):
    z_sun = -origin[2]
    phis, r, z, xyz = rz_sweep_grid(origin, radius, preview)
    print(f'Evaluating n in {len(phis)} fixed-azimuth R-z slices', flush=True)
    fields = np.median(sample_density(models, factors, valid, xyz, z_sun, theta), axis=0)
    record = save_tracer_rz_sweep((phis, r, z), fields, origin, output)
    records = [record]
    if redraw_cartesian:
        (x, y, _), _ = cartesian_grid(radius, z_sun, 39 if preview else xy_bins, preview)
        offsets = y[section_offsets(y, radius)]
        xyz = np.stack(np.meshgrid(x, offsets, z, indexing='ij'), axis=-1)
        med = np.median(sample_density(models, factors, valid, xyz, z_sun, theta), axis=0)
        fig, record = vertical_sections(np.moveaxis(med, 1, 0), x, offsets, z, z_sun)
        fig.savefig(output/record['file'], dpi=175)
        plt.close(fig)
        records.append(record)
        print(f"Saved {record['file']}", flush=True)
    return dict(rz_sweep_metadata(phis, r, z), files=records,
                limits=records[0]['limits'], contour_levels=records[0]['contour_levels'])


def sample_potential_slices(models, valid, origin, xyz):
    """Evaluate the fitted potential once per member for all four slice fields."""
    q = xyz.reshape(-1, 3).astype('f4', copy=True)
    q[:, 2] += origin[2]
    supported = valid(q)
    points = q[supported]
    samples = np.empty((len(models), len(points), 4), dtype='f4')
    for i, model in enumerate(models):
        _, acc, rho = utils.get_phi_values(model, points, batch_size=4096, disable_tqdm=True)
        cyl = utils.calc_coords(points, spherical_origin=origin, cylindrical_origin=origin, vector_field=acc)
        samples[i, :, 0] = rho.reshape(-1)
        samples[i, :, 1:] = np.stack((cyl['cylR'], cyl['cylphi'], cyl['cylz']), axis=-1)*P.ACC_UNIT
        print(f'Evaluated potential member {i+1}/{len(models)}', flush=True)
    fields = np.full((len(q), 4), np.nan, dtype='f4')
    fields[supported] = np.median(samples, axis=0)
    return fields.reshape(*xyz.shape[:-1], 4)


_ACC_SWEEP_UNIT = r'$\mathrm{mm\,s^{-1}\,yr^{-1}}$'
POTENTIAL_SWEEP_STYLES = {
    'rho': ('Mass density', r'$\rho$ ($\mathrm{M_\odot\,pc^{-3}}$)', 'viridis'),
    'a_R': ('Radial acceleration', rf'$a_R$ ({_ACC_SWEEP_UNIT})', P.ACC_CMAPS[0]),
    'a_phi': ('Azimuthal acceleration', rf'$a_\phi$ along $+\hat{{\phi}}$ ({_ACC_SWEEP_UNIT})', P.ACC_CMAPS[1]),
    'a_z': ('Vertical acceleration', rf'$a_z$ ({_ACC_SWEEP_UNIT})', P.ACC_CMAPS[2]),
}


def save_potential_rz_sweep(key, axes, field, origin, output, reference=None, zoom=False):
    title, label, cmap = POTENTIAL_SWEEP_STYLES[key]
    if key == 'rho':
        style = P.CONTOUR_STYLES['R_z']
        limits = style['unit']*style['levels'][[0, -1]] if reference is None else reference['limits']
        norm = colors.LogNorm(*limits)
        levels = style['unit']*style['levels'][::2] if reference is None else np.asarray(reference['contour_levels'])
        scale = 'log'
    else:
        if reference is None:
            lo, hi = P.ACC_LIMITS[('a_R', 'a_phi', 'a_z').index(key)]
            locator = ticker.MaxNLocator(8, symmetric=key != 'a_R')
            p_lo, p_hi = np.percentile(field[np.isfinite(field)], [.5, 99.5])
            lo, hi = locator.tick_values(min(lo, p_lo), max(hi, p_hi))[[0, -1]]
            levels = locator.tick_values(lo, hi)
        else:
            lo, hi = reference['limits']
            levels = np.asarray(reference['contour_levels'])
        if key == 'a_phi':
            # Keep weak azimuthal structure visible alongside the stronger
            # accelerations near the inner edge of the survey.
            norm = colors.AsinhNorm(linear_width=.25, vmin=lo, vmax=hi)
            levels = np.unique(np.r_[levels, -.5, -.25, .25, .5])
            scale = 'asinh, linear width 0.25 mm/s/yr'
        else:
            norm = colors.Normalize(lo, hi)
            scale = 'linear'
    record = save_rz_sweep(output/f'{key}_R_z_azimuth_sweep.gif', axes, field, origin, norm, levels,
                           title, label, cmap, mark_nonpositive=key == 'rho', zoom=zoom)
    return dict(record, quantity=key, label=label, scale=scale,
                definition='Direct R-z slices of the fitted potentials at fixed Galactocentric azimuth. '
                           'Each pixel is the ensemble median inside the fit mask.')


def draw_potential_rz_sweep(models, valid, origin, radius, preview, output):
    phis, r, z, xyz = rz_sweep_grid(origin, radius, preview)
    print(f'Evaluating density and acceleration in {len(phis)} fixed-azimuth R-z slices', flush=True)
    values = sample_potential_slices(models, valid, origin, xyz)
    records = [save_potential_rz_sweep(key, (phis, r, z), values[..., i], origin, output)
               for i, key in enumerate(POTENTIAL_SWEEP_STYLES)]
    return dict(rz_sweep_metadata(phis, r, z), files=records,
                acceleration_signs='a_R outward, a_phi along +phi-hat (right-handed, against rotation), a_z north')


def draw_zoomed_rz_sweeps(models, factors, valid, origin, radius, theta, preview, output, zmax, reference=None):
    phis, r, z, xyz = rz_sweep_grid(origin, radius, preview, zmax)
    axes = (phis, r, z)
    reference = {
        Path(entry['file']).name.removesuffix('_R_z_azimuth_sweep.gif'): entry
        for entry in (reference or {}).get('files', [])
        if entry['file'].startswith('density_3d/') and entry['file'].count('/') == 1
        and entry['file'].endswith('_R_z_azimuth_sweep.gif')
    }
    n = np.median(sample_density(models, factors, valid, xyz, -origin[2], theta), axis=0)
    records = [save_tracer_rz_sweep(axes, n, origin, output, reference.get('n'), zoom=True)]
    values = sample_potential_slices(models, valid, origin, xyz)
    records.extend(save_potential_rz_sweep(key, axes, values[..., i], origin, output, reference.get(key), zoom=True)
                   for i, key in enumerate(POTENTIAL_SWEEP_STYLES))
    return dict(rz_sweep_metadata(phis, r, z), files=records, z_limits_kpc=[-zmax, zmax],
                acceleration_signs='a_R outward, a_phi along +phi-hat (right-handed, against rotation), a_z north')


def _unrolled_panel(ax, edges, values, norm, cmap):
    pe, re = edges
    ax.set_facecolor(_BLANK)
    im = ax.pcolormesh(pe, re, values, cmap=cmap, norm=norm, shading='flat')
    ax.set(xlim=pe[[0, -1]], ylim=re[[0, -1]])
    ax.xaxis.set_major_locator(ticker.MultipleLocator(20))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(.5))
    ax.label_outer()
    return im


def unrolled_figures(edges, density, contrast, r0):
    pe, re, ze = edges
    pe, re = np.rad2deg(pe), re+np.log(r0)
    nl, nh = _limits(density)
    half_range = max(.15, _limits(contrast-1., symmetric=True)[1])
    ratio_lim = [1-half_range, 1+half_range]
    ratio_norm = colors.Normalize(*ratio_lim)
    x_label = r'Galactocentric azimuth $\phi$ (deg, right-handed; Sun at 180$^\circ$, rotation towards decreasing $\phi$)'
    sun = (pe[0]+pe[-1])/2
    y_label = r'$\ln(R/\mathrm{kpc})$'
    for values, norm, cmap, name, title, label in [
        (density, colors.LogNorm(nl, nh), 'viridis', 'n_lnR_phi_slabs.png',
         'Tracer density in Galactic-height slabs', r'$\langle n\rangle_z/n_{\rm ref}$'),
        (contrast, ratio_norm, 'RdBu_r', 'n_over_axi_lnR_phi_slabs.png',
         'Azimuthal density structure in Galactic-height slabs', r'$\langle n\rangle_z/\langle n\rangle_{z,\,\phi}$'),
    ]:
        cols = min(4, len(density))
        rows = -(-len(density)//cols)
        fig, axs = plt.subplots(rows, cols, figsize=(3.2*cols+.7, 2.45*rows+.55),
                                sharex=True, sharey=True, squeeze=False, layout='constrained')
        for ax, field, lo, hi in zip(axs.flat, values, ze[:-1], ze[1:]):
            mesh = _unrolled_panel(ax, (pe, re), field, norm, cmap)
            ax.set_title(f'{lo:+g} < z < {hi:+g} kpc', fontsize=10)
            if lo < 0 < hi:
                ax.scatter(sun, np.log(r0), marker='*', s=27, c='white', edgecolors='#1c2531', linewidths=.6)
        for ax in axs.flat[len(density):]:
            ax.set_visible(False)
        for i, ax in enumerate(axs.flat[:len(density)]):
            if i+cols >= len(density):
                ax.tick_params(labelbottom=True)
        fig.colorbar(mesh, ax=list(axs.flat[:len(density)]), shrink=.8, extend='both', label=label)
        fig.suptitle(title, fontweight='semibold')
        fig.supxlabel(x_label)
        fig.supylabel(y_label)
        yield fig, name, [norm.vmin, norm.vmax]

    midplane = (ze[:-1] < 0) & (ze[1:] > 0)
    if not midplane.any():
        return
    values = contrast[np.flatnonzero(midplane)[0]]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), sharex=True, sharey=True, layout='constrained')
    for ax, title in zip(axes, ('Azimuthal contrast', 'Reid (2019) spiral loci')):
        mesh = _unrolled_panel(ax, (pe, re), values, ratio_norm, 'RdBu_r')
        ax.set_title(title)
        ax.scatter(sun, np.log(r0), marker='*', s=38, c='white', edgecolors='#1c2531', linewidths=.7, zorder=4)
    sun_radius, arms = G.ARMS['2019']
    handles = []
    for row in arms:
        phi = np.linspace(pe[0], pe[-1], 1000)
        beta = sun - phi                                   # Reid's azimuth, from the Sun towards rotation
        x, y = G.spiral_xy(beta, row, sun_radius)
        ln_r = np.log(np.hypot(sun_radius-x, y))
        ir = np.searchsorted(re, ln_r) - 1
        ip = np.clip(np.searchsorted(pe, phi)-1, 0, len(pe)-2)
        support = (ir >= 0) & (ir < len(re)-1) & np.isfinite(values[np.clip(ir, 0, len(re)-2), ip])
        measured = (beta >= row[1]) & (beta <= row[2])
        if not support.any():
            continue
        color = G.ARM_COLORS[row[0]]
        for known, style in [(measured, '-'), (~measured, '--')]:
            axes[1].plot(phi, np.where(support & known, ln_r, np.nan), style, lw=1.5, color=color)
        handles.append(plt.Line2D([], [], color=color, label=row[0]))
    axes[1].legend(handles=handles, loc='upper left', ncol=2, fontsize=7, framealpha=.93)
    axes[1].text(.98, .04, 'Dashed: outside maser azimuths', transform=axes[1].transAxes,
                 ha='right', color='#36404d', fontsize=8, bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    fig.colorbar(mesh, ax=axes, shrink=.82, extend='both', label=r'$\langle n\rangle_z/\langle n\rangle_{z,\,\phi}$')
    fig.suptitle(r'Midplane azimuthal contrast  ·  $|z|<0.125$ kpc', fontweight='semibold')
    fig.supxlabel(x_label)
    fig.supylabel(y_label)
    yield fig, 'n_over_axi_lnR_phi_arms_Reid2019.png', ratio_lim


def _draw_surfaces(ax, meshes, shades, radius, z_sun, z_view, elevation, azimuth, z_label=True):
    triangles = np.concatenate(meshes)
    face_colors = np.repeat(shades, [len(m) for m in meshes], axis=0)
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    length = np.linalg.norm(normal, axis=-1)
    lit = np.divide(np.abs(normal @ np.array([-.31, -.33, .89])), length,
                    out=np.zeros_like(length), where=length > 0)
    face_colors[:, :3] *= (.60+.40*lit[:, None])
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=face_colors, edgecolors='none',
                                       linewidths=0, antialiased=False))
    ax.plot([0], [0], [z_sun], marker='*', markersize=6, markerfacecolor='white',
            markeredgecolor='#1e2732', markeredgewidth=.7, zorder=20)
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius), zlim=z_view,
           xlabel='x (kpc)', ylabel='y (kpc)', zlabel='z (kpc)' if z_label else '')
    ax.set_xticks(np.array([-2/3, 0, 2/3])*radius)
    ax.set_yticks(np.array([-2/3, 0, 2/3])*radius)
    ax.zaxis.set_major_locator(ticker.MaxNLocator(4, integer=True))
    ax.set_box_aspect((2*radius, 2*radius, z_view[1]-z_view[0]), zoom=.9)
    ax.view_init(elev=elevation, azim=azimuth)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.96, .97, .98, .7))
    ax.tick_params(labelsize=8, pad=0)


def draw_isosurfaces(n, coords, radius, z_sun, preview, output, save, records):
    from deeppot.projections import gif

    # Same density and mask, on a coarser display mesh; keep every near-plane
    # height pair in the scientific grid for the vertical integrals.
    take = tuple(np.unique(np.r_[np.arange(0, len(c), 2), len(c)-1]) for c in coords)
    volume = np.median(n[:, take[0]][:, :, take[1]][:, :, :, take[2]], axis=0)
    nodes = tuple(c[i] for c, i in zip(coords, take))
    levels = np.array([.08, .25, .6, 1.4])
    sweep_levels = np.geomspace(.05, 2.2, 7 if preview else 20)
    palette = plt.colormaps['plasma']
    norm = colors.LogNorm(sweep_levels[0], sweep_levels[-1], clip=True)
    meshes = [mesh_triangles(volume, nodes, level) for level in levels]
    sweep = [mesh_triangles(volume, nodes, level) for level in sweep_levels]
    nonempty = [m for m in meshes+sweep if len(m)]
    if not nonempty:
        raise ValueError('The sampled density does not cross the chosen isosurface levels')
    lo = min(float(m[..., 2].min()) for m in nonempty)
    hi = max(float(m[..., 2].max()) for m in nonempty)
    z_view = (min(-1.5, np.floor(2*lo)/2), max(1.5, np.ceil(2*hi)/2))
    shades = palette(norm(levels))
    shades[:, 3] = [.25, .34, .50, .78]
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 5.25), subplot_kw=dict(projection='3d'))
    fig.subplots_adjust(left=.01, right=.95, top=.92, bottom=.08, wspace=.02)
    for i, (ax, (elev, azim)) in enumerate(zip(axs, [(33, -58), (9, -145)])):
        _draw_surfaces(ax, meshes, shades, radius, z_sun, z_view, elev, azim, z_label=i == 0)
    fig.suptitle('Nested tracer-density isosurfaces', fontweight='semibold')
    fig.text(.5, .9, '★ Sun   ·   Open surfaces at the fit-mask boundary', ha='center', color='#4c5664', fontsize=9)
    fig.legend(handles=[Patch(facecolor=shade, label=f'{level:g}') for level, shade in zip(levels, shades)],
               ncol=len(levels), title=r'$n/n_{\rm ref}$', loc='lower center', frameon=False, bbox_to_anchor=(.5, .01))
    save(fig, 'n_isosurfaces.png', 'Translucent levels of the ensemble-median normalized density, viewed from two angles.')

    for name, sequence, note in [
        ('n_isosurfaces_orbit.gif', [(meshes, shades, a, None) for a in
                                    np.linspace(-58, 302, 8 if preview else 32, endpoint=False)],
         'Camera orbit of the same translucent density surfaces.'),
        ('n_isosurface_sweep.gif', [([m], [palette(norm(v))], -58, v) for m, v in zip(sweep, sweep_levels) if len(m)],
         'One density isosurface at a time, with a fixed viewpoint.'),
    ]:
        frames = []
        for surfaces, rgba, azim, level in sequence:
            fig = plt.figure(figsize=(5.9, 5.1))
            ax = fig.add_axes([.03, .04, .85, .86], projection='3d')
            _draw_surfaces(ax, surfaces, np.asarray(rgba), radius, z_sun, z_view, 29, azim)
            fig.suptitle('Tracer-density isosurfaces' if level is None else rf'$n/n_{{\rm ref}} = {level:.3g}$',
                         fontweight='semibold')
            if level is None:
                fig.legend(handles=[Patch(facecolor=s, label=f'{v:g}') for v, s in zip(levels, shades)],
                           loc='center right', title=r'$n/n_{\rm ref}$', frameon=False)
            else:
                cax = fig.add_axes([.86, .27, .025, .48])
                cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=palette), cax=cax)
                cb.set_ticks([.05, .1, .2, .5, 1., 2.], labels=['.05', '.1', '.2', '.5', '1', '2'])
                cb.ax.axhline(level, color='white', lw=2)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=105)
            plt.close(fig)
            frames.append(buf.getvalue())
        if frames:
            gif(frames, output/name, ms=155 if name.endswith('orbit.gif') else 460,
                hold_ms=None if name.endswith('orbit.gif') else 1050)
            records.append(dict(file=name, definition=note, frames=len(frames)))
            print(f'Saved {name}', flush=True)
    return dict(levels=levels.tolist(), sweep_levels=[float(v) for v, m in zip(sweep_levels, sweep) if len(m)],
                grid_shape=list(volume.shape), z_display=list(z_view), surface_triangles=[len(m) for m in meshes])


def render(coords, n, heights, slab_edges, density, contrast, origin, radius, preview, output):
    """Render the suite and return its figure definitions and resolved limits."""
    output.mkdir(parents=True, exist_ok=True)
    records = []

    def save(fig, name, definition, **detail):
        fig.savefig(output/name, dpi=175)
        plt.close(fig)
        records.append(dict(file=name, definition=definition, **detail))
        print(f'Saved {name}', flush=True)

    xy, _, z = coords
    column, mean, width = vertical_moments(n, z, heights)
    for stack, name, title, label, signed, definition in [
        (column, 'n_column_density_xy.png', 'Tracer column density within symmetric height apertures',
         _COLUMN_LABEL, False, 'Integral of normalized n from -H to H in each member.'),
        (mean, 'n_mean_height_xy.png', 'Density-weighted mean height',
         r'$\overline{z}_n(H)$ (pc)', True, 'Integral of z n divided by integral of n from -H to H in each member.'),
        (width, 'n_vertical_rms_xy.png', 'Density-weighted vertical dispersion',
         r'$\sigma_{z,n}(H)$ (kpc)', False, 'Density-weighted standard deviation about each member’s own mean height.'),
    ]:
        med = np.median(stack, axis=0)
        fig, limits = aperture_figure(xy, 1000.*med if signed else med, heights, title, label, signed)
        save(fig, name, definition + ' Full interval required at all sampled heights.',
             limits=limits, supported_pixels=np.isfinite(med).sum(axis=(0, 1)).tolist())

    peak_local, fixed_level = .5, .25
    for threshold, level, title, name in [
        (peak_local, None, 'Disk topography at half the local peak density', 'n_half_peak_topography_xy.png'),
        (None, fixed_level, r'Disk topography at fixed $n/n_{\rm ref}=0.25$', 'n_fixed_iso_topography_xy.png'),
    ]:
        fields = np.median(iso_crossings(n, z, threshold, level), axis=1)
        thickness = fields[3][np.isfinite(fields[3])]
        fig, limits = topography_figure(xy, fields, title,
                                       'First bracketing crossings about the peak within |z| < 1 kpc. Grey marks missing pairs.')
        save(fig, name, 'In each member, interpolate the nearest crossings on either side of the peak within '
             '|z| < 1 kpc. Require all nodes within ±1 kpc and a continuous path to the two crossings.',
             half_peak_fraction=threshold, fixed_level=level, limits=limits,
             supported_pixels=int(np.isfinite(fields[0]).sum()),
             thickness_quantiles_kpc=np.percentile(thickness, [5, 50, 95]).tolist() if len(thickness) else [])

    for fig, name, limits in unrolled_figures(slab_edges, density, contrast, np.hypot(*origin[:2])):
        detail = ('; Reid (2019) piecewise log spirals in the same GC frame' if 'arms' in name else '')
        save(fig, name, 'Gauss–Legendre slab quadrature with fit-mask probes spaced at most 25 pc apart. Contrast divides by each member’s '
             'mean over the supported azimuth at fixed R and slab (at least 2 deg of support)' + detail + '.',
             limits=list(map(float, limits)))
    x, y, z = coords
    sections = section_offsets(y, radius)
    values = np.median(n[:, :, sections, :], axis=0)
    fig, record = vertical_sections(np.moveaxis(values, 1, 0), x, y[sections], z, -origin[2])
    save(fig, record.pop('file'), record.pop('definition'), **record)
    meshes = draw_isosurfaces(n, coords, radius, -origin[2], preview, output, save, records)

    return dict(
        files=records, aperture_half_height_kpc=heights.tolist(), slab_edges_kpc=slab_edges[2].tolist(),
        slab_mask_spacing_max_kpc=.025, slab_phi_bins=len(slab_edges[0])-1,
        slab_log_R_bins=len(slab_edges[1])-1, slab_quadrature_nodes=4 if preview else 8,
        cartesian_grid=dict(xy_spacing_kpc=float(xy[1]-xy[0]), z_nodes_kpc=z.tolist()),
        isosurfaces=meshes, convention='x,y heliocentric; z above Galactic plane; phi right-handed about the GC (+z to the NGP), Sun at 180 deg',
        reduction='Normalize n in each member. Compute each vertical and slab statistic within each member, '
                  'then take the ensemble median, requiring support in all members. Meshes contour the median field. '
                  'Only voxels with all eight vertices supported enter the isosurface extraction.',
    )


def draw(models, factors, valid, origin, radius, theta, xy_bins, preview, output):
    if radius-abs(origin[2]) <= 1.:
        raise ValueError('The vertical exploration requires support for apertures wider than ±1 kpc')
    coords, n, heights = grid_density(models, factors, valid, radius, -origin[2], theta,
                                      39 if preview else xy_bins, preview)
    edges, density, contrast = unrolled_slabs(models, factors, valid, origin, radius, theta, preview)
    return render(coords, n, heights, edges, density, contrast, origin, radius, preview, output)
