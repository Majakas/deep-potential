#!/usr/bin/env python

import numpy as np

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import colors
import cmasher as cmr

import h5py
import progressbar
import os
from glob import glob
from pathlib import Path
import shutil
from scipy.stats import binned_statistic_2d

import astropy.units as u

from deeppot import utils

dpi = 200
# Debugging figures: turbo for magnitudes (its long scale separates small differences),
# a diverging map for signed quantities centred on 0. Densities are drawn on a log scale,
# where values <= 0 (a negative density, which a fitted Phi can have) show in NEG.
CMAP = 'turbo'
CMAP_SIGNED = 'RdBu'
NEG = 'magenta'
# The density colour range of `benchmark_potential`, one for every density panel, when the
# caller fixes none and the model is not in Gaia units (see RHO_LIMS_GAIA): these
# percentiles of the positive densities on its random grid. Each
# panel's own range, 4 decades below its maximum, went down to 1e-4 M_sun/pc^3 on GDR3 4 kpc,
# set by the noisy edge of the volume; this gives 0.005-0.8 there. The top is the maximum: the
# midplane towards the Galactic centre is a real peak, thin enough that p99.9 (0.4) of the
# random grid saturated the slices through it, which reach 0.6-0.9; the grid maximum matches
# theirs to a few percent.
RHO_PERCENTILES = (5, 100)
# For Gaia (M_sun/pc^3) the density range is fixed instead, so the figures of every run share
# one scale and can be flipped between. Maps (slices, integrated, slab means): the dark-matter
# floor near the Sun is ~0.01, the midplane towards the Galactic centre reaches 0.6-0.9 in
# the slices. Profiles rho(z) over |z| < r_out/4 = 1 kpc span 2 decades, so that bumps show.
RHO_LIMS_GAIA = (0.003, 1.0)
RHO_Z_LIMS_GAIA = (0.002, 0.5)
# Scatter has its own fixed ranges, independent of the central signal. Correction C
# is dimensionless and normalized by each member's median over the valid slab volume.
RHO_STD_LIMS_GAIA = (1e-4, 0.1)
CORRECTION_LIMS_GAIA = (0.05, 10.)
CORRECTION_STD_LIMS_GAIA = (1e-4, 0.1)
FRACTIONAL_STD_LIMS = (1e-3, 3.)
# Named suite limits are separate from the choice of physical units. The Gaia-like
# barred subvolume can use these too; auto and explicit overrides remain available.
DIAGNOSTIC_LIMITS_GAIA = {
    'rho.signal': RHO_LIMS_GAIA, 'rho.std': RHO_STD_LIMS_GAIA,
    'rho_profile.signal': RHO_Z_LIMS_GAIA, 'rho_profile.std': RHO_STD_LIMS_GAIA,
    'residual.signal': (-.04, .04), 'residual.std': (0., .012),
    'Kz.signal': (-6., 6.), 'Kz.std': (0., .1),
    'n_relative.signal': (.01, 10.), 'n_relative.std': (1e-4, 1.),
    'selection_relative.signal': (.01, 3.), 'selection_relative.std': (1e-4, 1.),
    'selection_analytic.signal': (0., 1.),
}
DIAGNOSTIC_VELOCITY_LIMS_GAIA = {'vz': (-65., 50.), 'vR': (-100., 100.), 'vphi': (140., 300.)}
SLICE_PLANES = (('x', 'y'), ('x', 'z'), ('y', 'z'))


def cuboid_fields(models, df_data, bins, geometry, valid_points, *, selected=None,
                  normalization=None, nobs=None, analytic_selection=None, theta=None,
                  evaluation_cache=None):
    """Calculate the numbered potential suite without drawing or selecting a reference member.

    Medians/std are taken later, AFTER each member's spatial mean or bin median. The
    tracer gauge uses one inner-200-pc volume grid. Optional selection providers are
    already-evaluated fields/callables; this function never loads a DF.
    """
    selected = set(range(1, 13)) if selected is None else set(selected)
    fields, skipped, cache = [], {}, {}
    physical = geometry['physical_units']
    kwargs = dict(disable_tqdm=True, batch_size=8192)
    theta_at = lambda q: _at(theta, q)
    evaluation_cache = {} if evaluation_cache is None else evaluation_cache

    def memo(key, points, calculate):
        previous = evaluation_cache.get(key)
        if previous is not None and np.array_equal(previous[0], points):
            return previous[1]
        value = calculate()
        evaluation_cache[key] = (points, value)
        return value

    def add(i, stem, values, projection, title, quantity, **kw):
        if i in selected:
            fields.append(dict(id=i, name=f'cuboids_{i}_{stem}', members=np.asarray(values),
                               projection=projection, title=title, quantity=quantity, **kw))

    def spatial_mean(values, q, shape, axis):
        support = valid_points(q)
        a = np.asarray(values)
        common = support & np.all(np.isfinite(a), axis=0)
        full = np.where(common[None, :], a, 0.).reshape((len(a),) + tuple(shape))
        count = common.reshape(shape).sum(axis=axis)
        return np.where(count > 0, full.sum(axis=axis+1) / np.maximum(count, 1), np.nan)

    if selected & {2, 4, 6}:
        coef = ((100*u.km/u.s/u.kpc).to(1/u.Myr)).value if physical else 1.
        residual = memo('residual', df_data['eta'], lambda: np.asarray([
            get_potential_dlnf_dt(m, df_data, geometry['gradient_key']) for m in models]) * coef)
        common = np.all(np.isfinite(residual), axis=0)
        if not np.all(common):
            raise ValueError('Nonfinite potential residuals on the common valid sample')
        for i, proj, stem in [(2, 'z_vz', 'dlnfdt_z_vz'), (4, 'vR_vphi', 'dlnfdt_vR_vphi'), (6, 'x_y', 'dlnfdt_x_y')]:
            if i in selected:
                add(i, stem, [bins[proj].statistic(v) for v in residual], proj,
                    r'Binned median $\partial\ln f/\partial t$' + (' (Myr$^{-1}$)' if physical else ''),
                    'residual', scale='signed', signed=True, std_scale='linear')
        cache['residual_member_rms'] = np.sqrt(np.mean(residual**2, axis=1))

    if selected & {7, 8, 9, 12}:
        q = geometry['slab_q']
        shape = geometry['slab_shape']
        ok = valid_points(q)
        def evaluate(fun):
            full = np.full(len(q), np.nan)
            full[ok] = fun(q[ok])
            return full
        if 7 in selected:
            rho = memo('slab_rho', q, lambda: [evaluate(lambda pts: np.ravel(
                utils.get_phi_values(m, pts, convert_rho_to_msunpc3=physical, **kwargs)[2])) for m in models])
            add(7, 'rho_x_y', spatial_mean(rho, q, shape, 2), 'x_y',
                r'Slab mean $\rho$' + (' (M$_\odot$/pc$^3$)' if physical else ''),
                'rho', scale='log', fractional=True, negative_bad=True)
        if selected & {8, 9}:
            if any(m.log_selection_function_model is None for m in models):
                skipped.update({i: 'A selected potential has no inferred tracer-density network' for i in selected & {8, 9}})
            elif geometry['gradient_key'] != 'dlnp_deta':
                skipped.update({i: 'Tracer-density interpretation requires a conditional potential fit' for i in selected & {8, 9}})
            else:
                opts = normalization or {}
                ref = utils.inner_sphere_grid(opts.get('radius', .2), opts.get('spacing', .02), opts.get('center', (0, 0, 0)))
                ref = ref[valid_points(ref)]
                if len(ref) < 32:
                    skipped.update({i: 'Insufficient valid inner-200-pc reference grid support' for i in selected & {8, 9}})
                else:
                    n_ref = memo('n_reference', ref, lambda: np.asarray([
                        utils.get_n_values(m, ref, theta=theta_at(ref), **kwargs)[0] for m in models]))
                    good = np.all(np.isfinite(n_ref) & (n_ref > 0), axis=0)
                    if good.sum() < 32:
                        raise ValueError('Insufficient finite positive n in the common reference volume')
                    factors = np.median(n_ref[:, good], axis=1)
                    cache.update(n_reference_q=ref[good], n_normalization=factors)
                    n = memo('slab_n', q, lambda: np.asarray([
                        evaluate(lambda pts: utils.get_n_values(m, pts, theta=theta_at(pts), **kwargs)[0]/factor)
                        for m, factor in zip(models, factors)]))
                    add(9, 'n_x_y', spatial_mean(n, q, shape, 2), 'x_y',
                        f'Slab mean n / inner-{1000*opts.get("radius", .2):.0f}-pc median(n)', 'n_relative', scale='log', fractional=True)
                    if 8 in selected:
                        if nobs is None:
                            skipped[8] = 'No nobs or lnn_obs in the gradient input'
                        else:
                            try:
                                nr = np.asarray(nobs(ref[good]))
                                if not np.all(np.isfinite(nr) & (nr > 0)):
                                    raise ValueError('n_obs does not cover the inner reference sphere')
                                obs = evaluate(nobs)/np.median(nr)
                                selection = obs[None, :]/n
                                slab_selection = spatial_mean(selection, q, shape, 2)
                                xy = q.reshape((*shape, 3))[:, :, 0, :2]
                                radius = np.linalg.norm(xy, axis=-1)
                                median_map = np.median(slab_selection, axis=0)
                                cache['selection_radial_medians'] = []
                                edges = np.linspace(0., geometry['r_out'], 5)
                                for lo,hi in zip(edges[:-1], edges[1:]):
                                    values = median_map[(radius>=lo)&(radius<hi)&np.isfinite(median_map)]
                                    cache['selection_radial_medians'].append(dict(r_lo=float(lo), r_hi=float(hi),
                                        median=float(np.median(values)) if len(values) else None))
                                print('Selection radial medians:', cache['selection_radial_medians'], flush=True)
                                add(8, 'selfn_x_y', slab_selection, 'x_y',
                                    'Slab mean relative selection $n_{obs}/n$', 'selection_relative', scale='log', fractional=True)
                                cache['nobs_normalization'] = np.median(nr)
                            except ValueError as error:
                                skipped[8] = str(error)
        if 12 in selected:
            if analytic_selection is None:
                skipped[12] = 'Analytic selection provider not supplied/validated; distance masks alone are insufficient'
            else:
                try:
                    values = evaluate(analytic_selection)
                    mean = spatial_mean([values], q, shape, 2)[0]
                    fields.append(dict(id=12, name='cuboids_12_analyticalselfn_x_y', values=mean,
                                       projection='x_y', title=getattr(analytic_selection, 'plot_title', 'Slab mean analytic completeness'),
                                       quantity='selection_analytic', scale='linear'))
                except ValueError as error:
                    skipped[12] = str(error)
    if selected & {10, 11}:
        q, shape = geometry['profile_q'], geometry['profile_shape']
        ok = valid_points(q)
        rho, force = [], []
        coef = (1e4*u.km**2/u.s**2/u.kpc).to(u.km/u.s/u.Myr).value if physical else 1.
        for m in models:
            _, a, r = utils.get_phi_values(m, q[ok], convert_rho_to_msunpc3=physical, **kwargs)
            rr, aa = np.full(len(q), np.nan), np.full(len(q), np.nan)
            rr[ok], aa[ok] = np.ravel(r), coef*a[:, 2]
            rho.append(rr); force.append(aa)
        add(10, 'Kz_z', spatial_mean(force, q, shape, 1), 'profile',
            r'Area mean $K_z(z)=-\partial_z\Phi$' + (' (km/s/Myr)' if physical else ''),
            'Kz', scale='signed', signed=True, std_scale='linear', fractional=True, ylabel='$K_z$')
        add(11, 'rho_z', spatial_mean(rho, q, shape, 1), 'profile',
            r'Area mean $\rho(z)$' + (' (M$_\odot$/pc$^3$)' if physical else ''),
            'rho_profile', scale='log', fractional=True, negative_bad=True, ylabel=r'$\rho$')
    return fields, skipped, cache


def plot_selection_slices(models, attrs, valid, nobs, output, normalization=None,
                          theta=None, physical=True, evaluation_cache=None, *, z_sun=None):
    """Three central slices of relative n_obs/n, using saved gradient n_obs only."""
    if any(m.log_selection_function_model is None for m in models):
        return {'skipped': 'Potential members do not all contain a tracer-density model'}
    factors, ref = utils.tracer_reference(models, valid, normalization, theta, evaluation_cache)
    observed_ref = nobs(ref)
    good = np.isfinite(observed_ref) & (observed_ref > 0)
    if good.sum() < 32:
        return {'skipped': 'Insufficient saved n_obs support in the inner reference sphere'}
    obs_norm = np.median(observed_ref[good])
    edges = np.linspace(-attrs['r_out'], attrs['r_out'], 129)
    centers = (edges[1:]+edges[:-1])/2
    z_sun = (utils.DEFAULT_Z_SUN if physical else 0.) if z_sun is None else z_sun
    panels = []
    for a, b, fixed in [(0,1,2), (0,2,1), (1,2,0)]:
        x, y = np.meshgrid(centers, centers+(z_sun if b == 2 else 0.))
        q = np.zeros((x.size, 3), dtype='f4'); q[:,a] = x.ravel(); q[:,b] = y.ravel()
        q[:, 2] -= z_sun
        ok = valid(q)
        obs = nobs(q[ok])/obs_norm
        members = []
        for m, factor in zip(models, factors):
            n = utils.get_n_values(m, q[ok], theta=_at(theta, q[ok]), disable_tqdm=True)[0]/factor
            full = np.full(len(q), np.nan); full[ok] = obs/n
            members.append(full.reshape(x.shape))
        panels.append(np.median(members, axis=0))
    positive = np.concatenate([v[np.isfinite(v) & (v > 0)] for v in panels])
    vmax = float(np.percentile(positive, 99)) if len(positive) else 1.
    fig, axes = plt.subplots(2,3,figsize=(7.03,3.37*1.1), height_ratios=[.1,2], layout='compressed')
    for i, (a,b,c) in enumerate([('x','y','z'),('x','z','y'),('y','z','x')]):
        ax, cax = axes[1,i], axes[0,i]
        im = ax.pcolormesh(edges, edges+(z_sun if b == 'z' else 0.),
                          np.ma.masked_invalid(panels[i]), cmap='cmr.rainforest', vmin=0, vmax=vmax)
        fig.colorbar(im,cax=cax,orientation='horizontal'); cax.xaxis.set_ticks_position('top')
        unit = ' (kpc)' if physical else ''
        ax.set(xlabel=a+unit,ylabel=b+unit); ax.set_box_aspect(1)
        ax.text(.04,.92,f'Slice: {c}=0'+unit,transform=ax.transAxes,fontsize=8,
                bbox=dict(facecolor='white',alpha=.5,edgecolor='none'))
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5)); ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    axes[0,1].set_title(r'Relative $n_{\rm obs}/n$',fontsize=10)
    fig.savefig(Path(output)/'2d_selection_slices.png',dpi=dpi,bbox_inches='tight'); plt.close(fig)
    return {'limits': [0.,vmax]}


def benchmark_potential_ensemble(models, attrs, valid, origin, output, settings,
                                 physical, evaluation_cache, n_points=262144,
                                 df_data=None, mask=None):
    """Reuse the original basic panels, taking medians AFTER per-member statistics.

    Basic figures show the ensemble median only; scatter lives in the cuboid suite.
    Slices remain three exact planes, not projected maps. No per-member images unless
    the controller explicitly requests them.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    groups = set(settings.get('basic', {}).get('potential', {}).get('plots',
        ['rho_slices', 'n_slices', 'rho_integrated', 'acc_integrated', 'residuals']))
    allowed = {'rho_slices', 'n_slices', 'rho_integrated', 'acc_integrated', 'residuals'}
    if groups-allowed:
        raise ValueError(f'Unknown basic potential groups: {groups-allowed}')
    q = create_random_grid(attrs, mask, n_points=int(n_points), seed=0)
    coords = utils.plot_coords(q, cylindrical_origin=origin)
    z_sun = -origin[2]
    used, skipped = {}, {}
    limits = settings.get('basic', {}).get('potential', {}).get('limits', {})
    if groups & {'rho_integrated', 'acc_integrated'}:
        rho, accelerations = [], []
        for m in models:
            _, acc, density = utils.get_phi_values(m, q, disable_tqdm=True,
                batch_size=8192, convert_rho_to_msunpc3=physical)
            rho.append(np.ravel(density))
            accelerations.append(utils.calc_coords(q, cylindrical_origin=origin, vector_field=acc))
        if 'rho_integrated' in groups:
            used.update(plot_2d_rho(coords, np.asarray(rho), origin[0], fig_dir=output,
                                    is_gaia=physical, value_lims=limits))
        if 'acc_integrated' in groups:
            acc = {key: np.asarray([v[key] for v in accelerations]) for key in accelerations[0]}
            used.update(plot_2d_acc(coords, acc, origin[0], fig_dir=output,
                                    is_gaia=physical, value_lims=limits))
    if 'rho_slices' in groups:
        for a, b in SLICE_PLANES:
            used.update(plot_2d_slices(models, coords, a, b, attrs, fig_dir=output,
                                fname_mask=mask, is_gaia=physical, value_type='rho', value_lims=limits, z_sun=z_sun))
    if 'n_slices' in groups:
        if all(m.log_selection_function_model is not None for m in models):
            reference = evaluation_cache.get('n_reference')
            theta = settings.get('theta')
            if reference is None:
                opts = settings.get('n_normalization', {})
                ref = utils.inner_sphere_grid(opts.get('radius', .2), opts.get('spacing', .02), opts.get('center', (0, 0, 0)))
                ref = ref[valid(ref)]   # empty when the mask has an inner radius (min_distance) beyond it
                reference = (ref, np.asarray([utils.get_n_values(m, ref, theta=_at(theta, ref),
                    disable_tqdm=True)[0] for m in models]) if len(ref) else np.zeros((len(models), 0)))
            good = np.all(np.isfinite(reference[1]) & (reference[1] > 0), axis=0)
            if good.sum() >= 32:
                factors = np.median(reference[1][:, good], axis=1)
                for a, b in SLICE_PLANES:
                    used.update(plot_2d_slices(models, coords, a, b, attrs, fig_dir=output,
                        fname_mask=mask, is_gaia=physical, value_type='ntrue', norm=factors,
                        theta=theta, value_lims=limits, z_sun=z_sun))
            else:
                skipped['n_slices'] = 'Insufficient finite inner-200-pc reference support'
        else:
            skipped['n_slices'] = 'A selected model has no inferred tracer-density network'
    if 'residuals' in groups and df_data is not None:
        residual = evaluation_cache.get('residual')
        # Cuboid residuals have physical time units; the original renderer converts.
        coef = ((100*u.km/u.s/u.kpc).to(1/u.Myr)).value if physical else 1.
        if residual is not None and np.array_equal(residual[0], df_data['eta']):
            residual = residual[1]/coef
        else:
            residual = np.asarray([get_potential_dlnf_dt(m, df_data,
                settings.get('gradient_key', 'dlnp_deta')) for m in models])
        coords_df = utils.plot_coords(df_data['eta'], cylindrical_origin=origin)
        idx = np.linalg.norm(df_data['eta'][:, :3], axis=1) < .5*attrs['r_out']
        for a, b in [('x', 'y'), ('z', 'vz'), ('cylvR', 'cylvT')]:
            plot_dfdt_comparison(residual, coords_df, a, b, grid_size=64, idx=idx,
                                 fig_dir=output, is_gaia=physical)
    return used, skipped


def get_lims(values, is_spatial=True, p=0.05, k=0.2, make_symmetric=False):
    """
    Gets the limits of values. Typically when the values represent spatial coordinates,
    the limits are sharp, i.e. defined my the min and max of values. When the values
    represent velocity coordinates, then due to the tails of the distribution, the limits
    are determined based on percentiles instead.
    """
    if is_spatial:
        lim = np.min(values), np.max(values)
    else:
        lim = np.nanpercentile(values, [p * 100, (1 - p) * 100])
        w = lim[1] - lim[0]
        lim = lim[0] - k * w, lim[1] + k * w
    if make_symmetric:
        w = np.max(np.abs(lim))
        lim = -w, w
    return lim


def _log_norm(values, lims=None):
    """A LogNorm for a density: `lims` when they are positive (fixed ones, e.g. the
    truth's), else the range of the positive values, at most 4 decades deep. Limits
    that start at 0 (linear ones) are ignored."""
    if lims is not None and lims[0] is not None and lims[0] > 0:
        return colors.LogNorm(*lims)
    v = np.ma.filled(np.ma.masked_invalid(values).astype(float), np.nan).ravel()
    v = v[v > 0]
    if v.size == 0:
        return colors.LogNorm(1e-4, 1.0)
    return colors.LogNorm(max(v.min(), 1e-4 * v.max()), v.max())


def _for_log(values, norm):
    """`values` ready for `norm`: those <= 0 drop below its vmin, to the colormap's under
    colour (NEG); positive ones below vmin are clipped to it; NaN and masked entries stay."""
    clipped = np.ma.where(values < norm.vmin, norm.vmin, values)       # NaN < vmin is False: kept
    return np.ma.where(np.isfinite(values) & (values <= 0), 1e-3 * norm.vmin, clipped)

def get_labels_and_keys(is_gaia):
    """
    Returns dictionaries for labels and keys, with or without units based on the is_gaia flag.
    """
    if is_gaia:
        labels_list = [
            '$R\mathrm{\ (kpc)}$', '$z\mathrm{\ (kpc)}$', r'$\phi\mathrm{\ (rad)}$', '$v_R\mathrm{\ (km/s)}$', '$v_z\mathrm{\ (km/s)}$', r'$-v_{\phi}\mathrm{\ (km/s)}$',
            '$x\mathrm{\ (kpc)}$', '$y\mathrm{\ (kpc)}$', '$z\mathrm{\ (kpc)}$', '$v_x\mathrm{\ (km/s)}$', '$v_y\mathrm{\ (km/s)}$', '$v_z\mathrm{\ (km/s)}$',
            '$r\mathrm{\ (kpc)}$', r'$\ell\mathrm{\ (rad)}$', r'$\cos b$', '$v_r\mathrm{\ (km/s)}$', r'$v_{\theta}\mathrm{\ (km/s)}$', r'$-v_{\phi}\mathrm{\ (km/s)}$'
        ]
    else:
        labels_list = [
            '$R$', '$z$', r'$\phi$', '$v_R$', '$v_z$', r'$-v_{\phi}$',
            '$x$', '$y$', '$z$', '$v_x$', '$v_y$', '$v_z$',
            '$r$', r'$\ell$', r'$\cos b$', '$v_r$', r'$v_{\theta}$', r'$-v_{\phi}$'
        ]
    keys = [
        'cylR', 'cylz', 'cylphi', 'cylvR', 'cylvz', 'cylvT',
        'x', 'y', 'z', 'vx', 'vy', 'vz',
        'r', 'phi', 'cth', 'vr', 'vth', 'vT'
    ]
    labels = {k: l for k, l in zip(keys, labels_list)}
    ikeys = {k: i for i, k in enumerate(keys)}
    return labels, ikeys, keys


def _fixed_lims(value_lims, key, default):
    """The limits the caller fixed for `key`, else the ones from the plotted values."""
    if value_lims is not None and key in value_lims:
        return tuple(value_lims[key])
    return tuple(default)


def plot_2d_slices(phi_model, coords_grid, dim1, dim2, attrs, fig_dir=None, fig_fmt=('png',),
                   fname_mask=None, is_gaia=True, value_type='rho', value_lims=None,
                   theta=None, norm=1.0, title_suffix='', z_sun=0.):
    """
    Plots 2D slices of density (rho), selection function, or true n(x) (ntrue).

    Args:
        phi_model: The potential model
        coords_grid: Dictionary of coordinate grids
        dim1, dim2: Dimensions for the plot axes (must be from 'x', 'y', 'z')
        attrs: Dictionary with 'r_in' and 'r_out' for masking
        fig_dir: Output directory
        fig_fmt: Output formats
        fname_mask: Mask filename
        is_gaia: Whether to use Gaia-specific formatting
        value_type: 'rho' for density, 'selfn' for selection function, or 'ntrue' for n_true(x)
        value_lims: Optional dict; `<value_type>_slices_<dim1>_<dim2>` holds one (vmin, vmax)
            per panel. Fixed limits make figures of different models comparable.
        theta: (d,) labels at which a ln n(x, θ) network is drawn ('selfn', 'ntrue'), with
            the values divided by `norm` and `title_suffix` added to the title.

    Returns the limits used, under the same key.
    """
    labels, _, keys = get_labels_and_keys(is_gaia)

    if dim1 not in ['x', 'y', 'z'] or dim2 not in ['x', 'y', 'z']:
        raise ValueError('dim1 and dim2 must be from x,y,z')
    dim3 = [d for d in ['x', 'y', 'z'] if d not in [dim1, dim2]][0]

    fig, all_axs = plt.subplots(
        2, 3,
        figsize=(7, 3.3),
        dpi=140,
        width_ratios=[1, 1, 1],
        height_ratios=[0.1, 2],
        layout='compressed'
    )
    caxs = all_axs[0, :]
    axs = all_axs[1, :]

    lims = [get_lims(coords_grid[dim1]), get_lims(coords_grid[dim2])]
    xmin, xmax = lims[0]
    ymin, ymax = lims[1]

    # Generate the grid
    grid_size = 128
    x = np.linspace(xmin, xmax, grid_size + 1)
    y = np.linspace(ymin, ymax, grid_size + 1)
    X, Y = np.meshgrid(0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1]))

    # Configure based on value type. The densities are on a log scale: linear, most of
    # the volume is the bottom colour.
    log = value_type in ('rho', 'ntrue')
    kw = dict(cmap=matplotlib.colormaps[CMAP].with_extremes(under=NEG), rasterized=True)
    if value_type == 'rho':
        title = '$\\rho\\mathrm{\\,(M_\\odot/pc^3)}$' if is_gaia else '$\\rho_\\mathrm{model}$'
        fname_base = f'2d_rho_slices_{dim1}_{dim2}'
    elif value_type == 'selfn':  # selfn
        title = 'Selection Function'
        fname_base = f'2d_selfn_slices_{dim1}_{dim2}'
    elif value_type == 'ntrue':
        title = r'$n/\mathrm{median}_{r<200\,\mathrm{pc}}(n)$'
        fname_base = f'2d_ntrue_slices_{dim1}_{dim2}'
    if log:
        title += f', {NEG} $\\leq 0$'

    # The z values are chosen at 37.5%, 50% and 62.5% of the 3rd data dimension
    z_lims = get_lims(coords_grid[dim3])
    w = z_lims[1] - z_lims[0]
    center = 0. if dim3 == 'z' else np.mean(z_lims)
    z_values = [center-w/8, center, center+w/8]
    z_values = [round(z, 3) for z in z_values]

    lims_key = f'{value_type}_slices_{dim1}_{dim2}'
    used = []
    for i, z_fill in enumerate(z_values):
        q_grid = np.full(shape=(X.size, 3), fill_value=z_fill, dtype='f4')
        q_grid[:, ['x', 'y', 'z'].index(dim1)] = X.ravel()
        q_grid[:, ['x', 'y', 'z'].index(dim2)] = Y.ravel()
        q_grid[:, 2] -= z_sun
        mask = ~utils.get_mask_eta(q_grid, fname_mask, r_min=attrs['r_in'], r_max=attrs['r_out'])[0]

        models = phi_model if isinstance(phi_model, (list, tuple)) else [phi_model]
        factors = np.broadcast_to(norm, (len(models),))
        member_values = []
        for model, factor in zip(models, factors):
            if value_type == 'rho':
                values = utils.get_phi_values(model, q_grid, disable_tqdm=True,
                    convert_rho_to_msunpc3=is_gaia)[2]
            else:
                fn = utils.get_n_values if value_type == 'ntrue' else utils.get_selfn_values
                values = fn(model, q_grid, disable_tqdm=True, theta=_at(theta, q_grid))[0]/factor
            member_values.append(np.ravel(values))
        values = np.median(member_values, axis=0)

        values = np.ma.masked_where(mask, values)
        values = np.reshape(values, X.shape)

        ax, cax = axs[i], caxs[i]
        kw_i = dict(kw)
        fixed = value_lims[lims_key][i] if value_lims is not None and lims_key in value_lims else None
        if fixed is None and value_type == 'rho' and is_gaia:
            fixed = RHO_LIMS_GAIA
        if fixed is None and value_type == 'ntrue' and is_gaia:
            fixed = DIAGNOSTIC_LIMITS_GAIA['n_relative.signal']
        if log:
            kw_i['norm'] = norm_i = _log_norm(values, fixed)
            values = _for_log(values, norm_i)
            used.append([float(norm_i.vmin), float(norm_i.vmax)])
        else:
            kw_i['vmin'], kw_i['vmax'] = fixed if fixed is not None else (0, np.ma.max(values))
            used.append([float(kw_i['vmin']), float(kw_i['vmax'])])
        hh = ax.pcolormesh(x, y, values, **kw_i)

        # Add text label for the z value
        z_label = keys[keys.index(dim3)]
        text = f'Slice: ${z_label}={z_fill:.2f}$'
        if is_gaia:
            text += ' kpc'

        t = ax.text(0.04, 0.92, text, transform=ax.transAxes, fontsize=8, color='black')
        t.set_bbox(dict(facecolor='white', alpha=0.5, edgecolor='none'))

        cb = fig.colorbar(hh, cax=cax, orientation='horizontal')
        cb.ax.xaxis.set_ticks_position('top')
        if not log:
            cb.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))

    caxs[1].set_title(title + title_suffix, fontsize=10)

    axs[0].set_ylabel(labels[dim2], labelpad=2)
    for ax in axs:
        ax.set_xlabel(labels[dim1], labelpad=0)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.set_box_aspect(1)

    for fmt in fig_fmt:
        fname = os.path.join(fig_dir, f'{fname_base}.{fmt}')
        fig.savefig(fname, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return {lims_key: used}


def _at(theta, q):
    """θ (d,) repeated for every row of q, or None."""
    return None if theta is None else np.broadcast_to(np.asarray(theta, dtype="f4"), (len(q), len(theta)))


def theta_levels(phi_model, df_data, percentiles=(16, 50, 84)):
    """Where to draw a ln n(x, θ) network: [(tag, θ, title suffix)] at percentiles of the
    samples' θ, taken column by column. [('', None, '')] for a network of x alone.

    n(x | θ) is fixed only up to a factor c(θ), so each map is shown divided by its median
    over the grid, and maps at different θ compare in shape, not in level.
    """
    if phi_model.theta_dim == 0:
        return [("", None, "")]
    names = phi_model.theta_names or [f"theta{i}" for i in range(phi_model.theta_dim)]
    levels = np.percentile(np.asarray(df_data["theta"], dtype=np.float64), percentiles, axis=0)
    return [(f"theta_p{pc}", lev.astype("f4"),
             " at " + ", ".join(f"{n}={v:.2f}" for n, v in zip(names, lev)) + f" (p{pc}, /median)")
            for pc, lev in zip(percentiles, levels)]


def plot_potential_param_evolution(potential_params_hist, fig_dir, fig_fmt=("png",)):
    """Plots the evolution of different potential params. Generates two plots,
    one combining all params in one plot, the other plotting each param separately.

    Args:
        potential_params_hist (dict): A dictionary of lists of training
            step-by-step values for each parameter
        fig_dir (str): The directory to save the figure to
        fig_fmt (tuple): The formats to save the figure in
    """

    # Make a copy of potential_params_hist and remove loss histories if persent
    potential_params_hist = potential_params_hist.copy()
    for key in list(potential_params_hist.keys()):
        if key in ['train', 'val', 'train_noreg', 'val_noreg', 'train_counts', 'val_counts']:
            potential_params_hist.pop(key)
    # Plot the params combined
    label_converter = {
        "omega": r"$\omega$",
        "omega_poly_1": r"$\omega_1$",
        "omega_poly_2": r"$\omega_2$",
        "omega_poly_3": r"$\omega_3$",
        **{f"tilt_{c}_{k + 1}": rf"$\omega_{{{c},{k}}}$" for c in "xy" for k in range(4)},
        "warp_omega": r"$\Omega_\mathrm{w}$",
        "v0_x": r"$v_{0x}$",
        "v0_y": r"$v_{0y}$",
        "v0_z": r"$v_{0z}$",
        "mn_amp": r"mn$_\mathrm{amp}$",
        "mn_a": r"mn$_\mathrm{a}$",
        "mn_b": r"mn$_\mathrm{b}$",
        "mn1_amp": r"mn$_\mathrm{amp,1}$",
        "mn1_a": r"mn$_\mathrm{a,1}$",
        "mn1_b": r"mn$_\mathrm{b,1}$",
        "mn2_amp": r"mn$_\mathrm{amp,2}$",
        "mn2_a": r"mn$_\mathrm{a,2}$",
        "mn2_b": r"mn$_\mathrm{b,2}$",
        "mn3_amp": r"mn$_\mathrm{amp,3}$",
        "mn3_a": r"mn$_\mathrm{a,3}$",
        "mn3_b": r"mn$_\mathrm{b,3}$",
        "halo_amp": r"$\mathrm{halo}_\mathrm{amp}$",
        "halo_a": r"$\mathrm{halo}_\mathrm{a}$",
        "bulge_amp": r"$\mathrm{bulge}_\mathrm{amp}$",
        "bulge_rcut": r"$\mathrm{bulge}_\mathrm{rcut}$",
        "bulge_alpha": r"$\mathrm{bulge}_\mathrm{alpha}$",
        "dz": r"$\Delta z$",
        "lr": r"lr",
    }

    fig, ax = plt.subplots(figsize=(6, 5), dpi=200)

    non_constant_params = []
    for i, (label, values) in enumerate(potential_params_hist.items()):
        if 'log' in label:
            values = np.exp(values)
            label = label.replace('log', '')

        if label not in label_converter:
            print(f"{label} not in label converter")
        else:
            label = label_converter[label]
        values = np.array(values)
        w = values.max() - values.min()
        if w < 1e-9:
            values *= 0
        else:
            non_constant_params.append((label, values))

            new_label = f"{label} = {values[-1]:.2e}"
            if np.abs(np.log10(np.abs(values[-1]))) < 3:
                new_label = f"{label} = {values[-1]:.3f}"

            values = (values - values.min()) / w

            ax.plot(values, label=new_label, lw=1.0, alpha=0.8)
            ax.set_xlim(0, len(values) - 1)
    ax.legend()
    ax.set_ylim(-0.01, 1.01)
    ax.set_title("Normalized potential parameter evolution vs training step")

    for fmt in fig_fmt:
        fname = os.path.join(fig_dir, f"potential_param_evolution_combined.{fmt}")
        fig.savefig(fname, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # Plot the params separately
    # Squeeze makes the returned array always 2d
    nrows = (len(non_constant_params) + 2) // 3
    fig, (axs) = plt.subplots(
        nrows,
        3,
        figsize=(6, nrows * 2),
        dpi=200,
        gridspec_kw=dict(width_ratios=[2, 2, 2], height_ratios=[2] * nrows),
        squeeze=False,
    )

    for i, (label, values) in enumerate(non_constant_params):
        values = np.array(values)
        ax = axs[i // 3, i % 3]
        new_label = f"{label} = {values[-1]:.2e}"
        if np.abs(np.log10(np.abs(values[-1]))) < 3:
            new_label = f"{label} = {values[-1]:.3f}"
        ax.plot(values, label=new_label, lw=1.0)
        #ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlim(0, len(values) - 1)
        ax.legend(handlelength=0, handletextpad=0)

    for i in range(len(non_constant_params), 3 * nrows):
        axs[i // 3, i % 3].set_axis_off()

    fig.subplots_adjust(
        wspace=0.4, hspace=0.2, left=0.10, right=0.90, bottom=0.20, top=0.90
    )

    fig.suptitle("Potential parameter evolution vs training step")
    for fmt in fig_fmt:
        fname = os.path.join(fig_dir, f"potential_param_evolution_separate.{fmt}")
        fig.savefig(fname, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def ensemble_binned_statistic(x, y, values, statistic, bins):
    """Original bin statistic for a member, or median of per-member bin statistics."""
    values = np.asarray(values)
    if values.ndim == 1:
        return binned_statistic_2d(x, y, values, statistic=statistic, bins=bins).statistic
    return np.median([binned_statistic_2d(x, y, v, statistic=statistic, bins=bins).statistic
                      for v in values], axis=0)


def plot_2dhist_custom(
    x, y, values=None, operation="count",
    bins=(64, 64),
    xlabel="$x$",
    ylabel="$y$",
    lims=None,
    title=None,
    cmap='Greys',
    fig=None, ax=None, cax=None,
    cax_label='normalized count', rotate_cax_label=True, cax_orientation='vertical',
    cax_nbins=4, cax_spacing=None, cax_minor_auto_frequency=None,
    **kwargs
):
    if fig is None:
        fig, axs = plt.subplots(
            1, 2,
            figsize=(4.2, 4),
            gridspec_kw=dict(width_ratios=[3, 0.1], height_ratios=[3]),
            layout='compressed'
        )
        ax, cax = axs

    # Get the plot limits
    if lims is None:
        lims = []
        k = 1.1
        for x_ in [x, y]:
            xlim = np.percentile(x_, [1.0, 99.0])
            w = xlim[1] - xlim[0]
            xlim = [xlim[0] - 0.2 * w, xlim[1] + 0.2 * w]
            lims.append(xlim)
    xmin, xmax = lims[0]
    ymin, ymax = lims[1]
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if type(bins[0]) is not np.ndarray:
        x_bins = np.linspace(xmin, xmax, bins[0])
    else:
        x_bins = bins[0]
    if type(bins[1]) is not np.ndarray:
        y_bins = np.linspace(ymin, ymax, bins[1])
    else:
        y_bins = bins[1]

    ret = ensemble_binned_statistic(x, y, values, operation, [x_bins, y_bins]).T

    # Choose a suitable colormap
    if operation == "count":
        kwargs["vmin"] = 0
    if isinstance(kwargs.get("norm"), colors.LogNorm):
        ret = _for_log(ret, kwargs["norm"])
        cmap = matplotlib.colormaps[cmap].with_extremes(under=NEG) if isinstance(cmap, str) else cmap

    im = ax.imshow(
        ret,
        origin="lower",
        extent=(xmin, xmax, ymin, ymax),
        aspect="auto",
        cmap=cmap,
        **kwargs,
    )

    if cax is not None:
        cb = fig.colorbar(im, cax=cax, orientation=cax_orientation)
        if cax_orientation == 'horizontal':
            cb.ax.xaxis.set_ticks_position('top')
            if rotate_cax_label:
                cax.set_title(cax_label, rotation=-90, pad=10)
            else:
                cax.set_title(cax_label)
        else:
            if rotate_cax_label:
                cax.set_ylabel(cax_label, rotation=-90, labelpad=10)
            else:
                cax.set_ylabel(cax_label)

        # TODO: The following bit of code currently only works when the cax is horizontal..
        # A log colorbar keeps its own (decade) ticks.
        if isinstance(kwargs.get("norm"), colors.LogNorm):
            pass
        elif cax_spacing is not None:
            cb.ax.xaxis.set_major_locator(ticker.MultipleLocator(cax_spacing))
        else:
            cb.ax.locator_params(nbins=cax_nbins)
        if cax_minor_auto_frequency is not None and not isinstance(kwargs.get("norm"), colors.LogNorm):
            cb.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(cax_minor_auto_frequency))


    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return fig, (ax, cax)


def add_polar_grid(ax, r0, radii=None, kw_overwrite=dict()):
    x0 = r0
    a = 1e2
    # Make the line have a black outline
    kw = dict(lw=1, alpha=0.25, color='black', linestyle=(0, (6, 3)))
    kw.update(kw_overwrite)
    for phi in np.linspace(0, np.pi, 5)[:-1]:
        ax.plot([x0 - a * np.cos(phi), x0 + a * np.cos(phi)], [-a * np.sin(phi), a * np.sin(phi)], **kw)

    if radii is None:
        radii = [r0]
    for r in radii:
        circle = plt.Circle((x0, 0), r, fill=False, **kw)
        ax.add_patch(circle)


def plot_2d_acc(coords_grid, acc_components_grid, r0, fig_dir=None, fig_fmt=('png',), is_gaia=True, value_lims=None):
    labels, _, _ = get_labels_and_keys(is_gaia)
    fig, all_axs = plt.subplots(
        2, 3, figsize=(9, 4), width_ratios=[1, 1, 1], height_ratios=[0.2, 3],
        layout='compressed'
    )
    axs = all_axs[1,:]
    caxs = all_axs[0,:]

    for ax in axs[:2]:
        add_polar_grid(ax, r0)
    add_polar_grid(axs[2], 0, [r0])

    cmap = CMAP_SIGNED      # a_phi and a_z; v_circ takes CMAP
    bins = (101, 101)

    coef_acc = 1
    if is_gaia:
        coef_acc = (((100*u.km/u.s)**2/u.kpc).to(u.km/u.s/u.Myr)).value
        acc_components_grid['vcirc'] = 100 * np.sqrt(-acc_components_grid['cylR'] * coords_grid['cylR'])
    else:
        acc_components_grid['vcirc'] = np.sqrt(-acc_components_grid['cylR'] * coords_grid['cylR'])


    def get_xyz(dimx, dimy, dimz, dimval):
        # We integrate dimz from 37.5% to 62.5% of the range
        z_lim = get_lims(coords_grid[dimz])
        w = z_lim[1] - z_lim[0]
        center = 0. if dimz == 'z' else np.mean(z_lim)
        z_lim = round(center-w/8, 3), round(center+w/8, 3)
        idx = (coords_grid[dimz] < z_lim[1]) & (coords_grid[dimz] > z_lim[0])
        values = acc_components_grid[dimval][..., idx]
        if dimval != 'vcirc':
            values *= coef_acc

        return coords_grid[dimx][idx], coords_grid[dimy][idx], values, labels[dimx], labels[dimy], z_lim

    used = {}
    x, y, values, xlabel, ylabel, z_lim = get_xyz('x', 'y', 'z', 'cylphi')
    values_lims = used['aphi_2d'] = _fixed_lims(value_lims, 'aphi_2d', get_lims(values, False, make_symmetric=True))
    cax_label = f"$a_\phi$\n${z_lim[0]} < z < {z_lim[1]}$"
    if is_gaia:
        cax_label = f"$a_\phi\mathrm{{\>(km/(s\cdot Myr))}}$\n${z_lim[0]} < z < {z_lim[1]}$"
    plot_2dhist_custom(
        x, y, values, operation=np.mean,
        xlabel=xlabel, ylabel=ylabel,
        bins=bins, lims=[get_lims(x), get_lims(y)],
        fig=fig, ax=axs[0], cax=caxs[0], cmap=cmap, cax_orientation='horizontal', rotate_cax_label=False,
        cax_label=cax_label, vmin=values_lims[0], vmax=values_lims[1],
        cax_minor_auto_frequency=5
    )

    x, y, values, xlabel, ylabel, z_lim = get_xyz('x', 'y', 'z', 'vcirc')
    values_lims = used['vcirc_2d'] = _fixed_lims(value_lims, 'vcirc_2d', get_lims(values, False))
    cax_label = f"$v_\mathrm{{circ}}=\sqrt{{-Ra_R}}$\n${z_lim[0]} < z < {z_lim[1]}$"
    if is_gaia:
        cax_label = f"$v_\mathrm{{circ}}=\sqrt{{-Ra_R}}\mathrm{{\>(km/s)}}$\n${z_lim[0]} < z < {z_lim[1]}$"
    plot_2dhist_custom(
        x, y, values, operation=np.mean,
        xlabel=xlabel, ylabel=ylabel,
        bins=bins, lims=[get_lims(x), get_lims(y)],
        fig=fig, ax=axs[1], cax=caxs[1], cmap=CMAP, cax_orientation='horizontal', rotate_cax_label=False,
        cax_label=cax_label, vmin=values_lims[0], vmax=values_lims[1],
        cax_minor_auto_frequency=5
    )

    x, y, values, xlabel, ylabel, z_lim = get_xyz('cylR', 'z', 'y', 'z')
    values_lims = used['az_2d'] = _fixed_lims(value_lims, 'az_2d', get_lims(values, False, make_symmetric=True))
    cax_label = f"$a_z$\n${z_lim[0]} < y < {z_lim[1]}$"
    if is_gaia:
        cax_label = f"$a_z\mathrm{{\>(km/(s\cdot Myr))}}$\n${z_lim[0]} < y < {z_lim[1]}$"
    plot_2dhist_custom(
        x, y, values, operation=np.mean,
        xlabel=xlabel, ylabel=ylabel,
        bins=bins, lims=[get_lims(x), get_lims(y)],
        fig=fig, ax=axs[2], cax=caxs[2], cmap=cmap, cax_orientation='horizontal', rotate_cax_label=False,
        cax_label=cax_label, vmin=values_lims[0], vmax=values_lims[1],
        cax_minor_auto_frequency=5
    )

    for ax in axs:
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.set_box_aspect(1)

    if fig_dir is not None:
        for fmt in fig_fmt:
            fname = fig_dir / f'2d_acc_integrated.{fmt}'
            fig.savefig(fname, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    return {k: [float(x) for x in v] for k, v in used.items()}


def plot_2d_rho(coords_grid, rho_grid, r0, fig_dir=None, fig_fmt=('png',), is_gaia=True, value_lims=None):
    labels, _, _ = get_labels_and_keys(is_gaia)
    fig, all_axs = plt.subplots(
        2, 3, figsize=(9, 4), width_ratios=[1, 1, 1], height_ratios=[0.15, 3],
        layout='compressed'
    )
    axs = all_axs[1,:]
    caxs = all_axs[0,:]

    cmap = CMAP

    def get_xyz(dimx, dimy, dimz):
        z_lim = get_lims(coords_grid[dimz])
        w = z_lim[1] - z_lim[0]
        center = 0. if dimz == 'z' else np.mean(z_lim)
        z_lim = round(center-w/8, 3), round(center+w/8, 3)
        idx = (coords_grid[dimz] > z_lim[0]) & (coords_grid[dimz] < z_lim[1])

        return coords_grid[dimx][idx], coords_grid[dimy][idx], rho_grid[..., idx], labels[dimx], labels[dimy], z_lim

    cax_label = '$\\rho$'
    if is_gaia:
        cax_label += '$\mathrm{\,(M_\odot/pc^3)}$'
    bins = (161, 161)
    fixed = (value_lims['rho_2d'] if value_lims is not None and 'rho_2d' in value_lims
             else [RHO_LIMS_GAIA if is_gaia else None] * 3)
    used = []

    # Log scale: linear, most of the volume is the bottom colour. Bin means <= 0 in NEG.
    for i, (dims, thin) in enumerate([(('x', 'y', 'z'), 'z'), (('y', 'z', 'x'), 'x'), (('x', 'z', 'y'), 'y')]):
        x, y, values, xlabel, ylabel, z_lim = get_xyz(*dims)
        norm = _log_norm(values, fixed[i])
        used.append([float(norm.vmin), float(norm.vmax)])
        plot_2dhist_custom(
            x, y, values, operation=np.mean,
            xlabel=xlabel, ylabel=ylabel,
            bins=bins, lims=[get_lims(x), get_lims(y)],
            fig=fig, ax=axs[i], cax=caxs[i], cmap=cmap, cax_orientation='horizontal', rotate_cax_label=False,
            cax_label=cax_label + f', ${z_lim[0]} < {thin} < {z_lim[1]}$', norm=norm,
        )

    for ax in axs:
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.set_box_aspect(1)

    if fig_dir is not None:
        for fmt in fig_fmt:
            fname = fig_dir / f'2d_rho_integrated.{fmt}'
            fig.savefig(fname, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    return {'rho_2d': used}


def get_potential_dlnf_dt(phi_model, df_data, grad_key='dlnf_deta'):
    """d ln f/dt in the model's frame at the samples of `df_data`, zero for a stationary f:
    minus the CBE residual the fit penalises (`potential.cbe_residual`), on the gradients
    it was fitted to (`grad_key`; 'dlnp_deta' for a fit with ignore_nobs), with the ln n
    network's term, and the samples' θ or given force when the fit had them.

    The ln n network's term matters: taking dlnf_deta without it in a conditional fit, whose
    files hold dlnp there, draws -v.grad ln n as if it were non-stationarity: a z-v_z
    quadrupole, from the disc's vertical density fall-off.
    """
    from deeppot import potential
    eta, g = df_data['eta'], df_data[grad_key]
    return -potential.cbe_residual(phi_model, eta[:, :3], eta[:, 3:], g[:, :3], g[:, 3:],
                                   theta=df_data.get('theta'), force=df_data.get('force'))


def plot_dfdt_comparison(dlnf_dt, coords, dim1, dim2, grid_size=64, idx=None, fig_dir=None, fig_fmt=('png',), is_gaia=True):
    """The median of `dlnf_dt` (`get_potential_dlnf_dt`) in bins of (dim1, dim2), beside
    the sample counts."""
    labels, _, _ = get_labels_and_keys(is_gaia)

    if idx is None:
        idx = np.full(len(dlnf_dt), True)

    fig, (all_axs) = plt.subplots(
        2, 2,
        figsize=(7, 4.6),
        dpi=200,
        gridspec_kw=dict(width_ratios=[2,2], height_ratios=[0.1, 2]),
        layout='compressed'
    )
    axs = all_axs[1,:]
    caxs = all_axs[0,:]

    def get_coef_and_lims(dim):
        coef = 1
        is_spatial = True
        if '(km/s)' in labels[dim] and is_gaia:
            coef = 100
            is_spatial = False
        if 'v_{\phi}' in labels[dim]:
            coef *= -1
        lim = get_lims(coords[dim][idx] * coef, is_spatial)
        return coef, lim

    coef_x, xlim = get_coef_and_lims(dim1)
    coef_y, ylim = get_coef_and_lims(dim2)
    xmin, xmax = xlim
    ymin, ymax = ylim
    x_bins = np.linspace(xmin, xmax, grid_size)
    y_bins = np.linspace(ymin, ymax, grid_size)

    for ax in axs:
        ax.set_xlabel(labels[dim1])
        ax.set_box_aspect(1)
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    axs[0].set_ylabel(labels[dim2])
    axs[1].set_yticklabels([])

    conversion_coef = 1
    if is_gaia:
        conversion_coef = ((100*u.km/u.s/u.kpc).to(1/u.Myr)).value

    # CBE+rotating stationarity discrepancy
    statistic = ensemble_binned_statistic(
        coef_x * coords[dim1][idx], coef_y * coords[dim2][idx],
        conversion_coef * dlnf_dt[..., idx], np.median, [x_bins, y_bins])

    vmin, vmax = get_lims(statistic, False, make_symmetric=True)
    cmap = matplotlib.colormaps['RdYlBu'].with_extremes(bad='#dddcdb')
    im = axs[0].imshow(
        statistic.T, origin='lower', extent=(xmin, xmax, ymin, ymax), cmap=cmap,
        vmin=vmin, vmax=vmax, aspect='auto', rasterized=True, interpolation='none'
    )
    cb = fig.colorbar(im, cax=caxs[0], orientation='horizontal')
    cb.ax.xaxis.set_major_locator(ticker.MaxNLocator(5, symmetric=True))      # Myr^-1 labels are long
    cb.ax.xaxis.set_ticks_position('top')
    cb.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))

    title = 'Inverse timescale of non-stationarities\nmedian $\partial \ln f / \partial t$ in the frame'
    if is_gaia:
        title += ' ($\mathrm{Myr}^{-1}$)'
    caxs[0].set_title(title)

    # Number counts
    ret = binned_statistic_2d(
        coef_x * coords[dim1][idx], coef_y * coords[dim2][idx], values=np.ones(np.sum(idx)), statistic='count',
        bins=[x_bins, y_bins]
    )
    cmap = matplotlib.colormaps[CMAP].with_extremes(bad='#dddcdb')
    vmin, vmax = get_lims(ret.statistic[ret.statistic > 0], False, k=0.0)
    norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    im = axs[1].imshow(
        ret.statistic.T, origin='lower', extent=(xmin, xmax, ymin, ymax), cmap=cmap, norm=norm,
        aspect='auto', rasterized=True, interpolation='none'
    )
    cb = fig.colorbar(im, cax=caxs[1], orientation='horizontal')
    cb.ax.xaxis.set_ticks_position('top')
    caxs[1].set_title('Count')

    if fig_dir is not None:
        for fmt in fig_fmt:
            fname = fig_dir / f'2d_nonstationarities_{dim1}_{dim2}.{fmt}'
            fig.savefig(fname, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


# The experimental figures (`benchmark_potential(experimental=True)`) tile the plane around the
# Sun with 37 cuboids: squares of side r_out/4 (1 kpc for 4 kpc) centred on side * (i, j)
# with i^2 + j^2 <= 10. This adds one outer layer to the original 21-cell mosaic.
CUBOID_CELLS = [(i, j) for i in range(-3, 4) for j in range(-3, 4) if i*i + j*j <= 10]


from deeppot.plotting import cuboid_cells, cuboid_tessellation as _tessellation


def _save_tessellation(fig, im, cax, name, fig_dir, fig_fmt, symmetric=False):
    if im is None:       # Line profiles retain the same title position, without a colorbar.
        cax.set_axis_off()
    else:
        cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.ax.xaxis.set_ticks_position('top')
        if symmetric:
            cb.ax.xaxis.set_major_locator(ticker.MaxNLocator(5, symmetric=True))
        if not isinstance(im.norm, colors.LogNorm):
            cb.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        if '_std_' in name and not isinstance(im.norm, colors.LogNorm):
            # Tiny scatter otherwise adds an exponent above the ticks and moves the title.
            cb.ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
            cb.ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f'{v:.2g}'))
    if fig_dir is not None:
        for fmt in fig_fmt:
            fig.savefig(Path(fig_dir) / f'{name}.{fmt}', dpi=dpi)      # not cropped: see _tessellation
    plt.close(fig)


def _inner_ticks(lo, hi, n=4):
    """Round ticks between lo and hi, none near the ends, where touching panels' labels meet."""
    m = 0.1 * (hi - lo)
    return [t for t in ticker.MaxNLocator(n).tick_values(lo, hi) if lo + m < t < hi - m]


def _fractional_std(std, signal, signed=False):
    """Scatter / positive signal; for signed force use its magnitude, masking zeros.

    Force values within 0.1% of each cell's peak magnitude are numerically unstable
    denominators. Nonpositive densities are undefined, not positive relative errors.
    Exact zero scatter remains zero; display floors never enter this calculation.
    """
    den = np.abs(signal) if signed else np.asarray(signal)
    threshold = 1e-3*np.nanmax(den, axis=-1, keepdims=True) if signed else 0.
    out = np.full(np.shape(den), np.nan)
    np.divide(std, den, out=out, where=np.isfinite(den) & (den > threshold))
    return out


def _positive_log(values, norm):
    """Nonnegative scatter: zeros and small values use the display floor, NaNs stay."""
    return np.maximum(values, norm.vmin)


def plot_cuboids_z_vz(dlnf_dt, coords, r_out, grid_size=32, fig_dir=None, fig_fmt=('png',), is_gaia=True,
                       cell_size=None, other_dlnf_dt=None, only=None, dfdt_lims=None,
                       ensemble_median=False, statistics=None):
    """Phase-space projections in each cuboid of CUBOID_CELLS, |z| < r_out/4.

    Median d ln f/dt in z-v_z and v_R versus -v_phi, log counts in z-v_z, and linear counts
    in v_R versus -v_phi. Each projection uses common bins across the cuboids; the two
    non-stationarity maps share one colour scale. All four use
    the same flow samples; N counts the full cuboid, including the velocity tails outside
    the displayed limits. These cuboids hold fewer samples than the sphere used by
    `plot_dfdt_comparison`, so the bins are coarser here. Returns the shared d ln f/dt limits
    so the spatial map can use them too. Supply cylindrical velocities relative to the
    Galactic centre, using `utils.plot_coords(cylindrical_origin=..., cylindrical_vel_origin=...)`.
    `other_dlnf_dt` contains the other ensemble members at the SAME samples. Their sample
    standard deviation (ddof=1) is taken AFTER binning each member's median, never across
    the stars within a bin. `only` selects filenames to add without replacing earlier plots.
    `ensemble_median` uses the median across those member statistics as the signal.
    `statistics`, when a dict, receives the plotted members/bins for reproducibility.
    """
    labels, _, _ = get_labels_and_keys(is_gaia)
    side = r_out/4 if cell_size is None else float(cell_size)
    h = r_out/4                            # Vertical extent does not shrink with the cells.
    cells = cuboid_cells(r_out, side)
    v_coef = 100 if is_gaia else 1
    t_coef = ((100*u.km/u.s/u.kpc).to(1/u.Myr)).value if is_gaia else 1

    z, vz = coords['z'], v_coef * coords['vz']
    sel = [(np.abs(coords['x'] - i*side) < side/2) & (np.abs(coords['y'] - j*side) < side/2) & (np.abs(z) < h)
           for i, j in cells]
    union = np.any(sel, axis=0)
    z_bins = np.linspace(-h, h, grid_size)
    vz_bins = np.linspace(*get_lims(vz[union], False), grid_size)

    members = [dlnf_dt] + ([] if other_dlnf_dt is None else list(other_dlnf_dt))

    def medians(x, y, bins, values):
        return [binned_statistic_2d(x[s], y[s], t_coef * values[s], statistic='median',
                                    bins=bins).statistic.T if s.any()
                else np.full((grid_size - 1, grid_size - 1), np.nan) for s in sel]

    median_members = np.asarray([medians(z, vz, [z_bins, vz_bins], values) for values in members])
    median = np.median(median_members, axis=0) if ensemble_median else median_members[0]
    count = [np.histogram2d(z[s], vz[s], bins=[z_bins, vz_bins])[0].T for s in sel]
    vR, vT = v_coef * coords['cylvR'], -v_coef * coords['cylvT']
    vR_bins = np.linspace(*get_lims(vR[union], False), grid_size)
    vT_bins = np.linspace(*get_lims(vT[union], False), grid_size)
    count_vR_vT = [np.histogram2d(vR[s], vT[s], bins=[vR_bins, vT_bins])[0].T for s in sel]
    median_vR_vT_members = np.asarray([medians(vR, vT, [vR_bins, vT_bins], values) for values in members])
    median_vR_vT = np.median(median_vR_vT_members, axis=0) if ensemble_median else median_vR_vT_members[0]
    if statistics is not None:
        statistics.update(phase_z_vz_members=median_members, phase_vR_vphi_members=median_vR_vT_members,
                          phase_z_edges=z_bins, phase_vz_edges=vz_bins,
                          phase_vR_edges=vR_bins, phase_vphi_edges=vT_bins)

    vmin, vmax = (dfdt_lims if dfdt_lims is not None else
                  get_lims(np.concatenate([median.ravel(), median_vR_vT.ravel()]), False, make_symmetric=True))
    c = np.concatenate([n.ravel() for n in count])
    where = rf'cuboids with $\Delta x = \Delta y = {side:g}$' + (' kpc' if is_gaia else '')
    figures = [
        ('cuboids_1_dlnf_dt', median,
         r'Median $\partial \ln f / \partial t$ in the frame' + (r' ($\mathrm{Myr}^{-1}$)' if is_gaia else '') + f', {where}',
         dict(cmap=matplotlib.colormaps['RdYlBu'].with_extremes(bad='#dddcdb'), vmin=vmin, vmax=vmax),
         'z', 'vz', z_bins, vz_bins),
        ('cuboids_2_count', [np.where(n > 0, n, np.nan) for n in count], f'Samples per bin, {where}',
         dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad='#dddcdb'),
              norm=colors.LogNorm(*get_lims(c[c > 0], False, k=0.0))), 'z', 'vz', z_bins, vz_bins),
        ('cuboids_6_count_vR_vphi', count_vR_vT,
         r'Samples per $v_R$–$(-v_\phi)$ bin, ' + where + f', $|z| < {h:g}$' + (' kpc' if is_gaia else ''),
         dict(cmap=matplotlib.colormaps[CMAP], norm=colors.Normalize(0, np.max(count_vR_vT))),
         'cylvR', 'cylvT', vR_bins, vT_bins),
        ('cuboids_7_dlnf_dt_vR_vphi', median_vR_vT,
         r'Median $\partial \ln f / \partial t$ in $v_R$–$(-v_\phi)$'
         + (r' ($\mathrm{Myr}^{-1}$)' if is_gaia else '')
         + f', $|z| < {h:g}$' + (' kpc' if is_gaia else ''),
         dict(cmap=matplotlib.colormaps['RdYlBu'].with_extremes(bad='#dddcdb'), vmin=vmin, vmax=vmax),
         'cylvR', 'cylvT', vR_bins, vT_bins),
    ]
    if len(members) > 1:
        std_z = np.std(median_members, axis=0, ddof=1)
        std_v = np.std(median_vR_vT_members, axis=0, ddof=1)
        kw_std = dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad='#dddcdb'),
                      vmin=0, vmax=max(np.nanmax(std_z), np.nanmax(std_v), 1e-12))
        title = r'Ensemble std of binned median $\partial\ln f/\partial t$'
        title += (r' ($\mathrm{Myr}^{-1}$)' if is_gaia else '') + ', ddof=1'
        figures.extend([
            ('cuboids_11_std_dlnf_dt_z_vz', std_z, title, kw_std, 'z', 'vz', z_bins, vz_bins),
            ('cuboids_12_std_dlnf_dt_vR_vphi', std_v, title, kw_std, 'cylvR', 'cylvT', vR_bins, vT_bins),
        ])
    for name, maps, title, kw, dim1, dim2, x_bins, y_bins in figures:
        if only is not None and name not in only:
            continue
        if ensemble_median and name in ('cuboids_1_dlnf_dt', 'cuboids_7_dlnf_dt_vR_vphi'):
            title = title.replace('Median ', 'Ensemble median of binned ')
        fig, axs, cax, frame = _tessellation(title, side, is_gaia,
                                           panel_labels=(labels[dim1], labels[dim2]), r_out=r_out)
        extent = (x_bins[0], x_bins[-1], y_bins[0], y_bins[-1])
        for (i, j), m, s in zip(cells, maps, sel):
            ax = axs[i, j]
            im = ax.imshow(m, origin='lower', extent=extent, aspect='auto', interpolation='none', rasterized=True, **kw)
            t = ax.text(0.04, 0.96, f'$N = {s.sum():,}$',
                        transform=ax.transAxes, fontsize=max(6, 8*np.sqrt(side/(r_out/4))), va='top')
            t.set_bbox(dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))
            if dim1 == 'z':
                ax.xaxis.set_major_locator(ticker.FixedLocator([-h/2, 0, h/2]))
                ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.1 if is_gaia else h/10))
            else:
                ax.xaxis.set_major_locator(ticker.FixedLocator(_inner_ticks(x_bins[0], x_bins[-1])))
                ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(4))
            ax.yaxis.set_major_locator(ticker.FixedLocator(_inner_ticks(y_bins[0], y_bins[-1])))
            ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))
        _save_tessellation(fig, im, cax, name, fig_dir, fig_fmt,
                           symmetric=name in ('cuboids_1_dlnf_dt', 'cuboids_7_dlnf_dt_vR_vphi'))
    return vmin, vmax


def plot_cuboids_xy(phi_model, data_train, attrs, fname_mask, fig_dir=None, fig_fmt=('png',), is_gaia=True,
                    theta=None, rho_lims=None, conditional=False, n_bins=None, n_z=21,
                    dlnf_dt=None, coords=None, dfdt_lims=None, cell_size=None,
                    other_models=(), other_dlnf_dt=None, only=None, ensemble_median=False,
                    statistics=None, *, z_sun=None):
    """Maps of the plane on the panels of `plot_cuboids_z_vz`, to flip to from there: each panel
    outlines its own column on a continuous x-y map that fills the frame to +/- r_out,
    over |z| < r_out/8 (0.5 kpc for 4 kpc). Three: the observed stars (`data_train`) per bin,
    and the mean over the slab of rho and of the selection-function network (at `theta`,
    for a ln n(x, θ) one), on a grid of `n_bins` per column side and `n_z` levels in z, masked as the slices are. In a
    conditional fit the network is c / n_true(x), c unknown. `rho_lims` as the other density
    figures'. n_obs counts only observed stars inside the fit's mask and radial limits;
    bins outside its projected footprint are blank. With `dlnf_dt` and `coords`, also draw
    the median non-stationarity of the flow samples in x-y over the same slab. `dfdt_lims`
    can fix its colour scale to that of the phase-space figures.
    With `other_models`, also show sample standard deviations of the slab-averaged fields.
    A conditional correction has an arbitrary multiplicative constant: its ensemble plot
    first divides EACH member by its median on the common valid 3D slab grid. Both the
    reference correction and its scatter use this gauge. Scatter has its own log scale.
    `ensemble_median` reduces the member slab means, rather than selecting one member.
    Fractional scatter divides the std by this plotted signal (only where positive).
    No ensemble scatter is assigned to counts. `statistics` receives raw member maps.
    """
    r_out = attrs['r_out']
    side = r_out/4 if cell_size is None else float(cell_size)
    slab = r_out/8
    z_sun = (utils.DEFAULT_Z_SUN if is_gaia else 0.) if z_sun is None else z_sun
    if n_bins is None:
        n_bins = max(1, round(20*side/(r_out/4)))     # Keep the physical map resolution fixed.
    models = [phi_model, *other_models]
    unit = ' kpc' if is_gaia else ''
    edges = np.linspace(-r_out, r_out, round(2*r_out/side)*n_bins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    extent = (edges[0], edges[-1], edges[0], edges[-1])
    where = f'$|z| < {slab:g}${unit}'
    bad = '#dddcdb'

    # Maps are [y, x], as imshow takes them
    eta = np.asarray(data_train['eta'])
    s = ((np.abs(eta[:, 2]+z_sun) < slab)
         & utils.get_mask_eta(eta, fname_mask, r_min=attrs['r_in'], r_max=attrs['r_out'])[0])
    nobs = np.histogram2d(eta[s, 1], eta[s, 0], bins=[edges, edges])[0]

    Y, X, Z = np.meshgrid(centres, centres, np.linspace(-slab, slab, n_z), indexing='ij')
    q = np.stack([X, Y, Z-z_sun], axis=-1).reshape(-1, 3).astype('f4')
    ok = utils.get_mask_eta(q, fname_mask, r_min=attrs['r_in'], r_max=attrs['r_out'])[0]
    footprint = ok.reshape(X.shape).any(axis=2)
    nobs = np.where(footprint, nobs, np.nan)

    def slab_mean(values):
        v = np.full(len(q), np.nan)
        v[ok] = np.ravel(values)
        v = v.reshape(X.shape)
        n = np.isfinite(v).sum(axis=2)
        return np.where(n > 0, np.nansum(v, axis=2) / np.maximum(n, 1), np.nan)

    q_valid = q[ok]
    rho_members = np.asarray([slab_mean(utils.get_phi_values(model, q_valid, disable_tqdm=True,
                                                            convert_rho_to_msunpc3=is_gaia)[2]) for model in models])
    rho = np.median(rho_members, axis=0) if ensemble_median else rho_members[0]
    if statistics is not None:
        statistics.update(xy_rho_members=rho_members, xy_edges=edges, xy_nobs=nobs)
    rho_norm = _log_norm(rho, rho_lims if rho_lims is not None else (RHO_LIMS_GAIA if is_gaia else None))
    bin_size = f'({1000*side/n_bins:g} pc)$^2$' if is_gaia else ''
    figures = [
        ('cuboids_3_nobs', nobs, f'Observed stars per {bin_size} bin, {where}',
         dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad=bad), norm=colors.Normalize(0, np.nanmax(nobs)))),
        ('cuboids_4_rho', _for_log(np.ma.masked_invalid(rho), rho_norm),
         r'Mean $\rho$' + (r'$\mathrm{\,(M_\odot/pc^3)}$' if is_gaia else '') + f' over {where}, {NEG} $\\leq 0$',
         dict(cmap=matplotlib.colormaps[CMAP].with_extremes(under=NEG, bad=bad), norm=rho_norm)),
    ]
    if len(models) > 1:
        std = np.std(rho_members, axis=0, ddof=1)
        title = r'Ensemble std of slab mean $\rho$'
        title += (r' ($\mathrm{M_\odot\,pc^{-3}}$)' if is_gaia else '') + f', {where}, ddof=1'
        std_norm = _log_norm(std, RHO_STD_LIMS_GAIA if is_gaia else None)
        figures.append(('cuboids_13_std_rho_xy', _positive_log(std, std_norm), title,
                        dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad=bad),
                             norm=std_norm)))
        if ensemble_median:
            figures.append(('cuboids_20_fractional_std_rho_xy',
                            _positive_log(_fractional_std(std, rho), colors.LogNorm(*FRACTIONAL_STD_LIMS)),
                            r'Fractional scatter $s_\rho/\mathrm{median}_{ens}(\rho)$ of slab means, ' + where,
                            dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad=bad),
                                 norm=colors.LogNorm(*FRACTIONAL_STD_LIMS))))
    if phi_model.log_selection_function_model is not None:
        selfn_members, shape_members = [], []
        for model in models:
            values = utils.get_selfn_values(model, q_valid, disable_tqdm=True, theta=_at(theta, q_valid))[0]
            selfn_members.append(slab_mean(values))
            if conditional:
                values = values / np.median(values)
            shape_members.append(slab_mean(values))
        shape_members = np.asarray(shape_members)
        selfn = np.median(shape_members, axis=0) if ensemble_median else shape_members[0]
        selfn_norm = _log_norm(selfn, CORRECTION_LIMS_GAIA if conditional and is_gaia else None)
        if statistics is not None:
            statistics['xy_correction_members'] = shape_members
        title = f'Mean selection-function network over {where}'
        if conditional:
            title = rf'Mean normalized inverse tracer density $C\propto1/n_\mathrm{{true}}$, {where}'
        figures.append(('cuboids_5_selfn', selfn, title,
                        dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad=bad),
                             norm=selfn_norm)))
        if len(models) > 1:
            std = np.std(shape_members, axis=0, ddof=1)
            title = (r'Ensemble std $s_C$ of normalized inverse tracer density $C\propto1/n_\mathrm{true}$'
                     if conditional else 'Ensemble std of selection-function network, ddof=1')
            std_norm = _log_norm(std, CORRECTION_STD_LIMS_GAIA if conditional and is_gaia else None)
            figures.append(('cuboids_14_std_selfn_shape_xy', _positive_log(std, std_norm), title,
                            dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad=bad),
                                 norm=std_norm)))
            if ensemble_median:
                figures.append(('cuboids_21_fractional_std_selfn_shape_xy',
                                _positive_log(_fractional_std(std, selfn), colors.LogNorm(*FRACTIONAL_STD_LIMS)),
                                r'Fractional scatter $s_C/\mathrm{median}_{ens}(C)$, normalized inverse tracer density',
                                dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad=bad),
                                     norm=colors.LogNorm(*FRACTIONAL_STD_LIMS))))

    if dlnf_dt is not None and coords is not None:
        z_helio = coords['r']*coords['cth'] if 'cth' in coords and 'r' in coords else coords['z']
        eta_df = np.column_stack((coords['x'], coords['y'], z_helio))
        s = ((np.abs(z_helio+z_sun) < slab)
             & utils.get_mask_eta(eta_df, fname_mask, r_min=attrs['r_in'], r_max=attrs['r_out'])[0])
        t_coef = ((100*u.km/u.s/u.kpc).to(1/u.Myr)).value if is_gaia else 1
        members = [dlnf_dt] + ([] if other_dlnf_dt is None else list(other_dlnf_dt))
        residual_members = np.asarray([np.where(footprint,
            binned_statistic_2d(eta_df[s, 1], eta_df[s, 0], t_coef*values[s],
                                statistic='median', bins=[edges, edges]).statistic, np.nan) for values in members])
        residual = np.median(residual_members, axis=0) if ensemble_median else residual_members[0]
        if statistics is not None:
            statistics['xy_residual_members'] = residual_members
        vmin, vmax = (dfdt_lims if dfdt_lims is not None
                      else get_lims(residual, False, make_symmetric=True))
        title = r'Median $\partial \ln f / \partial t$ in the frame'
        title += (r' ($\mathrm{Myr}^{-1}$)' if is_gaia else '') + f', {where}'
        figures.append(('cuboids_8_dlnf_dt_xy', residual, title,
                        dict(cmap=matplotlib.colormaps['RdYlBu'].with_extremes(bad=bad), vmin=vmin, vmax=vmax)))
        if len(members) > 1:
            std = np.std(residual_members, axis=0, ddof=1)
            title = r'Ensemble std of binned median $\partial\ln f/\partial t$'
            title += (r' ($\mathrm{Myr}^{-1}$)' if is_gaia else '') + f', {where}, ddof=1'
            figures.append(('cuboids_15_std_dlnf_dt_xy', std, title,
                            dict(cmap=matplotlib.colormaps[CMAP].with_extremes(bad=bad),
                                 vmin=0, vmax=max(np.nanmax(std), 1e-12))))

    for name, m, title, kw in figures:
        if only is not None and name not in only:
            continue
        if ensemble_median and name in ('cuboids_4_rho', 'cuboids_5_selfn', 'cuboids_8_dlnf_dt_xy'):
            title = title.replace('Mean ', 'Ensemble median of slab mean ').replace('Median ', 'Ensemble median of binned ')
        fig, axs, cax, frame = _tessellation(title, side, is_gaia, r_out=r_out)
        im = frame.imshow(m, origin='lower', extent=extent, aspect='auto', interpolation='none', rasterized=True, **kw)
        for (i, j), ax in axs.items():
            ax.set_xlim((i - 0.5) * side, (i + 0.5) * side)
            ax.set_ylim((j - 0.5) * side, (j + 0.5) * side)
            ax.xaxis.set_major_locator(ticker.FixedLocator([i * side]))
            ax.yaxis.set_major_locator(ticker.FixedLocator([j * side]))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(side / 4))
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(side / 4))
        _save_tessellation(fig, im, cax, name, fig_dir, fig_fmt, symmetric=name == 'cuboids_8_dlnf_dt_xy')


def plot_cuboids_profiles(phi_model, attrs, fname_mask, fig_dir=None, fig_fmt=('png',), is_gaia=True,
                           n_xy=None, n_z=81, cell_size=None, other_models=(), only=None,
                           profile_lims=None, ensemble_median=False, statistics=None, *, z_sun=None):
    """Area-mean K_z(z) and rho(z) in each cuboid, on common, validity-masked grids.

    Both fields come from one evaluation of each potential. The grid has fixed physical
    x-y spacing when cell size changes; z always spans +/- r_out/4. No midplane symmetry
    or tracer-density weighting is imposed. With other ensemble members, sample standard
    deviations (ddof=1) are taken AFTER spatial averaging, giving scatter of the plotted
    profile rather than variation across locations within a cell. Non-positive mean rho
    is marked in magenta at the foot of the log axis; a masked profile has no markers.
    Scatter profiles have separate limits; density scatter and fractional scatter are log.
    With `ensemble_median`, signals are medians of the per-member area means. Fractional
    force scatter uses |signal| and masks near-zero denominators; rho must be positive.
    `profile_lims` can fix these limits between models; the used limits are returned.
    """
    r_out = attrs['r_out']
    side = r_out/4 if cell_size is None else float(cell_size)
    h = r_out/4
    z_sun = (utils.DEFAULT_Z_SUN if is_gaia else 0.) if z_sun is None else z_sun
    cells = cuboid_cells(r_out, side)
    if n_xy is None:
        n_xy = max(2, round(8*side/(r_out/4)))
    z = np.linspace(-h, h, n_z)
    offsets = ((np.arange(n_xy) + 0.5) / n_xy - 0.5) * side
    X, Y, Z = np.meshgrid(offsets, offsets, z, indexing='ij')
    local = np.stack([X, Y, Z-z_sun], axis=-1)
    q = np.stack([local + np.array([i*side, j*side, 0]) for i, j in cells])
    q = q.reshape(-1, 3).astype('f4')
    ok = utils.get_mask_eta(q, fname_mask, r_min=attrs['r_in'], r_max=r_out)[0]
    q_valid = q[ok]

    def area_mean(values):
        full = np.full(len(q), np.nan)
        full[ok] = values
        full = full.reshape(len(cells), n_xy*n_xy, n_z)
        n = np.isfinite(full).sum(axis=1)
        return np.where(n > 0, np.nansum(full, axis=1) / np.maximum(n, 1), np.nan)

    # Native accelerations are (100 km/s)^2/kpc; density conversion is handled by utils.
    coef = (1e4*u.km**2/u.s**2/u.kpc).to(u.km/u.s/u.Myr).value if is_gaia else 1
    force_members, rho_members = [], []
    for model in (phi_model, *other_models):
        _, acc, rho = utils.get_phi_values(model, q_valid, disable_tqdm=True,
                                           convert_rho_to_msunpc3=is_gaia)
        force_members.append(area_mean(coef*acc[:, 2]))
        rho_members.append(area_mean(rho))
    force_members, rho_members = np.asarray(force_members), np.asarray(rho_members)
    force = np.median(force_members, axis=0) if ensemble_median else force_members[0]
    rho = np.median(rho_members, axis=0) if ensemble_median else rho_members[0]
    if statistics is not None:
        statistics.update(profile_Kz_members=force_members, profile_rho_members=rho_members, profile_z=z)
    rho_norm = _log_norm(rho)
    limits = dict(Kz=get_lims(force, False, p=0, k=0.1, make_symmetric=True),
                  rho=RHO_Z_LIMS_GAIA if is_gaia else (0.8*rho_norm.vmin, 1.25*rho_norm.vmax))
    labels, _, _ = get_labels_and_keys(is_gaia)
    force_unit = r'\mathrm{\ (km\,s^{-1}\,Myr^{-1})}' if is_gaia else ''
    rho_unit = r'\mathrm{\ (M_\odot\,pc^{-3})}' if is_gaia else ''
    definition = r'$K_z\equiv-\partial\Phi/\partial z$'
    prefix = 'Ensemble median of area-mean ' if ensemble_median else 'Mean '
    force_title = prefix + '$K_z(z)$, with ' + definition + (f' ${force_unit}$' if is_gaia else '')
    figures = [
        ('cuboids_9_Kz', force, force_title, '$K_z' + force_unit + '$', 'Kz'),
        ('cuboids_10_rho_z', rho, prefix + '$\\rho(z)$'
         + (f' ${rho_unit}$' if is_gaia else '') + f', {NEG} $\\leq 0$', '$\\rho' + rho_unit + '$', 'rho'),
    ]
    if len(force_members) > 1:
        std_force, std_rho = (np.std(m, axis=0, ddof=1) for m in (force_members, rho_members))
        std_norm = _log_norm(std_rho, RHO_STD_LIMS_GAIA if is_gaia else None)
        limits.update(std_Kz=(0, max(1.1*np.nanmax(std_force), 1e-12)),
                      std_rho=(std_norm.vmin, std_norm.vmax), fractional=FRACTIONAL_STD_LIMS)
        figures.extend([
            ('cuboids_16_std_Kz', std_force,
             'Ensemble std of mean $K_z(z)$, ' + definition + (f' ${force_unit}$' if is_gaia else '')
             + ', ddof=1', '$s_{K_z}' + force_unit + '$', 'std_Kz'),
            ('cuboids_17_std_rho_z', std_rho,
             r'Ensemble std of mean $\rho(z)$' + (f' ${rho_unit}$' if is_gaia else '')
             + ', ddof=1', '$s_\\rho' + rho_unit + '$', 'std_rho'),
        ])
        if ensemble_median:
            figures.extend([
                ('cuboids_18_fractional_std_Kz', _fractional_std(std_force, force, signed=True),
                 r'Fractional scatter $s_{K_z}/|\mathrm{median}_{ens}(K_z)|$, ' + definition,
                 r'$s_{K_z}/|K_z|$', 'fractional_Kz'),
                ('cuboids_19_fractional_std_rho_z', _fractional_std(std_rho, rho),
                 r'Fractional scatter $s_\rho/\mathrm{median}_{ens}(\rho)$ of area-mean $\rho(z)$',
                 r'$s_\rho/\rho$', 'fractional_rho'),
            ])
    if profile_lims is not None:
        limits.update(profile_lims)
    for name, profiles, title, ylabel, kind in figures:
        if only is not None and name not in only:
            continue
        fractional = kind.startswith('fractional')
        log = kind not in ('Kz', 'std_Kz')
        ylim = limits['fractional' if fractional else kind]
        fig, axs, cax, frame = _tessellation(title, side, is_gaia,
                                            panel_labels=(labels['z'], ylabel), r_out=r_out)
        for ax, profile in zip(axs.values(), profiles):
            if log:
                ax.set_yscale('log')
                values = np.maximum(profile, ylim[0]) if kind != 'rho' else np.where(profile > 0, profile, np.nan)
                ax.plot(z, values, color='tab:blue', lw=1.4)
                nonpositive = np.isfinite(profile) & (profile <= 0) & (kind == 'rho')
                ax.scatter(z[nonpositive], np.full(nonpositive.sum(), ylim[0]*1.1),
                           marker='v', s=8, color=NEG, zorder=3)
                above = np.isfinite(profile) & (profile > ylim[1])
                ax.scatter(z[above], np.full(above.sum(), ylim[1]/1.05),
                           marker='^', s=5, color='tab:blue', zorder=3)
                ax.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=4))
                ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=(2, 5)))
                if fractional:
                    ax.axhline(1, color='0.6', lw=0.6, ls=':')
            else:
                ax.axhline(0, color='0.7', lw=0.6)
                ax.plot(z, profile, color='tab:blue', lw=1.4)
                ax.yaxis.set_major_locator(ticker.FixedLocator(_inner_ticks(*ylim)))
                ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))
                if '_std_' in name:
                    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f'{v:.2g}'))
            ax.axvline(0, color='0.7', lw=0.6)
            ax.set_xlim(-h, h)
            ax.set_ylim(ylim)
            ax.xaxis.set_major_locator(ticker.FixedLocator([-h/2, 0, h/2]))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.1 if is_gaia else h/10))
        _save_tessellation(fig, None, cax, name, fig_dir, fig_fmt)
    return limits


def plot_cuboids_Kz(phi_model, attrs, fname_mask, fig_dir=None, fig_fmt=('png',), is_gaia=True,
                     n_xy=None, n_z=81, cell_size=None, *, z_sun=None):
    """The K_z-only entry point; see `plot_cuboids_profiles` for the shared calculation."""
    return plot_cuboids_profiles(phi_model, attrs, fname_mask, fig_dir=fig_dir, fig_fmt=fig_fmt,
                                 is_gaia=is_gaia, n_xy=n_xy, n_z=n_z, cell_size=cell_size,
                                 only={'cuboids_9_Kz'}, z_sun=z_sun)


def create_grid(attrs_train, fname_mask, a_spacing=0.01):
    r_out = attrs_train['r_out']

    volume_total = 4/3*np.pi*(attrs_train['r_out']**3 - attrs_train['r_in']**3)
    print(f'Total volume: {volume_total:.2f} kpc^3')

    n_grid = int(volume_total / a_spacing**3)
    print(f'grid spacing: {1000*a_spacing:.3f} pc')
    print(f'Expected number of points inside the volume: {n_grid}')

    def centered_spacing(minv, maxv, step):
        # Makes it so 0 is always included as one of the center-points
        return np.concatenate([np.arange(-step, minv - 1e-9, step=-step)[::-1], np.arange(0, maxv + 1e-9, step=step)], axis=0)

    x_grid = centered_spacing(-r_out, r_out, step=a_spacing)
    y_grid = centered_spacing(-r_out, r_out, step=a_spacing)
    z_grid = centered_spacing(-r_out, r_out, step=a_spacing)
    print(len(x_grid), len(y_grid), len(z_grid))


    X_grid, Y_grid, Z_grid = np.meshgrid(x_grid, y_grid, z_grid, indexing='ij')

    q_grid = np.zeros(shape=(X_grid.size, 3), dtype='f4')
    q_grid[:,0] = X_grid.ravel()
    q_grid[:,1] = Y_grid.ravel()
    q_grid[:,2] = Z_grid.ravel()

    idx = (np.sum(q_grid[:,:3]**2, axis=1)**0.5 < r_out)
    print(f'Points inside the volume: {np.sum(idx)}')

    print('Evaluating the potential on uniformly spaced grid..')


    mask_grid = utils.get_mask_eta(q_grid, fname_mask, r_min=attrs_train['r_in'])[0]
    #mask_grid, _ = utils.mask_eta(q_grid, f'{dir_data}/mask_sph_400pc.h5', r_max=r_out) # Mask is True if a point is within volume of validity
    print(f'Grid volume before masking: {a_spacing**3*np.sum(idx):.4f} kpc^3')
    q_grid = q_grid[mask_grid]
    print(f'Grid volume after masking: {a_spacing**3*len(q_grid):.4f} kpc^3')
    return q_grid


def create_random_grid(attrs_train, fname_mask, n_points=100000, batch_size=-1, verbose=True, seed=None):
    """Random points inside the volume of `attrs_train` (and the mask). `seed` fixes them."""
    if batch_size == -1:
        batch_size = n_points
    r_out = attrs_train['r_out']
    r_in = attrs_train['r_in']

    volume_total = 4/3*np.pi*(attrs_train['r_out']**3 - attrs_train['r_in']**3)

    n_grid = n_points
    if verbose:
        print(f'Total volume: {volume_total:.2f} kpc^3')
        print(f'Generating {n_grid} random points inside the volume')

    rng = np.random.default_rng(seed)

    q_grids = []
    n_done = 0
    n_all = 0
    while n_done < n_grid:
        u = rng.random(batch_size)
        costheta = 2 * rng.random(batch_size) - 1
        phi = 2 * np.pi * rng.random(batch_size)

        theta = np.arccos(costheta)

        r = ((u * (r_out**3 - r_in**3)) + r_in**3)**(1/3)

        x_grid = r * np.sin(theta) * np.cos(phi)
        y_grid = r * np.sin(theta) * np.sin(phi)
        z_grid = r * np.cos(theta)

        q_grid = np.zeros(shape=(batch_size, 3), dtype='f4')
        q_grid[:,0] = x_grid
        q_grid[:,1] = y_grid
        q_grid[:,2] = z_grid

        if fname_mask is not None:
            mask_grid = utils.get_mask_eta(q_grid, fname_mask, r_min=r_in, r_max=r_out)[0]
            q_grid = q_grid[mask_grid]

        q_grids.append(q_grid)
        n_done += len(q_grid)
        n_all += batch_size

    q_grids = np.concatenate(q_grids, axis=0)
    if verbose:
        print(f'Random points generated. Points inside the volume: {len(q_grids)} out of {n_all} ({100*len(q_grids)/n_all:.2f}%)')
    return q_grids[:n_grid]


def truth_errors(phi, acc, rho, phi_true, acc_true, rho_true):
    """A potential against a known one, at the same points. Frame-free scalars.

    acceleration: median and RMS of |a - a_true| / |a_true|.
    density: median of |rho - rho_true| / rho_true, and the fraction of points where the
    model's density is negative.
    phi: RMS of (phi - phi_true) with its mean removed (a potential is defined up to a
    constant), divided by the spread of phi_true.
    """
    d_acc = np.linalg.norm(acc - acc_true, axis=1) / np.linalg.norm(acc_true, axis=1)
    d_rho = np.abs(rho - rho_true) / np.abs(rho_true)
    d_phi = (phi - phi_true) - np.mean(phi - phi_true)
    return {"acc_median_rel": float(np.median(d_acc)), "acc_rms_rel": float(np.sqrt(np.mean(d_acc ** 2))),
            "rho_median_rel": float(np.median(d_rho)), "rho_neg_frac": float(np.mean(rho < 0)),
            "phi_rms_over_spread": float(np.sqrt(np.mean(d_phi ** 2)) / np.std(phi_true)), "n_points": int(len(phi))}


def benchmark_potential(
    phi_model, loss_history, fname_mask, data_train, attrs_train, df_data,
    spherical_origin=(0.0, 0.0, 0.0), cylindrical_origin=None,
    fig_fmt=('png',), checkpoint_index=None, is_gaia=True,
    plot_ntrue=False, value_lims=None, *, save_dir, ignore_nobs=False, experimental=False,
    n_grid_points=1000000,
):
    """The standard figures of a potential, into `save_dir` (by convention `<stage>/members/Phi_<i>/` of the
    run's plot tree). `value_lims` fixes the limits of the plotted quantities (keys as the plot functions
    return them), so figures of different models compare. `ignore_nobs` as in the fit: the non-stationarities
    are then drawn from `dlnp_deta`. `experimental` is a deprecated alias for the numbered cuboids suite, drawn
    into `save_dir/cuboids`. Returns the limits used."""
    if checkpoint_index is None:
        checkpoint_index = phi_model.checkpoint_index
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    used = {}

    # Plot the loss
    utils.plot_loss(loss_history, save_dir / f'potential-{checkpoint_index}_loss.png', w=1)
    loss_history_noreg = {
        'train': loss_history['train_noreg'],
        'val': loss_history['val_noreg'],
        'lr': loss_history['lr'],
    }
    utils.plot_loss(loss_history_noreg, save_dir / f'potential-{checkpoint_index}_loss_noreg.png', w=1)

    # Calculate coords
    if cylindrical_origin is None:
        cylindrical_origin = (8.277, 0., -utils.DEFAULT_Z_SUN if is_gaia else 0.)
    z_sun = -cylindrical_origin[2]
    coords_df_eta = utils.plot_coords(df_data['eta'], spherical_origin, cylindrical_origin)

    # Plot of parameter evolution
    plot_potential_param_evolution(loss_history, save_dir, fig_fmt=fig_fmt)
    fs = phi_model.frameshift_model
    print(f"Frameshift parameters:\nomega={float(fs.omega):.4f}, r0={float(fs.r0):.4f}")
    print(f"v0=({float(fs.v0_x):.4f}, {float(fs.v0_y):.4f}, {float(fs.v0_z):.4f})")

    # ------------- Creating a randomized grid of points ----------------
    print("Generating a grid of potential values ...")
    # If attrs_train doesn't have outer and inner radii, then we set them here
    if 'r_out' not in attrs_train:
        attrs_train['r_out'] = np.percentile(np.sum(data_train['eta'][:,:3]**2, axis=1)**0.5, 99)
    if 'r_in' not in attrs_train:
        attrs_train['r_in'] = 0
    print(f"Using r_in={attrs_train['r_in']:.3f} kpc and r_out={attrs_train['r_out']:.3f} kpc for the grid")
    n_points = int(n_grid_points)
    fname = save_dir / f'potential_grid_points_{n_points}.npy'
    if fname.exists():
        print(f'Loading grid points from {fname}')
        q_grid = np.load(fname)
    else:
        print(f'Creating grid points and saving to {fname}')
        q_grid = create_random_grid(attrs_train, fname_mask, n_points=n_points, seed=0)
        np.save(fname, q_grid)
    coords_grid = utils.plot_coords(q_grid, spherical_origin, cylindrical_origin)
    phi_grid, acc_grid, rho_grid = utils.get_phi_values(phi_model, q_grid, convert_rho_to_msunpc3=is_gaia) # , fname=save_dir / 'potential_grid_values.npz')
    acc_components_grid = utils.calc_coords(q_grid, spherical_origin, cylindrical_origin, vector_field=acc_grid)
    r0 = cylindrical_origin[0]
    if r0 < 1e-8:
        r0 = 1
    has_selfn = phi_model.log_selection_function_model is not None

    # ------------- Plotting ----------------
    # A ln n(x, θ) network is drawn at a few θ, each in its own subdirectory. n(x | θ) is
    # fixed only up to a factor c(θ), so each is divided by its median over the grid.
    value_type = 'ntrue' if plot_ntrue else 'selfn'
    for tag, theta, suffix in (theta_levels(phi_model, df_data) if has_selfn else []):
        level_dir = save_dir / tag
        level_dir.mkdir(exist_ok=True)
        norm = 1.0
        if plot_ntrue:
            ref = utils.inner_sphere_grid()
            ref = ref[utils.get_mask_eta(ref, fname_mask, r_min=attrs_train['r_in'], r_max=attrs_train['r_out'])[0]]
            if len(ref) < 32:
                print('Skipping normalized n slices: insufficient inner-200-pc support')
                continue
            norm = float(np.median(utils.get_n_values(phi_model, ref, theta=_at(theta, ref), disable_tqdm=True)[0]))
            suffix += ' / inner-200-pc median'
        elif theta is not None:
            get_values = utils.get_n_values if plot_ntrue else utils.get_selfn_values
            norm = float(np.median(get_values(phi_model, q_grid, theta=_at(theta, q_grid))[0]))
        print(f"Plotting 2D histogram of {value_type} slices{suffix} ...")
        for dim1, dim2 in SLICE_PLANES:
            plot_2d_slices(phi_model, coords_grid, dim1, dim2, attrs_train, fig_dir=level_dir, fig_fmt=fig_fmt,
                           fname_mask=fname_mask, is_gaia=is_gaia, value_type=value_type,
                           theta=theta, norm=norm, title_suffix=suffix, z_sun=z_sun)

    # One density range for the slices and the integrated maps, unless the caller fixed theirs:
    # RHO_LIMS_GAIA for Gaia, else percentiles of the positive values on the grid.
    rho_pos = np.ravel(rho_grid)[np.ravel(rho_grid) > 0]
    rho_lims = (list(RHO_LIMS_GAIA) if is_gaia else
                [float(v) for v in np.percentile(rho_pos, RHO_PERCENTILES)] if rho_pos.size else None)
    if rho_lims is not None:
        rho_keys = ['rho_2d'] + [f'rho_slices_{a}_{b}' for a, b in SLICE_PLANES]
        value_lims = {**{k: [rho_lims] * 3 for k in rho_keys}, **(value_lims or {})}
        print(f"Density range: {value_lims['rho_2d'][0]} ({'fixed for Gaia' if is_gaia else f'percentiles {RHO_PERCENTILES}'}"
              f" gives {rho_lims[0]:.3g}-{rho_lims[1]:.3g}; limits the caller fixed take precedence)")

    print("Plotting 2D histogram of matter density slices ...")
    for dim1, dim2 in SLICE_PLANES:
        used.update(plot_2d_slices(phi_model, coords_grid, dim1, dim2, attrs_train, fig_dir=save_dir, fig_fmt=fig_fmt,
                                  fname_mask=fname_mask, is_gaia=is_gaia, value_type='rho', value_lims=value_lims,
                                  z_sun=z_sun))

    print("Plotting 2D integrated histograms of accelerations ...")
    used.update(plot_2d_acc(coords_grid, acc_components_grid, r0, fig_dir=save_dir, fig_fmt=fig_fmt, is_gaia=is_gaia, value_lims=value_lims))

    print("Plotting 2D integrated histograms of densities ...")
    used.update(plot_2d_rho(coords_grid, rho_grid, r0, fig_dir=save_dir, fig_fmt=fig_fmt, is_gaia=is_gaia, value_lims=value_lims))

    print("Plotting 2D marginals of non-stationarities ...")
    dlnf_dt = get_potential_dlnf_dt(phi_model, df_data, 'dlnp_deta' if ignore_nobs else 'dlnf_deta')
    # Make the plot for the innermost 50% of the radii
    idx = (np.sum(df_data['eta'][:,:3]**2, axis=1)**0.5 < 0.5 * attrs_train['r_out'])
    for dim1, dim2 in [('x', 'y'), ('z', 'vz'), ('cylvR', 'cylvT')]:
        plot_dfdt_comparison(dlnf_dt, coords_df_eta, dim1, dim2, grid_size=64, idx=idx, fig_dir=save_dir, fig_fmt=fig_fmt, is_gaia=is_gaia)

    if experimental:
        from deeppot.diagnostics import plot_legacy_cuboids
        print('The experimental flag now selects cuboids/; prefer python -m deeppot.diagnostics')
        plot_legacy_cuboids(phi_model, df_data, data_train, attrs_train, fname_mask,
                            save_dir/'cuboids', is_gaia, ignore_nobs, fig_fmt)

    return used
