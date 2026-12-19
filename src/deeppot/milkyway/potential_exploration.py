"""Exploratory tracer-density figures, drawn on request beside a run's potential tree.

    python -m deeppot.milkyway.potential_exploration --dust-dir <dustmaps data_dir>     # from the run directory
    python -m deeppot.milkyway.potential_exploration --density-3d
    python -m deeppot.milkyway.potential_exploration --rz-sweep
    python -m deeppot.milkyway.potential_exploration --potential-rz-sweep
    python -m deeppot.milkyway.potential_exploration --rz-zoom 1.1
    python -m deeppot.milkyway.potential_exploration --dust-dir <dustmaps data_dir> --smooth-dust 0.1

writes outputs/<source>/plots/potential_exploration/, which diagnostics never writes:

- n_x_y_dust_<map>.png: the n_x_y figure of clearpotential_projections, with the right panel the dust column of
  <map> (extinction integrated over z) through the same |z| < 0.1 kpc slab, survey mask and frame,
  on 20 pc pixels. Maps (galactic_context):
  edenhofer2023 (to 2 kpc) and decaps_bayestar19 (DECaPS in its footprint, Bayestar19 elsewhere).
- n_x_y_dust_<map>_smoothed.png: tracer overdensity and Gaussian-smoothed dust in the same layout.
- n_x_y_arms_Reid<year>.png: n_x_y unchanged, with Reid's arm loci drawn over n/n_axi.
- tomography/: n and n/n_axi in contiguous slabs about heights z above the Galactic plane, the n_x_y quadrature
  per slab, one n scale for all slabs; a frame per slab, a GIF of each, and contact sheets.
- density_3d/: translucent n isosurfaces with orbit and level-sweep GIFs; (ln R, phi) height slabs;
  vertical column density, mean height and dispersion; maps of iso-density height and thickness; and a
  fixed-azimuth R-z sweep. Use --rz-sweep to draw just the sweep and Cartesian vertical sections, or
  --potential-rz-sweep to draw the four mass-density and acceleration GIFs. Use --rz-zoom ZMAX
  for all five sweeps in a subfolder, with height limited to ±ZMAX kpc.

The n_normalization gauge matches the diagnostics. Projections are reduced per member before the ensemble
median. Isosurfaces trace the median of the normalized 3D fields.
"""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib import ticker

from deeppot import utils, diagnostics as D
from deeppot.milkyway import clearpotential_projections as P, galactic_context as G


def slab(models, valid, origin, factors, settings, radius, z_center, half_height, theta=None):
    """Per-member slab-mean n and n/n_axi about `z_center` above the Galactic plane."""
    r0, z_sun = origin[0], -origin[2]
    grid = P.projection_grid('x_y', radius, r0, int(settings.get('xy_bins', 128)), int(settings.get('slab_nodes', 16)),
                             valid, half_height, z_sun=z_sun, z_center=z_center)
    n = P.evaluate(models, grid, ['n'], origin, factors, theta)['n']
    return grid, n, P.axisymmetric_ratio(n, grid, r0, radius, int(settings.get('radial_bins', 64)))


def slab_title(z_center, half_height):
    if z_center == 0:
        return f'Slab projection: |z| < {half_height:g} kpc'
    return f'Slab projection: {z_center-half_height:+.3g} < z < {z_center+half_height:+.3g} kpc'


def contact_sheet(maps, grids, titles, r0, label, cmap, limits, log, boundaries, refinement, columns=6):
    rows = -(-len(maps)//columns)
    fig = plt.figure(figsize=(2.4*columns, 2.4*rows+.9))
    height = (2.4*rows)/(2.4*rows+.9)
    im = None
    for i, (values, grid, title) in enumerate(zip(maps, grids, titles)):
        r, c = divmod(i, columns)
        ax = fig.add_axes([.02+c*.96/columns, height*(1-(r+1)/rows)+.03, .85*.96/columns, .85*height/rows])
        dummy = fig.add_axes([0, 0, .01, .01])
        im = P._map(ax, dummy, fig, values, grid, label, cmap, limits, log=log, boundaries=boundaries,
                    color_refinement=refinement)
        dummy.remove()
        ax.set_box_aspect(1)
        ax.set(xlim=grid['edges'][0][[0, -1]], ylim=grid['edges'][1][[0, -1]], xticks=[], yticks=[])
        ax.scatter(0, 0, color='black', marker='*', s=8)
        ax.set_title(title.replace('Slab projection: ', ''), fontsize=7)
    cax = fig.add_axes([.25, height+.03, .5, .2/(2.4*rows+.9)])
    if log:
        ticks = 10.**np.arange(np.ceil(np.log10(limits[0])), np.floor(np.log10(limits[1]))+1)
        cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks)
        cb.set_ticklabels([rf'$10^{{{int(round(np.log10(t)))}}}$' for t in ticks])
    else:
        ticks = np.linspace(*limits, 11)
        cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks)
        cb.set_ticklabels([f'{t:g}' for t in ticks])
    cb.set_label(label)
    cax.xaxis.set_ticks_position('top')
    cax.xaxis.set_label_position('top')
    return fig


def dust_column(dust, valid, origin, radius, pixel, nodes):
    """Column through the shared midplane slab, requiring all supported nodes to have dust data."""
    reach = min(dust.reach, radius)
    bins = max(1, int(round(2*radius/pixel)))
    fine = P.projection_grid('x_y', radius, origin[0], bins, nodes, valid, .1, z_sun=-origin[2])
    values = np.full(len(fine['q']), np.nan)
    lookup = fine['support'] & (np.linalg.norm(fine['q'], axis=-1) < reach)
    values[lookup] = dust(fine['q'][lookup].astype(float))
    values = values.reshape(fine['shape'])
    weights = fine['weights']
    complete = ~np.any((weights > 0) & ~np.isfinite(values), axis=-1) & (weights.sum(axis=-1) > 0)
    field = np.where(complete, np.sum(np.where(weights > 0, values, 0.)*weights, axis=-1), np.nan)
    return field, fine, reach


def gaussian_dust_column(column, sigma_pixels):
    """Normalize over finite pixels and retain only supported output locations."""
    from scipy.ndimage import gaussian_filter

    finite = np.isfinite(column)
    mass = gaussian_filter(np.where(finite, column, 0.), sigma_pixels, mode='constant')
    coverage = gaussian_filter(finite.astype(float), sigma_pixels, mode='constant')
    return np.divide(mass, coverage, out=np.full_like(mass, np.nan), where=finite & (coverage >= .5))


def dust_panel(ax, cax, fig, field, grid, dust, limits, title, *, bayestar_to_ebv=None, sigma=None):
    ticks = [t for t in ticker.MaxNLocator(5).tick_values(*limits) if limits[0] <= t <= limits[1]]
    P._map(ax, cax, fig, field, grid, dust.column_label, 'Greys', limits, style='pixels', continuous=True,
           ticks=ticks)
    name = dust.short
    if bayestar_to_ebv is not None:
        name += rf' (Bayestar19 $\times$ {bayestar_to_ebv:g})'
    if sigma is not None:
        name += rf', Gaussian $\sigma={1000*sigma:g}$ pc'
    P._decorate(ax, grid, 0., f'{name}\n{title}')


def smoothed_dust_figure(ratio, grid, raw, smoothed, fine, dust, sigma, refinement, **kwargs):
    from scipy.interpolate import RegularGridInterpolator
    from scipy.stats import spearmanr

    good = smoothed[np.isfinite(smoothed)]
    raw_good = raw[np.isfinite(raw)]
    if not good.size:
        raise ValueError('No supported dust columns after smoothing')
    vmax = float(np.percentile(raw_good, 99.5))
    dust_at_tracers = RegularGridInterpolator((fine['y'][:, 0], fine['x'][0]), smoothed, bounds_error=False)(
        (grid['y'], grid['x']))
    matched = np.isfinite(ratio) & np.isfinite(dust_at_tracers)
    rank = None
    if matched.sum() > 2 and np.ptp(ratio[matched]) and np.ptp(dust_at_tracers[matched]):
        rank = float(spearmanr(ratio[matched], dust_at_tracers[matched]).statistic)

    title = slab_title(0., .1)
    fig, axs, caxs = P._axes(2)
    P._map(axs[0], caxs[0], fig, ratio, grid, r'$n/n_{\rm axi}$', 'coolwarm', (.5, 1.5),
           boundaries=P.ratio_boundaries(), color_refinement=refinement)
    P._decorate(axs[0], grid, 0., title)
    dust_panel(axs[1], caxs[1], fig, smoothed, fine, dust, (0., vmax), title, sigma=sigma, **kwargs)
    return fig, dict(dust_limits_mag=[0., vmax], tracer_limits=[.5, 1.5],
                     matched_tracer_pixels=int(matched.sum()), spearman=rank,
                     raw_dust_pixels=int(raw_good.size), smoothed_dust_pixels=int(good.size))


def read_exploration_metadata(metadata_file, base):
    if not metadata_file.exists():
        return None
    existing = json.loads(metadata_file.read_text())
    for key, value in base.items():
        if existing.get(key) != value:
            raise ValueError(f'Existing exploration metadata differs in {key}; choose a fresh --output-dir')
    return existing


def add_smoothed_dust(output, models, factors, valid, origin, paper, theta, base, args):
    keys = list(dict.fromkeys(filter(None, args.dust_maps.split(','))))
    if not keys:
        raise ValueError('--smooth-dust requires at least one map in --dust-maps')
    filenames = {key: f'n_x_y_dust_{key}_smoothed.png' for key in keys}
    for name in filenames.values():
        if (output/name).exists():
            raise FileExistsError(f'{output/name} exists; choose a fresh --output-dir')
    metadata_file = output/'metadata.json'
    read_exploration_metadata(metadata_file, base)
    radius = base['survey_radius']
    grid, _, ratios = slab(models, valid, origin, factors, paper, radius, 0., .1, theta)
    ratio = np.median(ratios, axis=0)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        pending = staging/'metadata.json'
        records = []
        for key, name in filenames.items():
            kwargs = dict(bayestar_to_ebv=args.bayestar_to_ebv) if key == 'decaps_bayestar19' else {}
            print(f'Querying the {key} midplane dust column', flush=True)
            dust = G.DUST_MAPS[key](args.dust_dir, **kwargs)
            raw, fine, reach = dust_column(dust, valid, origin, radius, args.dust_pixel,
                                           int(paper.get('slab_nodes', 16)))
            spacing = float(fine['edges'][0][1] - fine['edges'][0][0])
            smoothed = gaussian_dust_column(raw, args.smooth_dust/spacing)
            fig, details = smoothed_dust_figure(ratio, grid, raw, smoothed, fine, dust, args.smooth_dust,
                                               paper.get('n_xy_color_refinement', 4), **kwargs)
            fig.savefig(staging/name, dpi=200)
            plt.close(fig)
            record = dict(file=name, **details, **kwargs, dust_map=key, gaussian_sigma_kpc=args.smooth_dust,
                          dust_pixel_kpc=spacing, half_height_kpc=.1, reach_kpc=reach, min_kernel_coverage=.5,
                          preview=args.preview, dust_column_unit=dust.column_label,
                          dust_inputs=[dict(path=p, bytes=Path(p).stat().st_size) for p in dust.files],
                          definition='Left: tracer density relative to each member’s azimuthal mean. Right: '
                                     'dust column through the same midplane slab after mask-normalized planar '
                                     'Gaussian convolution. Retain originally supported pixels with at least '
                                     'half the kernel on valid dust. Spearman uses the shared footprint, '
                                     'with the convolved column bilinearly sampled at the tracer pixel centres.')
            utils.write_metadata(record, pending)
            records.append(json.loads(pending.read_text()))
        metadata = read_exploration_metadata(metadata_file, base)
        if metadata is None:
            metadata = dict(base, **{k: records[0][k] for k in ('saved_at', 'deeppot_version', 'deeppot_git_sha')})
        else:
            pending.chmod(metadata_file.stat().st_mode & 0o777)
        metadata.setdefault('files', []).extend(records)
        pending.write_text(json.dumps(metadata, indent=2))
        for name in filenames.values():
            (output/name).hardlink_to(staging/name)
        pending.replace(metadata_file)
    for name in filenames.values():
        print(f'Saved {name}', flush=True)


def add_density_3d(output, models, valid, origin, factors, theta, xy_bins, preview, base, sweep_only=None,
                   zmax=None):
    from deeppot.milkyway import tracer_density_exploration

    relative = Path('density_3d')
    if zmax is not None:
        relative /= f'zmax_{zmax:g}kpc'.replace('.', 'p')
    published = output/relative
    if published.exists() and (not sweep_only or preview):
        raise FileExistsError(f'{published} exists; choose a fresh --output-dir')
    metadata_file = output/'metadata.json'
    read_exploration_metadata(metadata_file, base)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)/relative
        staging.mkdir(parents=True)
        if zmax is not None:
            baseline_path = Path(f"outputs/{base['source']}/plots/potential_exploration/metadata.json")
            baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
            if baseline and any(baseline.get(key) != value for key, value in base.items()):
                baseline = None
            sweep = tracer_density_exploration.draw_zoomed_rz_sweeps(
                models, factors, valid, origin, base['survey_radius'], theta, preview, staging, zmax, baseline)
            metadata_key = f'vertical_sweep_{relative.name}'
        elif sweep_only == 'potential':
            sweep = tracer_density_exploration.draw_potential_rz_sweep(
                models, valid, origin, base['survey_radius'], preview, staging)
            metadata_key = 'potential_vertical_sweep'
        else:
            plotting_args = (models, factors, valid, origin, base['survey_radius'], theta, xy_bins, preview, staging)
            sweep = tracer_density_exploration.draw_rz_sweep(*plotting_args, redraw_cartesian=sweep_only == 'tracer')
            metadata_key = 'vertical_sweep'
        files = sweep.pop('files')
        info = {metadata_key: sweep}
        if not sweep_only:
            info.update(tracer_density_exploration.draw(*plotting_args))
            files.extend(info.pop('files'))
        pending = Path(tmp)/'metadata.json'
        if factors is not None:
            info['n_reference'] = factors.tolist()
        utils.write_metadata(dict(info, preview=preview), pending)
        stamped = json.loads(pending.read_text())
        metadata = read_exploration_metadata(metadata_file, base)
        if metadata is None:
            metadata = dict(base, **{k: stamped[k] for k in ('saved_at', 'deeppot_version', 'deeppot_git_sha')})
        else:
            pending.chmod(metadata_file.stat().st_mode & 0o777)
        replacements = {str(relative/entry['file']): entry for entry in files}
        recorded = {entry['file']: entry for entry in metadata.get('files', [])}
        recorded.update({path: {**entry, 'file': path} for path, entry in replacements.items()})
        metadata['files'] = list(recorded.values())
        if sweep_only:
            sweep = stamped.pop(metadata_key)
            metadata.setdefault('density_3d', {})[metadata_key] = dict(sweep, **stamped)
        else:
            metadata['density_3d'] = stamped
        pending.write_text(json.dumps(metadata, indent=2))
        published.parent.mkdir(parents=True, exist_ok=True)
        if sweep_only and published.exists():
            for entry in files:
                (staging/entry['file']).replace(published/entry['file'])
        else:
            staging.rename(published)
        pending.replace(metadata_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--source', default='bestfit')
    parser.add_argument('--output-dir', default='outputs/{source}/plots/potential_exploration')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--density-3d', action='store_true', help='Draw 3D tracer-density explorations')
    group.add_argument('--rz-sweep', action='store_true', help='Draw or redraw vertical density sections and azimuth sweep')
    group.add_argument('--potential-rz-sweep', action='store_true',
                       help='Draw mass density and acceleration azimuth sweeps as four GIFs')
    group.add_argument('--rz-zoom', type=float, metavar='ZMAX_KPC',
                       help='Draw all five azimuth sweep GIFs for heights between -ZMAX and +ZMAX')
    group.add_argument('--smooth-dust', type=float, metavar='SIGMA_KPC',
                       help='Compare the selected dust maps with tracer overdensity after Gaussian smoothing')
    parser.add_argument('--dust-dir', help="dustmaps data_dir holding edenhofer_2023/, bayestar/, decaps/")
    parser.add_argument('--dust-maps', default='edenhofer2023,decaps_bayestar19')
    parser.add_argument('--dust-pixel', type=float, default=.02, help='Dust panel pixel size (kpc)')
    parser.add_argument('--bayestar-to-ebv', type=float, default=.884, help='E(B-V) per Bayestar19 unit')
    parser.add_argument('--arms', default='2014,2019')
    parser.add_argument('--z-centers', default='-2:2.01:0.25', help='start:stop:step (kpc above the plane)')
    parser.add_argument('--tomography-half-height', type=float, default=.125)
    parser.add_argument('--preview', action='store_true', help='Coarse grids, for a smoke test')
    args = parser.parse_args(argv)
    density_mode = args.density_3d or args.rz_sweep or args.potential_rz_sweep or args.rz_zoom is not None
    if args.rz_zoom is not None and not (np.isfinite(args.rz_zoom) and args.rz_zoom > 0):
        parser.error('--rz-zoom requires a positive finite height')
    if not density_mode and args.dust_dir is None:
        parser.error('--dust-dir is required to draw dust figures')
    if args.smooth_dust is not None and not (np.isfinite(args.smooth_dust) and args.smooth_dust > 0):
        parser.error('--smooth-dust requires a positive finite Gaussian sigma')

    config = yaml.safe_load(Path(args.config).read_text())
    paths = D.source_paths(config, args.source)
    options = json.loads(Path(paths['options']).read_text())
    settings = dict(config.get('plots', {}))
    paper = dict(settings.get('clearpotential_projections', {}))
    if args.preview:
        paper.update(xy_bins=32, slab_nodes=4, radial_bins=12)
        args.dust_pixel = .05
    refinement = paper.get('n_xy_color_refinement', 4)
    output = Path(args.output_dir.format(source=args.source))
    if not density_mode and args.smooth_dust is None and output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} exists; choose a fresh --output-dir')

    from deeppot.potential import PotentialModel
    models = [PotentialModel.load(p, load_history=False)[0] for p in paths['potentials']]
    with h5py.File(paths['input_data']) as f:
        attrs = dict(f['eta'].attrs)
    attrs.setdefault('r_in', 0.)
    radius = float(attrs['r_out'])
    mask = config.get('potential_mask_file', config.get('mask_file'))
    valid = D.validity(mask, attrs)
    origin, _ = D.projection_geometry(settings, options, True)
    r0 = origin[0]
    theta = settings.get('theta')
    factors = None
    if not args.potential_rz_sweep:
        factors, _ = utils.tracer_reference(models, valid, settings.get('n_normalization'), theta, {})
    records, inputs = [], [paths['input_data'], *([mask] if mask else []), paths['options'], args.config]
    inputs += [str(Path(p)/f'potential-{m.checkpoint_index}_model.eqx') for p, m in zip(paths['potentials'], models)]
    inputs = list(dict.fromkeys(map(str, inputs)))
    base = dict(source=args.source, n_ensemble=len(models), survey_radius=radius, mask=mask,
                coordinate_origin=list(origin), z_sun=-origin[2], height_coordinate='z above the Galactic plane',
                n_normalization=settings.get('n_normalization'),
                inputs=[dict(path=p, sha256=utils.file_sha256(p)) for p in inputs])

    if density_mode:
        sweep_only = 'zoom' if args.rz_zoom is not None else 'potential' if args.potential_rz_sweep else (
            'tracer' if args.rz_sweep else None)
        add_density_3d(output, models, valid, origin, factors, theta, int(paper.get('xy_bins', 128))+1,
                       args.preview, base, sweep_only=sweep_only, zmax=args.rz_zoom)
        return
    if args.smooth_dust is not None:
        add_smoothed_dust(output, models, factors, valid, origin, paper, theta, base, args)
        return
    (output/'tomography'/'gifs').mkdir(parents=True, exist_ok=True)

    def save(fig, name, note, **extra):
        fig.savefig(output/name, dpi=200)
        plt.close(fig)
        records.append(dict(file=name, definition=note, **extra))
        print('Saved potential_exploration/'+name, flush=True)

    grid, n, ratio = slab(models, valid, origin, factors, paper, radius, 0., .1, theta)
    title = slab_title(0., .1)
    dust_files = []
    for key in filter(None, args.dust_maps.split(',')):
        kwargs = dict(bayestar_to_ebv=args.bayestar_to_ebv) if key == 'decaps_bayestar19' else {}
        dust = G.DUST_MAPS[key](args.dust_dir, **kwargs)
        dust_files += dust.files
        # The dust column through the slab, as in Edenhofer et al.'s Fig. (linear grey): its own fine pixels, since
        # the clouds are tens of pc and the n grid's ~100 pc pixels alias them into speckle. Same slab, survey mask and
        # frame as the n panels, so the figures flip without a change of zoom; the map is looked up only within its reach.
        field, fine, reach = dust_column(dust, valid, origin, radius, args.dust_pixel, int(paper.get('slab_nodes', 16)))
        finite = field[np.isfinite(field)]
        limits = (0., float(np.percentile(finite, 99.5))) if len(finite) else (0., 1.)
        fig, axs, caxs = P.n_xy_figure(n, None, grid, r0, title, refinement)
        dust_panel(axs[1], caxs[1], fig, field, fine, dust, limits, title, **kwargs)
        save(fig, f'n_x_y_dust_{key}.png', 'Left: n_x_y left panel. Right: the dust column (mag) through the same '
             f'|z| < 0.1 kpc slab and survey mask, integral of the extinction density over z, in the n_x_y frame; the '
             f'map is read within {reach:g} kpc of the Sun, on {1000*args.dust_pixel:g} pc pixels; blank where any node '
             'of the column has no (reliable) map value; linear, 0 to the 99.5th percentile', dust_map=key, limits=limits,
             reach=reach, dust_pixel=args.dust_pixel,
             finite_pixels=int(np.isfinite(field).sum()), **kwargs)
    for year in filter(None, args.arms.split(',')):
        fig, axs, caxs = P.n_xy_figure(n, ratio, grid, r0, title, refinement)
        r_sun = G.draw_arms(axs[1], year, radius, color='black')
        axs[1].text(.97, .03, f'Reid {year} arms, R0={r_sun:g} kpc\ndashed: extrapolated', transform=axs[1].transAxes,
                    ha='right', va='bottom', fontsize=7, bbox=dict(facecolor='white', alpha=.7, edgecolor='none'))
        save(fig, f'n_x_y_arms_Reid{year}.png', f'n_x_y with the Reid {year} Table 2 arm loci over n/n_axi (published '
             'solar radius, Sun-centred; solid within the maser azimuths, dashed extrapolation)')

    start, stop, step = map(float, args.z_centers.split(':'))
    centers = [round(z, 6) for z in np.arange(start, stop, step)]
    if args.preview:
        centers = centers[::max(1, len(centers)//3)]
    h = args.tomography_half_height
    slabs = [slab(models, valid, origin, factors, paper, radius, z, h, theta) for z in centers]
    keep = [i for i, (g, _, _) in enumerate(slabs) if g['support'].any()]
    centers, slabs = [centers[i] for i in keep], [slabs[i] for i in keep]
    medians = [np.median(v, axis=0) for _, v, _ in slabs]
    positive = np.concatenate([m[np.isfinite(m) & (m > 0)] for m in medians])
    n_limits = tuple(float(x) for x in np.percentile(positive, [.5, 99.5]))
    frames = {'n_x_y': []}
    for i, (z, (g, v, rt)) in enumerate(zip(centers, slabs)):
        fig, _, _ = P.n_xy_figure(v, rt, g, r0, slab_title(z, h), refinement, n_limits)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=200)
        plt.close(fig)
        name = f'tomography/n_x_y_{i:02d}.png'
        (output/name).write_bytes(buf.getvalue())
        frames['n_x_y'].append(buf.getvalue())
        records.append(dict(file=name, z_center=z, half_height=h))
        print('Saved potential_exploration/'+name, flush=True)
    from deeppot.projections import gif
    gif(frames['n_x_y'], output/'tomography'/'gifs'/'n_x_y.gif', ms=600)
    titles = [slab_title(z, h) for z in centers]
    grids = [g for g, _, _ in slabs]
    save(contact_sheet(medians, grids, titles, r0, '$n$ (arbitrary units)', 'viridis', n_limits, True, None,
                       refinement), 'tomography/n_x_y_sheet.png', 'Slab-mean n at each height, one scale')
    save(contact_sheet([np.median(rt, axis=0) for _, _, rt in slabs], grids, titles, r0, r'$n/n_{\rm axi}$',
                       'coolwarm', (.5, 1.5), False, P.ratio_boundaries(), refinement),
         'tomography/n_over_axi_x_y_sheet.png', 'n/n_axi at each height; n_axi is each slab\'s own annular mean')

    utils.write_metadata(dict(base, preview=args.preview,
        tomography=dict(z_centers=centers, half_height=h, n_limits=n_limits),
        settings=paper, files=records,
        dust_files=[dict(path=p, bytes=Path(p).stat().st_size) for p in dust_files],
        reduction='per-member slab means and ratios, then ensemble median'), output/'metadata.json')


if __name__ == '__main__':
    main()
