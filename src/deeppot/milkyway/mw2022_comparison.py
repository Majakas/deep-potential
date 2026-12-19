"""Matched survey projections of fitted potentials and fixed MilkyWayPotential2022.

`plot_suite`'s `reference` replaces MW2022 by any potential in the library's heliocentric
coordinates (a PotentialModel or Phi callable, e.g. a fitted `parametric_potential`), which
is evaluated where it stands, with no z_sun shift.

`settings['rz_zoom']` (kpc) adds the R-z figures again over |z| <= rz_zoom only, as `<q>_R_z_zoom_<z>kpc.png`.
`label` names the fitted side; with one model the maps are that model's, not an ensemble median.

Ratios divide projected quantities, per member, before the ensemble median.
Reference accelerations/densities use the same volume nodes and mask. Its solar
height offset follows the paper suite. Near-zero denominators are unsupported,
particularly near the a_z sign reversal; no epsilon is added to change a ratio.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

from deeppot import utils
from deeppot.milkyway import clearpotential_projections as paper
from deeppot.milkyway.reference_potentials import MWReferencePotential


def projected_ratios(members, reference, floor):
    reference = np.asarray(reference)
    ok = np.isfinite(reference) & (np.abs(reference) > floor)
    return np.divide(members, reference, out=np.full_like(members, np.nan, dtype=float), where=ok)


def reference_fields(grid, quantities, origin, z_sun):
    shifted = {**grid, 'q': grid['q'].copy()}
    shifted['q'][:, 2] += z_sun
    return {k: v[0] for k,v in paper.evaluate(
        [MWReferencePotential('MilkyWayPotential2022', r0=origin[0])], shifted,
        quantities, origin, None).items()}


def density_map(ax, cax, fig, values, grid):
    """Logarithmic positive bands; magenta makes nonpositive density visible."""
    levels = np.geomspace(1e-4, 1., 17)
    cmap = plt.get_cmap('viridis').resampled(16).with_extremes(under='magenta')
    im = ax.contourf(grid['x'], grid['y'], np.ma.masked_invalid(values), levels=levels,
                     norm=colors.BoundaryNorm(levels, cmap.N), cmap=cmap,
                     corner_mask=False, extend='both')
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[1e-4, 1e-3, .01, .1, 1.])
    cax.xaxis.set_ticks_position('top'); cax.xaxis.set_label_position('top')
    cb.set_label(r'$\rho$ (M$_\odot$/pc$^3$)')


def plot_suite(models, attrs, valid, origin, output, settings=None, reference=None, reference_label='MW2022',
               label='Ours'):
    """a_R/a_z/rho in R-z; a_R and rho in XY (two rho slab thicknesses); optionally a zoomed R-z.

    `reference` (heliocentric, see the module docstring) and `reference_label` replace
    MW2022 and its label; None keeps MW2022. `label` names `models`.
    """
    settings = settings or {}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    radius = float(attrs['r_out'])
    records = []
    z_sun = float(settings.get('z_sun', -origin[2] or settings.get('reference_z_sun', utils.DEFAULT_Z_SUN)))
    acceleration_floor = float(settings.get('acceleration_ratio_floor', .05))
    density_floor = float(settings.get('density_ratio_floor', 1e-5))
    if acceleration_floor <= 0 or density_floor <= 0:
        raise ValueError('Comparison denominator floors must be positive')
    specifications = [('R_z', None, None, ['a_R', 'a_z', 'rho']),
                      ('x_y', .05, None, ['a_R', 'rho']), ('x_y', .2, None, ['rho'])]
    if settings.get('rz_zoom'):
        specifications.append(('R_z', None, float(settings['rz_zoom']), ['a_R', 'a_z', 'rho']))
    ensemble = len(models) > 1
    for kind, height, z_max, quantities in specifications:
        grid = paper.projection_grid(kind, radius, origin[0],
            int(settings.get('rz_bins' if kind == 'R_z' else 'xy_bins', 128)),
            int(settings.get('azimuth_nodes' if kind == 'R_z' else 'slab_nodes', 24 if kind == 'R_z' else 16)),
            valid, height, z_sun=z_sun, z_max=z_max)
        ours = paper.evaluate(models, grid, quantities, origin, None)
        if reference is None:
            ref_fields = reference_fields(grid, quantities, origin, z_sun)
        else:
            ref_fields = {k: v[0] for k, v in paper.evaluate([reference], grid, quantities, origin, None).items()}
        for quantity in quantities:
            data = ours[quantity]
            ref = ref_fields[quantity]
            floor = density_floor if quantity == 'rho' else acceleration_floor
            ratio = projected_ratios(data, ref, floor)
            fig, axs, caxs = paper._axes(3)
            description = ('Azimuthal projection' if kind == 'R_z' else f'Slab mean: |z| < {height:g} kpc')
            for i, values in enumerate((np.median(data, axis=0), ref)):
                if quantity == 'rho':
                    density_map(axs[i], caxs[i], fig, values, grid)
                else:
                    idx = 0 if quantity == 'a_R' else 2
                    paper._map(axs[i], caxs[i], fig, values, grid,
                        ('$a_R$' if idx == 0 else '$a_z$')+' (mm/s/yr)',
                        paper.ACC_CMAPS[idx], paper.ACC_LIMITS[idx],
                        boundaries=paper.acceleration_boundaries(quantity, kind))
                title = (f'{label}: ensemble median' if ensemble else label) if i == 0 else reference_label
                paper._decorate(axs[i], grid, origin[0], title+'\n'+description)
            ratio_limits = (0., 2.) if quantity == 'rho' and kind == 'R_z' else (.5, 1.5)
            paper._map(axs[2], caxs[2], fig, np.median(ratio, axis=0), grid, f'{label} / {reference_label}',
                       'coolwarm', ratio_limits, continuous=True)
            paper._decorate(axs[2], grid, origin[0], ('Per-member ratio, then median' if ensemble else 'Ratio')+'\n'+description)
            suffix = ('' if height is None else '_zmax_'+f'{height:g}'.replace('.', 'p')+'kpc') + \
                ('' if z_max is None else '_zoom_'+f'{z_max:g}'.replace('.', 'p')+'kpc')
            filename = quantity+'_'+kind+suffix+'.png'
            fig.savefig(output/filename, dpi=200)
            plt.close(fig)
            records.append(dict(file=filename, quantity=quantity, projection=kind,
                slab_half_height=height, z_max=z_max, denominator_floor=floor,
                denominator_units='Msun/pc^3' if quantity == 'rho' else 'mm/s/yr',
                masked_reference_pixels=int((~np.isfinite(ref) | (np.abs(ref) <= floor)).sum()),
                ratio_limits=ratio_limits, ratio_colorbar='continuous',
                definition='Matched per-member volume mean, then median; ratio of projected quantities',
                reference='MilkyWayPotential2022' if reference is None else reference_label,
                reference_z_sun=z_sun if reference is None else None))
            print('Saved mw2022_comparison/'+filename, flush=True)
    return records
