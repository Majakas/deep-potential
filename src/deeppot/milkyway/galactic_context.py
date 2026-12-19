"""Zhang24 dust and published spiral loci on the potential figures' local XY frame.

Dust shell lookup follows the authors' example_query.py, using AV_map_diff in
mag/kpc and AV_map_int in mag, not a numerical derivative of the integrated map.
https://zenodo.org/records/11394477
Spirals: the Reid et al. tables of `deeppot.milkyway.literature` (as every published value this module
draws: the warp of `warp_height` too). Solid lines cover the tabulated maser azimuths;
dashes are explicit extrapolations. Each retains its published solar radius so
the Sun-centred positions are compared without silently rescaling an arm model.

`Edenhofer23` and `DECaPSBayestar` read the dustmaps package's maps (its data_dir) and return
the differential extinction along each sightline in mag/kpc, blank where a map has no
reliable value. Edenhofer et al. (2023) is in E of Zhang, Green & Rix (2023), its native
density. DECaPS (Zucker et al. 2025) is in E(B-V); Bayestar19 (Green et al. 2019) is in an
arbitrary unit, put on E(B-V) by `bayestar_to_ebv` (0.884, an assumption the figures state).
dustmaps' own recipe joins them: DECaPS south of dec = -30 deg, Bayestar19 north of it.
Neither cumulative map is differentiated numerically beyond its own distance-modulus bins:
the density is the bin's slope, E(DM+h)-E(DM-h) over the distance it spans.
"""
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from astropy_healpix import HEALPix
from astropy import units as u

from deeppot import utils

# Published values (the arms, the warp, the bar, pattern speeds, rotation curves, K_z) live in deeppot.milkyway.literature,
# their one home; the names are kept here for the code that read them from this module.
from deeppot.milkyway.literature import ARMS, WARPS, BAR, PATTERN_SPEEDS, WARP_PRECESSION, ROTATION_CURVES, KZ_LOCAL  # noqa: F401

ARM_COLORS = dict(zip(('Scutum', 'Sagittarius', 'Local', 'Perseus', 'Outer', 'Norma', '3-kpc'),
                      ('#0072B2', '#CC79A7', '#009E73', '#D55E00', '#E69F00', '#882255', '#666666')))


def draw_arms(ax, year, radius, color=None, labels=True):
    """Reid `year` arm loci inside `radius` of the Sun: solid over the maser azimuths, dashed beyond.
    One `color` for every arm (an overlay on a coloured map), or ARM_COLORS when None."""
    r_sun, arms = ARMS[year]
    for row in arms:
        beta = np.linspace(-90., 130., 4000)
        x, y = spiral_xy(beta, row, r_sun)
        in_sphere = x*x+y*y < radius*radius
        observed = (beta >= row[1]) & (beta <= row[2])
        c = color or ARM_COLORS[row[0]]
        for support, style in ((observed, '-'), (~observed, '--')):
            use = in_sphere & support
            ax.plot(np.where(use, x, np.nan), np.where(use, y, np.nan), style, color=c, lw=1.5)
        if labels and in_sphere.any():
            idx = np.flatnonzero(in_sphere)[len(np.flatnonzero(in_sphere))//2]
            ax.text(x[idx], y[idx], row[0], color=c, fontsize=7,
                    bbox=dict(facecolor='white', alpha=.7, edgecolor='none'))
    return r_sun


def spiral_xy(beta_deg, row, solar_radius):
    """Local x points toward GC, y toward l=90; beta increases with rotation."""
    _, _, _, beta0, radius, before, after = row
    beta = np.deg2rad(beta_deg)
    pitch = np.deg2rad(np.where(np.asarray(beta_deg) <= beta0, before, after))
    R = radius*np.exp(-(beta-np.deg2rad(beta0))*np.tan(pitch))
    return solar_radius-R*np.cos(beta), R*np.sin(beta)


def warp_height(R, phi, model='tasso2026', offset=True):
    """Height of a published warped mid-plane (kpc) at Galactocentric radius R (kpc) and azimuth phi (radians, the
    repo's right-handed phi: the Sun at pi, the disk turning towards decreasing phi).

    The height is measured as the paper measures it, from the plane b = 0 through the Sun, so the Sun's own height
    above the local mid-plane is -warp_height(r_sun, pi). `offset=False` leaves out the constant z_off and keeps the
    warp alone. R is taken as given: the model's own solar radius (`WARPS[model]['r_sun']`) is not rescaled."""
    w = WARPS[model]
    R, phi = np.asarray(R, float), np.asarray(phi, float)
    amplitude = w['h12']*(np.maximum(R-w['R_w'], 0.)/(12.-w['R_w']))**w['alpha']
    nodes = w['lon']+w.get('beta', 0.)*np.maximum(R-w.get('R_t', np.inf), 0.)
    return amplitude*np.sin(np.pi-phi-np.deg2rad(nodes))+(w['z_off'] if offset else 0.)




class Zhang24:
    """Saved shell/HEALPix map lookup; no extrapolation and no replacement of NaNs."""
    def __init__(self, path, resolution=256):
        with h5py.File(path) as f:
            group = f[f'map_{resolution}']
            self.distance = f['distance_bins'][:]
            order = group['hp_order'][()]
            if isinstance(order, bytes):
                order = order.decode()
            self.hp = HEALPix(nside=int(group['nside'][()]), order=order)
            self.maps = {key: group[key][:] for key in ('AV_map_diff', 'AV_map_int')}

    def __call__(self, q, field):
        lon, lat, radius = utils.galactic_lon_lat(q)
        shell = np.searchsorted(self.distance, radius, side='right')-1
        ok = (radius > 0) & (radius < self.distance[-1]) & (shell >= 0)
        result = np.full(len(q), np.nan)
        pix = self.hp.lonlat_to_healpix(lon[ok]*u.deg, lat[ok]*u.deg)
        result[ok] = self.maps[field][shell[ok], pix]
        return result


def _sky(q):
    from astropy.coordinates import SkyCoord
    lon, lat, radius = utils.galactic_lon_lat(q)
    return SkyCoord(l=lon*u.deg, b=lat*u.deg, distance=radius*u.kpc, frame='galactic'), radius


class Edenhofer23:
    """Edenhofer et al. (2023) mean extinction density, E_ZGR23 per kpc; blank outside its distance range."""
    label = r'$\mathrm{d}E_{\rm ZGR23}/\mathrm{d}s$ (mag/kpc)'
    name = 'Edenhofer et al. (2023)'
    short = 'Edenhofer+2023'
    reach = 2.   # kpc: the flavour's outer distance; the dust panel is drawn to here
    column_label = r'Dust column $E_{\rm ZGR23}$ (mag)'

    FILES = {'main': 'mean_and_std_healpix.fits',
             'less_data_but_2kpc': 'validation_with_less_data_but_2kpc_mean_and_std_healpix.fits'}

    def __init__(self, data_dir, flavor='less_data_but_2kpc'):
        from dustmaps.edenhofer2023 import Edenhofer2023Query
        self.files = [str(Path(data_dir)/'edenhofer_2023'/self.FILES[flavor])]
        self.query = Edenhofer2023Query(map_fname=self.files[0], flavor=flavor, integrated=False)
        self.flavor = flavor

    def __call__(self, q):
        coords, radius = _sky(q)
        values = np.asarray(self.query.query(coords, mode='mean'), dtype=float)*1000.
        return values


class DECaPSBayestar:
    """DECaPS within its footprint (239 < l < 366 deg, |b| < 10 deg), Bayestar19 elsewhere (it stops at dec -30 deg),
    E(B-V) per kpc from each map's cumulative reddening at DM +- h; a point is blank unless both ends lie within the
    sightline's reliable distances. DECaPS is in E(B-V); Bayestar19 is in an arbitrary unit, times bayestar_to_ebv
    (0.884, Green et al. 2019 and the dustmaps docs). `prefer='bayestar'` turns the choice round where the two overlap:
    Bayestar19 wherever it has a reliable value, DECaPS for the rest of its footprint. `keep_near=True` keeps a map's
    values short of a sightline's reliable range (nearer than its first stars) and blanks only beyond it: both maps
    start at DM 4 (63 pc), and there the profile is the map's prior under the reddening of the first stars, so the
    column to them is measured and its distribution along the sightline is not. `reliable_only=False` blanks nothing
    for the flags: the choice of map is the same (with `prefer='bayestar'`, Bayestar19 where reliable, then DECaPS in its
    footprint, reliable or not), and a point still blank takes Bayestar19's value whatever its flags (a test of the cut).
    After a call, `source` says which map gave each point (0 none, 1 Bayestar19, 2 DECaPS) and
    `reliable` which passed the cut (both ends reliable, `keep_near` included)."""
    label = r'$\mathrm{d}E(B-V)/\mathrm{d}s$ (mag/kpc)'
    name = 'DECaPS (Zucker+2025) + Bayestar19 (Green+2019)'
    short = 'DECaPS + Bayestar19'
    reach = 8.   # kpc: no cut inside a 6 kpc frame; the reliable distances blank the rest
    column_label = r'Dust column $E(B-V)$ (mag)'

    def __init__(self, data_dir, bayestar_to_ebv=.884, h=.0625, prefer='decaps', keep_near=False, reliable_only=True):
        assert prefer in ('decaps', 'bayestar'), prefer
        self.prefer, self.keep_near, self.reliable_only = prefer, keep_near, reliable_only
        self._spans = {}
        from dustmaps.bayestar import BayestarQuery
        from dustmaps.decaps import DECaPSQueryLite
        self.files = [str(Path(data_dir)/'bayestar'/'bayestar2019.h5'), str(Path(data_dir)/'decaps'/'decaps_mean.h5')]
        self.bayestar = BayestarQuery(map_fname=self.files[0], version='bayestar2019')
        self.decaps = DECaPSQueryLite(map_fname=self.files[1], mean_only=True)
        self.bayestar_to_ebv, self.h = bayestar_to_ebv, h
        layout = self.decaps._fhandle['mean'].chunks
        self._decaps_chunk_rows = layout[0] if layout is not None else None

    def _reliable_span(self, query, coords):
        """(min, max) reliable distance modulus of each sightline, NaN outside the map, from the map's pixel table. A
        query without a distance returns them as flags, but reads each sightline's whole profile to do it (hours for
        DECaPS at a figure's 10^5 sightlines)."""
        pix = query._find_data_idx(coords.l.deg, coords.b.deg)
        span = []
        for k in ('DM_reliable_min', 'DM_reliable_max'):
            if (id(query), k) not in self._spans:           # DECaPS keeps the table on disk: read it once
                table = query._pixel_info[k] if hasattr(query, '_pixel_info') else query._fhandle[f'pixel_info/{k}'][:]
                self._spans[id(query), k] = np.asarray(table, dtype=float)
            span.append(np.where(pix >= 0, self._spans[id(query), k][np.clip(pix, 0, None)], np.nan))
        return span

    def _density(self, query, coords, distance, scale, **kwargs):
        """(density, ok): the density whatever the flags, and where it is finite with both ends reliable."""
        from astropy.coordinates import SkyCoord
        dm = 5*np.log10(distance*100.)                      # distance in kpc
        if self.keep_near:
            dm_min, dm_max = self._reliable_span(query, coords)
        ends = []
        for sign in (-1, 1):
            d = 10.**(.2*(dm+sign*self.h)-2.)
            c = SkyCoord(l=coords.l, b=coords.b, distance=d*u.kpc, frame='galactic')
            value, flags = query.query(c, mode='mean', return_flags=True, **kwargs)
            value = np.asarray(value, dtype=float)
            reliable = np.asarray(flags['reliable_dist'], dtype=bool)
            if self.keep_near:
                reliable |= (dm+sign*self.h < dm_min) & (dm_min <= dm_max)
            ends.append((value, d, reliable))
        (e0, d0, r0), (e1, d1, r1) = ends
        density = scale*(e1-e0)/(d1-d0)
        return density, r0 & r1 & np.isfinite(density)

    def __call__(self, q):
        coords, radius = _sky(q)
        l, b = coords.l.deg, coords.b.deg
        decaps = ((l > 239.) | (l < 6.)) & (np.abs(b) < 10.)
        result = np.full(len(q), np.nan)
        self.reliable = np.zeros(len(q), bool)
        keep = lambda value, ok: np.where(ok, value, np.nan) if self.reliable_only else value
        if self.prefer == 'bayestar':
            uncut, ok = self._density(self.bayestar, coords, radius, self.bayestar_to_ebv)
            result[ok], self.reliable[ok] = uncut[ok], True
            bayestar = ok
            decaps &= ~bayestar
        else:
            bayestar = ~decaps
        if decaps.any():
            idx = np.flatnonzero(decaps)
            if self._decaps_chunk_rows is not None:
                # The Lite query reads individual rows. Group them by HDF5
                # row chunk and depth so adjacent reads reuse the same chunks.
                hit = self.decaps._find_data_idx(l[idx], b[idx])
                idx = idx[np.lexsort((radius[idx], hit//self._decaps_chunk_rows))]
            value, ok = self._density(self.decaps, coords[idx], radius[idx], 1.)
            result[idx], self.reliable[idx] = keep(value, ok), ok
        if self.prefer != 'bayestar' and bayestar.any():
            value, ok = self._density(self.bayestar, coords[bayestar], radius[bayestar], self.bayestar_to_ebv)
            result[bayestar], self.reliable[bayestar] = keep(value, ok), ok
        self.source = np.where(np.isfinite(result), np.where(decaps, 2, 1), 0).astype('i1')
        if self.prefer == 'bayestar' and not self.reliable_only:
            fill = ~np.isfinite(result) & np.isfinite(uncut)
            result[fill], self.source[fill] = uncut[fill], 1
        return result


DUST_MAPS = {'edenhofer2023': Edenhofer23, 'decaps_bayestar19': DECaPSBayestar}


def plot_context(attrs, valid, origin, output, settings, paper_settings, heights, z_sun=0.):
    """Two dust slabs and a two-model arm comparison, with fixed paired XY axes."""
    from deeppot.milkyway import clearpotential_projections as paper

    output = Path(output)
    dust = Zhang24(settings['dust_file'], settings.get('resolution', 256))
    panels = []
    radius = float(attrs['r_out'])
    for height in heights:
        grid = paper.projection_grid('x_y', radius, origin[0], int(paper_settings.get('xy_bins', 128)),
                                    int(paper_settings.get('slab_nodes', 16)), valid, height, z_sun=z_sun)
        fields = []
        for key in ('AV_map_diff', 'AV_map_int'):
            values = np.full(len(grid['q']), np.nan)
            ok = grid['support']
            values[ok] = dust(grid['q'][ok], key)
            fields.append(paper.project(values, grid))
        panels.append((height, grid, fields))
    limits = []
    for j in range(2):
        values = np.concatenate([v[j][np.isfinite(v[j]) & (v[j] > 0)] for _, _, v in panels])
        if not len(values):
            raise ValueError('No finite positive Zhang24 map values in the requested volume')
        limits.append(tuple(np.percentile(values, [1, 99])))
    records = []
    for height, grid, fields in panels:
        fig, axs, caxs = paper._axes(2)
        for i, label in enumerate((r'$\Delta A(V)/\Delta d$ (mag/kpc)', r'$A(V)$ (mag)')):
            paper._map(axs[i], caxs[i], fig, fields[i], grid, label, 'magma', limits[i], log=True, style='pixels',
                       color_refinement=settings.get('color_refinement', 4))
            paper._decorate(axs[i], grid, origin[0], f'Zhang24; slab mean |z| < {height:g} kpc')
        name = 'zhang24_x_y_zmax_'+f'{height:g}'.replace('.', 'p')+'kpc.png'
        fig.savefig(output/name, dpi=200)
        plt.close(fig)
        records.append(dict(file=name, definition='Zhang24 native AV_map_diff (left) and AV_map_int (right); '
                            'same survey/slab quadrature as rho; logarithmic limits shared across slabs',
                            limits=limits, finite_pixels=[int(np.isfinite(v).sum()) for v in fields]))
        print('Saved clearpotential_projections/'+name, flush=True)

    if not settings.get('spiral_arms', True):
        return records
    fig, axs, caxs = paper._axes(2)
    for ax, cax, year in zip(axs, caxs, ('2014', '2019')):
        # Keep the same reserved top rectangle as a colorbar, used here for a title.
        cax.set_axis_off()
        cax.text(.5, .5, 'Reid '+year+' spiral arms', ha='center', va='center', transform=cax.transAxes)
        r_sun = draw_arms(ax, year, radius)
        paper._decorate(ax, panels[0][1], origin[0], f'Published R0={r_sun:g} kpc\nDashed: beyond maser azimuth range')
    name = 'spiral_arms_x_y_Reid2014_Reid2019.png'
    fig.savefig(output/name, dpi=200)
    plt.close(fig)
    records.append(dict(file=name, definition='Reid 2014/2019 Table 2 arm loci, published solar radii; '
                        'solid within data azimuth range, dashed extrapolation; full 4 kpc circle',
                        sources=['https://arxiv.org/abs/1401.5377', 'https://arxiv.org/abs/1910.03357']))
    print('Saved clearpotential_projections/'+name, flush=True)
    return records
