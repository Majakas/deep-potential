"""Selection and distance masks: the GDR3 reconstruction, and GDR4's reach and masks.

GDR3. The frozen preprocessing notebook (3_generating_1000pc_dataset, cells 34-35) draws
A_G/E for low-extinction giants without saving its RNG state. `reconstruct` records a
seed and the actual draws, then checks the reconstructed distance contours against
the saved masks. It does not claim bit-identical historical draws, or total Gaia
completeness beyond that notebook's G <= 14.8 model. No DF is evaluated.

GDR4, the reach rule. The mask edge d_m in
each pixel is the closest of four limits: the predicted reach (where the faint-end giant's
parallax SNR falls to k), the measured reach (the same, from the RV sample's own giants), the
completeness floor (S falls to S_min) and the cap. The profiles are computed once, with no k or
S_min in them, and `mask` thresholds them. The selection margin n_sigma enters only
`sample_radii`: full weight to r_out = k/(k - n_sigma) d_m keeps P_sel >= Phi(n_sigma) at the
edge. Units: distances in kpc, parallaxes and their errors in mas.

GDR4, one criterion. The edge in each pixel is where more
than a fraction q of the giants truly there would have parallax SNR below k, capped; nothing else binds. The
SNR distribution is predicted: the local giants' luminosity function behind Zhang's column (`zhang_columns`),
with A_G/E a function of (E, xi, Teff) (`extinction_ratio_fit`), and sigma_plx from a model of the parent
(`sigma_model`) that carries the stars' own spread at fixed G and position. Whether a star is in Gaia, or has an
RV, depends on its photometry, not on its parallax noise, so the prediction needs no selection model.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from deeppot import utils


def completeness_table(magnitude, extinction_ratio, reddening, radii, magnitude_limit=14.8):
    """Empirical CDF of M + E A_G/E at the apparent-magnitude limit."""
    if len(magnitude) != len(extinction_ratio) or not len(magnitude):
        raise ValueError('Each reference magnitude needs one finite extinction-ratio draw')
    threshold = magnitude_limit - 5*np.log10(np.maximum(radii, 1e-12)/.01)
    return np.asarray([np.searchsorted(np.sort(magnitude + e*extinction_ratio), threshold, side='right')/len(magnitude)
                       for e in reddening])


def reconstruct(catalogue, dust_map, output, masks, seed=0):
    """Read the preserved inputs in chunks and validate the rebuilt mask definition."""
    from astropy.io import fits
    from astropy.coordinates import SkyCoord
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    magnitudes, ratios = [], []
    excluded = 0
    with fits.open(catalogue, memmap=True) as hdus:
        data = hdus[1].data
        for start in range(0, len(data), 1048576):
            block = data[start:start+1048576]
            parallax = np.asarray(block['parallax'], dtype=float)
            keep = (block['has_vr'] & block['is_giant'] & np.isfinite(parallax) & (parallax > .25))
            if not keep.any():
                continue
            r = 1/parallax[keep]
            ra, dec = block['ra'][keep], block['dec'][keep]
            b = SkyCoord(ra=ra, dec=dec, unit='deg').galactic.b.deg
            # Match the notebook's overwritten M_G = G - distance modulus.
            m = np.asarray(block['G'][keep], dtype=float) - 5*np.log10(r/.01)
            magnitudes.append(m[(b > 60) & np.isfinite(m)])
            ag, e = np.asarray(block['A_G'][keep], dtype=float), np.asarray(block['E'][keep], dtype=float)
            high = ag > .5
            good = high & np.isfinite(ag) & np.isfinite(e) & (e > 0)
            excluded += int(np.sum(high & ~good))
            ratios.append(ag[good]/e[good])
            print(f'Read catalogue rows through {min(start+1048576, len(data)):,}', flush=True)
    magnitude = np.concatenate(magnitudes)
    ratio_population = np.concatenate(ratios)
    ratio = np.random.default_rng(seed).choice(ratio_population, len(magnitude), replace=True)
    reddening = np.linspace(0., 3., 100)
    radii = np.linspace(0., 4., 4001)
    table = completeness_table(magnitude, ratio, reddening, radii)
    with h5py.File(dust_map) as f:
        dust = f['map_256/E_map_int'][:]
        distance = f['distance_bins'][:]
    checks = []
    for fraction, path in masks:
        max_r = []
        for e in reddening:
            # The notebook stops at the first 1 pc step reaching the lost fraction.
            quantile = np.quantile(magnitude + e*ratio, 1-fraction/100)
            boundary = .01*10**((14.8-quantile)/5)
            max_r.append(min(4., np.ceil(boundary/.001)*.001))
        max_r = np.asarray(max_r)
        reconstructed = np.full(dust.shape[1], -1.)
        unresolved = np.ones(dust.shape[1], dtype=bool)
        for i in range(len(distance)-2, -1, -1):
            eidx = np.clip(np.searchsorted(reddening, dust[i], side='right')-1, 0, len(reddening)-1)
            rr = max_r[eidx]
            inside = rr > distance[i]
            update = unresolved & inside
            reconstructed[update] = np.minimum(rr[update], distance[i+1])
            unresolved &= ~inside
        saved, nside = utils.load_mask(path)
        if nside != 256 or saved.shape != reconstructed.shape:
            raise ValueError(f'Unexpected mask pixelization: {path}')
        delta = np.abs(saved-reconstructed)
        check = dict(fraction=fraction, mask=str(path), sha256=utils.file_sha256(path),
                     median_abs_kpc=float(np.median(delta)), p95_abs_kpc=float(np.percentile(delta, 95)),
                     max_abs_kpc=float(np.max(delta)), fraction_within_50pc=float(np.mean(delta <= .05)))
        # The original draws are unavailable. These are explicit spatial tolerances,
        # much smaller than a cuboid; failures leave a documented pending provider.
        check['passed'] = check['median_abs_kpc'] <= .01 and check['p95_abs_kpc'] <= .05
        checks.append(check)
        print('Mask validation:', check, flush=True)
    np.savez_compressed(output/'reference.npz', magnitude=magnitude, extinction_ratio=ratio,
                        reddening=reddening, radii=radii, completeness=table)
    meta = dict(kind='reconstructed_magnitude_limit', seed=seed, magnitude_limit=14.8, nside=256,
                catalogue=str(catalogue), dust_map=str(dust_map),
                source_hashes={str(p): utils.file_sha256(p) for p in (catalogue, dust_map)},
                reference_count=len(magnitude), ratio_population_count=len(ratio_population),
                excluded_nonfinite_extinction_ratios=excluded, mask_checks=checks,
                validated=bool(checks) and all(c['passed'] for c in checks),
                definition='P(M_G + E A_G/E + 5 log10(r/0.01 kpc) <= 14.8); E bins match mask generator',
                historical_draws='unrecorded; this reconstruction has a saved seed and draws')
    utils.write_metadata(meta, output/'metadata.json')
    return meta


def load_reconstructed(path):
    """Callable completeness provider; require successful saved contour checks."""
    from astropy_healpix import HEALPix
    from astropy import units as u
    path = Path(path)
    metadata = json.loads((path/'metadata.json').read_text())
    if not metadata.get('validated'):
        raise ValueError('Reconstructed selection has not passed the saved-mask contour checks')
    with np.load(path/'reference.npz') as f:
        reddening, radii, table = f['reddening'], f['radii'], f['completeness']
    with h5py.File(metadata['dust_map']) as f:
        dust = f[f'map_{metadata["nside"]}/E_map_int'][:]
        distance = f['distance_bins'][:]
    hp = HEALPix(nside=metadata['nside'], order='nested')
    def evaluate(q):
        l, b, r = utils.galactic_lon_lat(q)
        if np.any(r > radii[-1]):
            raise ValueError('Reconstructed completeness is defined only inside 4 kpc')
        pix = hp.lonlat_to_healpix(l*u.deg, b*u.deg)
        shell = np.clip(np.searchsorted(distance, r, side='right')-1, 0, len(distance)-2)
        e = dust[shell, pix]
        eidx = np.clip(np.searchsorted(reddening, e, side='right')-1, 0, len(reddening)-1)
        ri = np.clip(np.searchsorted(radii, r, side='right')-1, 0, len(radii)-2)
        weight = (r-radii[ri])/(radii[ri+1]-radii[ri])
        value = table[eidx, ri]*(1-weight) + table[eidx, ri+1]*weight
        if not np.all(np.isfinite(e)):
            raise ValueError('Dust map has nonfinite values on the requested grid')
        return value
    evaluate.plot_title = r'Slab mean reconstructed completeness ($G \leq 14.8$)'
    return evaluate


# ---------------------------------------------------------------------------------------------------------------
# GDR4: reach and masks

BINDING = ("predicted_reach", "floor", "measured_reach", "cap")   # the `binding` codes of a mask, in order


def grvs(g, rp):
    """G_RVS from G and G_RP (Sartoretti et al. 2023, eqs. 2-3), colour clipped to the fit range.

    DR4's `external_apparent_grvs` comes from this relation, so a synthetic giant gets its G_ext_RVS from it.
    """
    x = np.clip(g - rp, -0.15, 1.7)
    return rp + np.where(x <= 1.2, -0.0397 - 0.2852 * x - 0.0330 * x**2 - 0.0867 * x**3,
                         -4.0618 + 10.0187 * x - 9.0532 * x**2 + 2.6089 * x**3)


def esa_parallax_shape(g):
    """The shape of ESA's sigma_plx(G) (uas, the science-performance formula), flat brighter than G = 13."""
    z = 10 ** (0.4 * (np.maximum(g, 13) - 15))
    return np.sqrt(40 + 800 * z + 30 * z**2)


def cell_stat(cell, values, n_cells, min_count, q=0.5):
    """The q-quantile of `values` in each cell (cell index in [0, n_cells)); NaN with fewer than min_count."""
    ok = np.isfinite(values) & (cell >= 0)
    cell, values = cell[ok], values[ok]
    order = np.lexsort((values, cell))
    cell, values = cell[order], values[order]
    n = np.bincount(cell, minlength=n_cells)
    start = np.r_[0, np.cumsum(n)[:-1]]
    out = np.full(n_cells, np.nan)
    has = n >= max(min_count, 1)
    pos = start[has] + q * (n[has] - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, start[has] + n[has] - 1)
    out[has] = values[lo] + (pos - lo) * (values[hi] - values[lo])
    return out


def nested_parent(pix, nside, nside_out):
    """The nside_out nested pixel containing each nested pixel of nside (nside_out <= nside)."""
    return np.asarray(pix) // (nside // nside_out) ** 2


def sigma_parallax_table(g, parallax_error, pix, nside=32, g_edges=np.arange(3, 18.01, 0.25), min_count=30):
    """The median sigma_plx per (nested pixel at nside, G bin), from parent rows passing the sample's quality cuts.

    A cell with fewer than min_count stars takes the all-sky median at its G, and `fill_fraction` records how many
    did. Past the last bin, `sigma_parallax` continues each pixel with the shape of ESA's formula.
    """
    n_g, n_pix = len(g_edges) - 1, 12 * nside**2
    gi = np.digitize(g, g_edges) - 1
    gi[(gi < 0) | (gi >= n_g)] = -1
    cell = np.where(gi >= 0, np.asarray(pix) * n_g + gi, -1)
    table = cell_stat(cell, parallax_error, n_pix * n_g, min_count).reshape(n_pix, n_g)
    sky = cell_stat(np.where(gi >= 0, gi, -1), parallax_error, n_g, min_count)
    sky = np.interp(np.arange(n_g), np.flatnonzero(np.isfinite(sky)), sky[np.isfinite(sky)])
    empty = ~np.isfinite(table)
    table[empty] = np.broadcast_to(sky, table.shape)[empty]
    return dict(table=table, g_mid=(g_edges[:-1] + g_edges[1:]) / 2, nside=nside, fill_fraction=float(empty.mean()))


def sigma_parallax(tab, g, pix):
    """sigma_plx (mas) at magnitude g in nested pixel pix of the table's nside: linear in G within the table,
    the first bin brighter than it, ESA's shape fainter than it."""
    g_mid, table = tab["g_mid"], tab["table"]
    g = np.asarray(g, float)
    x = np.clip(np.interp(g, g_mid, np.arange(len(g_mid))), 0, len(g_mid) - 1)
    i = np.minimum(np.floor(x).astype(int), len(g_mid) - 2)
    f = x - i
    pix = np.broadcast_to(pix, g.shape)
    out = table[pix, i] * (1 - f) + table[pix, i + 1] * f
    past = g > g_mid[-1]
    return np.where(past, table[pix, -1] * esa_parallax_shape(g) / esa_parallax_shape(g_mid[-1]), out)


def rv_completeness(grvs_ext, colour0, pix, in_sample, nside=16, grvs_edges=np.arange(4, 16.01, 0.25),
                    colour_edges=np.arange(0.8, 3.01, 0.2), min_count=30):
    """The fraction of parent stars in the RV sample per (nested pixel, G_ext_RVS bin, (BP-RP)_0 bin).

    `in_sample` is the builder's `in_rv_sample`: a valid RV, the G_ext_RVS limit and the quality cuts, so the
    quality pass rate is in the fraction. The colour stands in for the RV template's Teff, which exists only for
    stars with an RV. A sparse cell takes the all-sky fraction of its (G_ext_RVS, colour) bin; an all-sky bin
    still empty takes its colour's nearest filled magnitude, and nothing past the last magnitude edge has an RV.
    """
    n_m, n_c, n_pix = len(grvs_edges) - 1, len(colour_edges) - 1, 12 * nside**2
    mi, ci = np.digitize(grvs_ext, grvs_edges) - 1, np.digitize(colour0, colour_edges) - 1
    ok = (mi >= 0) & (mi < n_m) & (ci >= 0) & (ci < n_c)
    bin_ = np.where(ok, mi * n_c + ci, -1)
    w = in_sample.astype(float)

    def frac(cell, n_cells):
        good = cell >= 0
        n = np.bincount(cell[good], minlength=n_cells)
        k = np.bincount(cell[good], w[good], minlength=n_cells)
        return np.where(n >= min_count, k / np.maximum(n, 1), np.nan)
    sky = frac(bin_, n_m * n_c).reshape(n_m, n_c)
    m_mid = (grvs_edges[:-1] + grvs_edges[1:]) / 2
    for j in range(n_c):
        has = np.isfinite(sky[:, j])
        sky[:, j] = np.interp(m_mid, m_mid[has], sky[has, j], right=0.0) if has.any() else 0.0
    table = frac(np.where(ok, np.asarray(pix) * n_m * n_c + bin_, -1), n_pix * n_m * n_c).reshape(n_pix, n_m, n_c)
    empty = ~np.isfinite(table)
    table[empty] = np.broadcast_to(sky, table.shape)[empty]
    return dict(table=table, grvs_edges=grvs_edges, colour_edges=colour_edges, nside=nside,
                fill_fraction=float(empty.mean()))


def completeness(tab, grvs_ext, colour0, pix):
    """S from an `rv_completeness` table: nearest bin, brighter than the first edge as the first bin, 0 past the
    last magnitude edge, colours clipped to the table."""
    m_e, c_e = tab["grvs_edges"], tab["colour_edges"]
    mi = np.clip(np.digitize(grvs_ext, m_e) - 1, 0, len(m_e) - 2)
    ci = np.clip(np.digitize(colour0, c_e) - 1, 0, len(c_e) - 2)
    out = tab["table"][pix, mi, ci]
    return np.where(np.asarray(grvs_ext) >= m_e[-1], 0.0, out)


def faint_end(M_G0, q=0.01):
    """The faint-end giant's M_G0: fainter than all but a fraction q of the luminosity function (`lf_tail`)."""
    return float(np.quantile(M_G0[np.isfinite(M_G0)], 1 - q))


def zhang_profile(map_file, d, nside=256):
    """E per (distance, nested pixel at nside) from the Zhang+ 2024 map, as gaia_dataset.zhang_E reads it: past
    the map's last edge (4.9 kpc) the whole column, so a reach from it is optimistic there."""
    from deeppot.milkyway.gaia_dataset import zhang_map
    E_map, edges = zhang_map(str(map_file), nside)
    return E_map[np.clip(np.digitize(d, edges) - 1, 0, len(edges) - 2)]


def snr_profile(sig_tab, M_faint, d, E, a_G=2.400):
    """The faint-end giant's expected parallax SNR, 1 / (d sigma_plx(G)), per (distance, nside-256 pixel).

    G = M_faint + mu(d) + a_G E. E is (n_d, n_pix) at nside 256 nested; sigma comes from the table's coarser pixel.
    """
    n_pix = E.shape[1]
    nside = int(np.sqrt(n_pix / 12))
    coarse = nested_parent(np.arange(n_pix), nside, sig_tab["nside"])
    G = M_faint + 5 * np.log10(100 * d)[:, None] + a_G * E
    return (1 / (d[:, None] * sigma_parallax(sig_tab, G, coarse[None, :]))).astype(np.float32)


def completeness_profile(rv_tab, lf, d, E, ratios, nside_out=64, chunk=512):
    """S over the luminosity function per (distance, nested pixel at nside_out).

    lf: dict of arrays M_G0, M_RP0, bp_rp0 (a subsample of local giants; a few hundred suffice). Each giant is put
    at d with A_X = ratios[X] E, its G_ext_RVS from G and RP (`grvs`), and S read at its intrinsic colour. E is
    averaged over the nside-256 pixels inside each output pixel.
    """
    n_pix = E.shape[1]
    nside = int(np.sqrt(n_pix / 12))
    E = E.reshape(len(d), 12 * nside_out**2, -1).mean(-1)
    pix_rv = nested_parent(np.arange(E.shape[1]), nside_out, rv_tab["nside"])
    mu = 5 * np.log10(100 * d)[:, None, None]
    out = np.empty(E.shape, np.float32)
    for a in range(0, E.shape[1], chunk):
        e = E[:, a:a + chunk, None]
        g = lf["M_G0"] + mu + ratios["A_G"] * e
        rp = lf["M_RP0"] + mu + ratios["A_RP"] * e
        s = completeness(rv_tab, grvs(g, rp), lf["bp_rp0"], pix_rv[None, a:a + chunk, None])
        out[:, a:a + chunk] = s.mean(-1)
    return out


def first_below(profile, d, threshold, d_min=0.1):
    """Per pixel, the distance past d_min where `profile` (n_d, n_pix) first falls below threshold, interpolated
    linearly between grid points; d[-1] where it never does."""
    below = (profile < threshold) & (d >= d_min)[:, None]
    i = np.where(below.any(0), below.argmax(0), len(d) - 1)
    j = np.maximum(i - 1, 0)
    cols = np.arange(profile.shape[1])
    y0, y1 = profile[j, cols], profile[i, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.clip(np.where(y0 != y1, (y0 - threshold) / (y0 - y1), 1.0), 0, 1)
    return np.where(below.any(0), d[j] + f * (d[i] - d[j]), d[-1])


def upsample(values, nside, nside_out):
    """A nested map at nside, repeated onto nside_out >= nside."""
    return np.repeat(values, (nside_out // nside) ** 2)


def mask(d, snr, S, k, S_min, cap, measured=None):
    """max_distance (kpc) per nside-256 pixel and the limit that binds there (int8, codes in BINDING).

    snr: `snr_profile` (n_d, n_pix); S: `completeness_profile` at any coarser nside; measured: a measured reach per
    pixel at any nside (`measured_reach`), or None.
    """
    n_pix = snr.shape[1]
    nside = int(np.sqrt(n_pix / 12))
    lift = lambda m: upsample(m, int(np.sqrt(len(m) / 12)), nside)
    limits = np.stack([first_below(snr, d, k), lift(first_below(S, d, S_min)),
                       lift(measured) if measured is not None else np.full(n_pix, np.inf),
                       np.full(n_pix, float(cap))])
    return limits.min(0).astype(np.float32), limits.argmin(0).astype(np.int8)


def shell_cells(l, b, dist, nside=16, shell_edges=np.arange(0, 8.01, 0.25)):
    """Each giant's (shell, nested pixel) cell, shell * n_pix + pixel, or -1 outside the shells."""
    import astropy.units as u
    from astropy_healpix import HEALPix
    pix = HEALPix(nside=nside, order="nested").lonlat_to_healpix(np.asarray(l) * u.deg, np.asarray(b) * u.deg)
    si = np.digitize(dist, shell_edges) - 1
    return np.where((si >= 0) & (si < len(shell_edges) - 1), si * 12 * nside**2 + pix, -1)


def measured_reach(cell, snr, k, shell_edges, nside=16, q=0.01, alpha=1.35e-3):
    """Per pixel, the first shell midpoint where more than a fraction q of the RV sample's giants have parallax
    SNR < k, by a one-sided binomial test at level alpha (3 sigma); inf where no shell is.

    cell from `shell_cells`, with dist from the corrected parallax, so near the reach the shells blur. A bare
    q-quantile needs no excess: in a sparse high-latitude shell (~70 giants at 5 kpc) it was set by 1-3 outliers
    and cut 221 nside-16 pixels short. The test lets a sparse shell bind only on real evidence.
    """
    from scipy.stats import binom
    n_s, n_pix = len(shell_edges) - 1, 12 * nside**2
    ok = cell >= 0
    n = np.bincount(cell[ok], minlength=n_s * n_pix).reshape(n_s, n_pix)
    n_below = np.bincount(cell[ok & (snr < k)], minlength=n_s * n_pix).reshape(n_s, n_pix)
    below = (n_below > 0) & (binom.sf(n_below - 1, n, q) < alpha)          # P(X >= n_below | n, q)
    mid = (shell_edges[:-1] + shell_edges[1:]) / 2
    return np.where(below.any(0), mid[below.argmax(0)], np.inf)


def sample_radii(d_m, k, n_sigma, per_pixel=False):
    """r_out = k / (k - n_sigma) d_m: full weight to here keeps P_sel >= Phi(n_sigma) at the mask edge. Global
    (the farthest pixel's) unless per_pixel."""
    r = k / (k - n_sigma) * np.asarray(d_m, float)
    return r if per_pixel else float(np.max(r))


def effective_margin(k, d_m, r_out):
    """The margin n_sigma a sample with full weight to r_out leaves a mask at SNR k with edge d_m."""
    return k * (1 - np.asarray(d_m, float) / np.asarray(r_out, float))


# GDR4: the one-criterion mask

def zhang_columns(map_file, d, nside=256):
    """E and xi per (distance d, nested pixel) from the Zhang+ 2024 map, both float32 (len(d), 12 nside^2).

    E_map_int is the column to each shell's outer edge, so E is linear in d between edges (uniform dust within a
    shell, the map's own model), zero at the Sun and held past the last edge (4.9 kpc), where a reach from it is
    optimistic. xi is the column's curve shape: R55_map_int of `map_combined`, which falls back to coarser pixels
    where sparse, through Zhang's xi-R55 curve, at the same edges. Where the map has no R55 the column is thin
    (E < 0.3 in 92-95% of such shells) and xi is 0, the mean curve: A_G/E hardly matters there.
    """
    with h5py.File(map_file, "r") as f:
        edges = f["distance_bins"][:]
        E = f[f"map_{nside}/E_map_int"][:].astype(np.float32)
        R55 = f["map_combined/R55_map_int"][:].astype(np.float32)
    with h5py.File(Path(map_file).with_name("xi_Rv_ext_curve.h5"), "r") as f:
        xi_c, R55_c = f["xi"][:], f["R55"][:]
    xi = np.where(np.isfinite(R55), np.interp(np.nan_to_num(R55, nan=2.757), R55_c, xi_c), 0.0).astype(np.float32)
    at = np.r_[0.0, edges[1:]]                                   # E at the outer edges; the Sun's column is empty
    E = np.vstack([np.zeros((1, E.shape[1]), np.float32), E])
    xi = np.vstack([xi[:1], xi])
    x = np.interp(np.asarray(d, float), at, np.arange(len(at)))
    i = np.minimum(np.floor(x).astype(int), len(at) - 2)
    w = (x - i).astype(np.float32)[:, None]
    return E[i] * (1 - w) + E[i + 1] * w, xi[i] * (1 - w) + xi[i + 1] * w


def zhang_giants(xp_dir, synthetic, ids=(), logg_max=3.3, teff_max=5.5, E_min=0.02):
    """Zhang+ 2024's giants passing GDR3's quality rule: Teff (kK), xi, E and A_G/E; and Teff for the DR3 `ids`
    (NaN where absent). stellar_params_est columns: Teff/kK, [Fe/H], log g, xi, E, parallax."""
    ids = np.asarray(ids, np.int64)
    teff_ids = np.full(len(ids), np.nan)
    out, lo = {k: [] for k in ("teff", "xi", "E", "ratio")}, 0
    with h5py.File(synthetic, "r") as syn:
        for p in sorted(Path(xp_dir).glob("xpparams_v2_zenodo_*.h5")):
            with h5py.File(p, "r") as f:
                sid, par, qf = f["gdr3_source_id"][:], f["stellar_params_est"][:], f["quality_flags"][:]
            sl = slice(lo, lo + len(sid))
            assert np.array_equal(syn["gdr3_source_id"][sl], sid), f"{p.name}: ids out of step"
            good = qf < 8
            for k in ("flag_G", "flag_BP", "flag_RP"):
                good &= syn[k][sl] < 1
            if len(ids):
                order = np.argsort(sid)
                j = np.clip(np.searchsorted(sid[order], ids), 0, len(sid) - 1)
                hit = (sid[order][j] == ids) & good[order][j]
                teff_ids[hit] = par[order[j[hit]], 0]
            g = good & (par[:, 2] < logg_max) & (par[:, 0] < teff_max) & (par[:, 4] > E_min)
            out["teff"].append(par[g, 0])
            out["xi"].append(par[g, 3])
            out["E"].append(par[g, 4])
            out["ratio"].append(syn["A_G_syn"][sl][g] / par[g, 4])
            lo += len(sid)
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}, teff_ids


def _ratio_terms(deg):
    return [(a, b, c) for a in range(deg + 1) for b in range(deg + 1) for c in range(deg + 1) if a + b + c <= deg]


def extinction_ratio_fit(giants, deg=3, n_fit=3_000_000, seed=0):
    """A_G/E as a polynomial of total degree deg in (log10 E, xi, Teff - 4.6), least squares on `zhang_giants`.

    Zhang's A_G is the star's model spectrum through the G band behind a curve set by (E, xi), so A_G/E is a
    function of (E, xi, Teff): it falls with E at fixed xi and Teff (the band's effective wavelength moves red),
    from 2.49 at E < 0.1 to 2.03 at E 2-3 (Teff 4.4-5.0 kK, xi ~ 0). A magnitude limit changes which (E, xi, Teff)
    the sample holds, fewer high-xi stars at high E, and never the function. Cubic: rms 0.013.
    """
    rng = np.random.default_rng(seed)
    i = rng.choice(len(giants["E"]), min(n_fit, len(giants["E"])), replace=False)
    u, x, t = np.log10(giants["E"][i]), giants["xi"][i], giants["teff"][i] - 4.6
    terms = _ratio_terms(deg)
    A = np.stack([u**a * x**b * t**c for a, b, c in terms], 1)
    coef = np.linalg.lstsq(A, giants["ratio"][i], rcond=None)[0]
    rng_ = lambda v: [float(np.percentile(v, 0.1)), float(np.percentile(v, 99.9))]
    return dict(deg=deg, coef=coef, logE=rng_(u), xi=rng_(x), teff=rng_(t + 4.6),
                rms=float(np.std(giants["ratio"][i] - A @ coef)))


def extinction_ratio_in_teff(fit, E, xi):
    """The fit's coefficients of (Teff - 4.6)^c, c = 0..deg, at (E, xi): (deg + 1, *E.shape), for Horner's rule.
    E and xi are clipped to the fitted ranges; E below the range takes its lower end (A_G is tiny there)."""
    u = np.clip(np.log10(np.maximum(E, 1e-6)), *fit["logE"])
    x = np.clip(xi, *fit["xi"])
    out = np.zeros((fit["deg"] + 1,) + np.shape(E), np.float32)
    for (a, b, c), k in zip(_ratio_terms(fit["deg"]), fit["coef"]):
        out[c] += k * u**a * x**b
    return out


def extinction_ratio(fit, E, xi, teff):
    """A_G/E at (E, xi, Teff in kK), Teff clipped to the fitted range."""
    t = np.clip(teff, *fit["teff"]) - 4.6
    c = extinction_ratio_in_teff(fit, E, xi)
    out = c[-1]
    for k in range(fit["deg"] - 1, -1, -1):
        out = out * t + c[k]
    return out


def sigma_model(g, parallax_error, l, b, g_edges=np.arange(3, 18.01, 0.25), sky_g=(15, 18), sky_nside=64,
                fwhm_deg=1.0, region_nside=4, t_grid=np.arange(-0.5, 2.5001, 0.005), min_count=500):
    """log10 sigma_plx = log10 sigma_0(G) + s(l, b) + eps, from parent rows passing the sample's quality cuts.

    sigma_0: the all-sky median per G bin, on a 0.01-mag grid, continued past the last bin with ESA's shape.
    s: the median residual of the stars with G in sky_g per nside-64 pixel, smoothed on the sphere with a Gaussian
    of fwhm_deg, at nside 256: one map for every G, because the pixel offsets of G 13-15, 15-16.5 and 16.5-18 agree
    (correlation 0.996, slope 1.00). The scanning law and crowding are in it; colour is not needed (at fixed G and
    pixel, giants' sigma_plx changes by < 1% over BP-RP 0.8-3). eps: the rest, as a survival function on t_grid
    per (nside-4 region, G bin); a cell with fewer than min_count stars takes its G bin's all-sky one. eps is the
    stars' own spread, with its tail of poor astrometric solutions (99th percentile x2 to x7 the median).
    """
    import healpy as hp
    g = np.asarray(g, float)
    ls = np.log10(np.asarray(parallax_error, float))
    n_g = len(g_edges) - 1
    gi = np.clip(np.digitize(g, g_edges) - 1, 0, n_g - 1)
    med = cell_stat(gi, ls, n_g, 1)
    g_mid = (g_edges[:-1] + g_edges[1:]) / 2
    ok = np.isfinite(med)
    g_fine = np.arange(g_edges[0], 26.0001, 0.01)
    log0 = np.interp(g_fine, g_mid[ok], med[ok])
    past = g_fine > g_mid[ok][-1]
    log0[past] = med[ok][-1] + np.log10(esa_parallax_shape(g_fine[past]) / esa_parallax_shape(g_mid[ok][-1]))
    r = ls - np.interp(g, g_fine, log0)

    sel = (g >= sky_g[0]) & (g < sky_g[1])
    pix_s = hp.ang2pix(sky_nside, l[sel], b[sel], lonlat=True, nest=True)
    s = np.nan_to_num(cell_stat(pix_s, r[sel], 12 * sky_nside**2, 30))
    lmax = 3 * sky_nside - 1
    alm = hp.map2alm(hp.reorder(s, n2r=True), lmax=lmax)
    hp.smoothalm(alm, fwhm=np.radians(fwhm_deg))
    sky = hp.reorder(hp.alm2map(alm, 256, lmax=lmax), r2n=True).astype(np.float32)

    pix = hp.ang2pix(256, l, b, lonlat=True, nest=True)
    eps = r - sky[pix]
    region = nested_parent(pix, 256, region_nside)
    n_r = 12 * region_nside**2
    sf_tab = np.empty((n_r + 1, n_g, len(t_grid)), np.float32)   # the last row: all-sky
    cell = region * n_g + gi
    order = np.lexsort((eps, cell))
    cs, es = cell[order], eps[order]
    bounds = np.searchsorted(cs, np.arange(n_r * n_g + 1))
    counts = np.diff(bounds)
    for j in range(n_g):
        e = np.sort(eps[gi == j])
        sf_tab[n_r, j] = 1 - np.searchsorted(e, t_grid, side="right") / max(len(e), 1)
    for c in np.flatnonzero(counts >= min_count):
        e = es[bounds[c]:bounds[c + 1]]
        sf_tab[c // n_g, c % n_g] = 1 - np.searchsorted(e, t_grid, side="right") / len(e)
    sparse = np.flatnonzero(counts < min_count)
    sf_tab[sparse // n_g, sparse % n_g] = sf_tab[n_r, sparse % n_g]
    return dict(g_fine=g_fine, log_sigma0=log0.astype(np.float32), sky=sky, region_nside=region_nside,
                g_edges=g_edges, t_grid=t_grid, sf=sf_tab[:n_r], sf_allsky=sf_tab[n_r],
                filled=float(np.mean(counts >= min_count)), fwhm_deg=fwhm_deg, sky_g=sky_g)


def snr_below_fraction(model, ratio_fit, M, teff, d, E, xi, pix, k):
    """Of the giants (M_G0, Teff in kK) truly at distances d in nested nside-256 pixels pix, the fraction with
    parallax SNR below k: (len(d), len(pix)). E, xi: (len(d), len(pix)) from `zhang_columns`.

    Each giant has G = M + mu(d) + E A_G/E(E, xi, Teff), and SNR < k when eps > -log10(k d) - log10 sigma_0(G) -
    s(pix), whose probability the model's eps table gives at the giant's G bin and the pixel's region.
    """
    M = np.asarray(M, np.float32)[None, None, :]
    t = (np.clip(teff, *ratio_fit["teff"]) - 4.6).astype(np.float32)[None, None, :]
    c = extinction_ratio_in_teff(ratio_fit, E, xi)[..., None]                      # (deg + 1, n_d, n_pix, 1)
    ratio = c[-1]
    for j in range(ratio_fit["deg"] - 1, -1, -1):
        ratio = ratio * t + c[j]
    d = np.asarray(d, np.float32)
    G = M + (5 * np.log10(100 * d))[:, None, None] + E[..., None] * ratio
    return snr_below_fraction_at(model, G, d, pix, k)


def snr_below_fraction_at(model, G, d, pix, k):
    """`snr_below_fraction` for giants whose apparent G is given: G (len(d), len(pix), n_giants) at distances d in
    nested nside-256 pixels pix. Returns the fraction with SNR below k, averaged over the giants. A mock with its
    own luminosity function and dust builds G itself."""
    d = np.asarray(d, np.float32)
    gf = model["g_fine"]
    gx = np.clip(np.rint((G - gf[0]) / 0.01), 0, len(gf) - 1).astype(np.int32)
    thr = -np.log10(k * d)[:, None, None] - model["log_sigma0"][gx] - model["sky"][pix][None, :, None]
    ge, tg = model["g_edges"], model["t_grid"]
    n_g, n_t = len(ge) - 1, len(tg)
    gb = np.clip(((G - ge[0]) / (ge[1] - ge[0])).astype(np.int32), 0, n_g - 1)
    region = nested_parent(pix, 256, model["region_nside"])[None, :, None]
    x = np.clip((thr - tg[0]) / (tg[1] - tg[0]), 0, n_t - 1.001)
    ti = x.astype(np.int32)
    f = x - ti
    flat = model["sf"].reshape(-1)
    base = (region * n_g + gb) * n_t + ti
    p = flat[base] * (1 - f) + flat[base + 1] * f
    p = np.where(thr < tg[0], 1.0, p)
    return p.mean(-1)


def write_mask(path, max_distance, binding=None, nside=256, **attrs):
    """A mask in GDR3's format (max_distance float32, nested Galactic HEALPix, attr nside), never overwriting.

    attrs (k, S_min, q, source hashes, ...) go on max_distance; `binding` sits beside it, its codes in an attr.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path}: a mask is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path.with_suffix(".partial"), "w") as f:
        ds = f.create_dataset("max_distance", data=np.asarray(max_distance, np.float32))
        ds.attrs["nside"] = nside
        for key, value in attrs.items():
            ds.attrs[key] = value if np.isscalar(value) or isinstance(value, str) else json.dumps(value)
        if binding is not None:
            f.create_dataset("binding", data=np.asarray(binding, np.int8)).attrs["codes"] = json.dumps(BINDING)
    path.with_suffix(".partial").rename(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalogue', required=True)
    p.add_argument('--dust-map', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--mask', action='append', default=[], help='Lost-fraction percent=mask.h5, repeatable')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    masks = [(float(s.split('=', 1)[0]), s.split('=', 1)[1]) for s in args.mask]
    reconstruct(args.catalogue, args.dust_map, args.output_dir, masks, args.seed)


if __name__ == '__main__':
    main()
