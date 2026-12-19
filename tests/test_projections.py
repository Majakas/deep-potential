"""`deeppot.projections`, the data-only projection figures: units and coordinates, the epicycle J_R,
the velocity-error propagation, the limits presets, and a small end-to-end run of the three families.

Synthetic samples only, so these run without any dataset.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from deeppot import astrometry, projections as P


def cloud(n=4000, seed=0, with_feh=True, with_astrom=False, physical=True):
    """Stars inside 4 kpc of the Sun, rotating about the Galactic centre at about 8.277 kpc."""
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(n, 3)) * [1.2, 1.2, 0.5]
    pos = pos[np.linalg.norm(pos, axis=1) < 3.9]
    n = len(pos)
    vel = np.column_stack([rng.normal(0.0, 0.3, n), rng.normal(-0.05, 0.25, n), rng.normal(0.0, 0.2, n)])
    eta = np.hstack([pos, vel]).astype('f4')
    feh = rng.normal(-0.4, 0.3, n) if with_feh else None
    if with_feh:
        feh[rng.random(n) < 0.25] = np.nan
    kw = {}
    if with_astrom:
        a = astrometry.eta_to_astrometry(eta.astype('f8'))
        kw = dict(astrom=a, astrom_errors=np.abs(a) * 0.0 + np.array([0, 0, 0.02, 0.02, 0.02, 1.0]))
    return P.ProjectionSample(eta, theta=None if feh is None else feh[:, None],
                              theta_names=['feh'] if with_feh else [], physical=physical, **kw)


# ---------------------------------------------------------------------------
# Units and coordinates
# ---------------------------------------------------------------------------

def test_display_units_follow_the_benchmark():
    v = np.array([0.5, -1.0])
    assert np.allclose(P.display_values(v, 'vz'), 100 * v)
    assert np.allclose(P.display_values(v, 'vz', physical=False), v)
    assert np.allclose(P.display_values(v, 'cylvT'), -100 * v), 'v_phi is positive for rotation'
    assert np.allclose(P.display_values(v, 'phi'), v * 180 / np.pi)
    assert np.allclose(P.display_values(v, 'x'), v)


def test_labels_lose_units_for_non_physical_input():
    assert r'\mathrm{\ (km/s)}' in P.label('cylvR')
    assert r'(km/s)' not in P.label('cylvR', physical=False)
    assert r'(kpc)' not in P.label('x', physical=False)
    assert r'(deg)' in P.label('phi', physical=False), 'angles keep their unit'
    assert P.stem('phi', 'cth') == 'l_cth'


def test_cylRphi_is_zero_at_the_suns_azimuth_and_positive_towards_negative_y():
    eta = np.zeros((3, 6))
    eta[:, 0] = 1.0                 # a kpc towards the Galactic centre, on the Sun-centre line
    eta[:, 1] = [0.0, -1.0, 1.0]
    s = P.ProjectionSample(eta)
    v = s.display('cylRphi')
    assert abs(v[0]) < 1e-9
    assert v[1] > 0.9 and v[2] < -0.9
    assert np.allclose(v[1], -v[2])


def test_display_gives_actions_and_feh_and_caches():
    s = cloud()
    assert np.array_equal(s.display('Lz'), s.actions()['Lz'])
    assert np.array_equal(s.display('JR'), s.actions()['JR'])
    assert s.display('JR') is s.display('JR')
    assert np.array_equal(s.display('feh'), s.feh, equal_nan=True)
    assert s.has_feh.sum() < s.n
    assert cloud(with_feh=False).has_feh is None


def test_theta_names_must_match_theta():
    with pytest.raises(ValueError, match='theta_names'):
        P.ProjectionSample(np.zeros((3, 6)), theta=np.zeros((3, 2)), theta_names=['feh'])


# ---------------------------------------------------------------------------
# Epicycle J_R
# ---------------------------------------------------------------------------

def star(R, vR, vphi, solar, r0=P.R0):
    """eta of a star in the plane on the Sun's side of the centre (galactocentric x = -R, y = 0), moving
    with the given galactocentric v_R (outward) and v_phi (rotation)."""
    v_gal = np.array([-vR, vphi, 0.0])             # outward at x = -R is -x; rotation there is +y
    eta = np.zeros((1, 6))
    eta[0, 0] = -R + r0
    eta[0, 2] = -solar.z_sun
    eta[0, 3:] = (v_gal - np.asarray(solar.v_sun)) / astrometry.V_UNIT
    return eta


def test_a_circular_orbit_has_no_radial_action():
    solar = P.Solar()
    a = P.epicycle_actions(star(8.0, 0.0, solar.v_c, solar), solar=solar)
    assert a['Lz'][0] == pytest.approx(8.0 * solar.v_c)
    assert abs(a['JR'][0]) < 1e-9


def test_radial_action_at_the_guiding_radius_is_vR2_over_2kappa():
    solar = P.Solar()
    R, vR = 8.0, 40.0
    a = P.epicycle_actions(star(R, vR, solar.v_c, solar), solar=solar)
    kappa = np.sqrt(2) * solar.v_c / R
    assert a['JR'][0] == pytest.approx(vR ** 2 / (2 * kappa))


def test_radial_action_grows_with_the_distance_from_the_guiding_radius():
    solar = P.Solar()
    Rg = 8.0
    # at R = Rg + 0.5 with L_z of the guiding radius Rg: v_phi = Rg v_c / R
    a = P.epicycle_actions(star(Rg + 0.5, 0.0, Rg * solar.v_c / (Rg + 0.5), solar), solar=solar)
    kappa = np.sqrt(2) * solar.v_c / Rg
    assert a['JR'][0] == pytest.approx(0.5 * kappa * 0.25)


def test_guiding_radius_floor_is_counted():
    solar = P.Solar()
    eta = np.vstack([star(8.0, 0.0, solar.v_c, solar), star(8.0, 0.0, 1.0, solar)])    # the second has |L_z| = 8 km/s kpc
    a = P.epicycle_actions(eta, solar=solar)
    assert a['fraction_floored'] == pytest.approx(0.5)
    assert np.isfinite(a['JR']).all()


# ---------------------------------------------------------------------------
# Per-star velocity errors
# ---------------------------------------------------------------------------

def test_cylindrical_velocities_agree_with_the_benchmark_coordinates():
    s = cloud(1000, with_astrom=True)
    v = P.cylindrical_velocities(s.astrom, s.r0)
    ref = np.stack([s.display('cylvR'), s.display('cylvT'), s.display('cylvz')], 1)
    assert np.abs(v - ref).max() < 0.5      # float32 eta against the float64 round trip, km/s


def test_velocity_errors_are_zero_without_errors_and_linear_in_them():
    s = cloud(500, with_astrom=True)
    zero = P.velocity_errors(s.astrom, 0 * s.astrom_errors, s.r0)
    assert np.allclose(zero, 0)
    one = P.velocity_errors(s.astrom, s.astrom_errors, s.r0)
    two = P.velocity_errors(s.astrom, 2 * s.astrom_errors, s.r0)
    assert (one > 0).all()
    assert np.allclose(two / one, 2, rtol=2e-2)


def test_a_radial_velocity_error_alone_gives_the_projection_of_the_line_of_sight():
    s = cloud(200, with_astrom=True)
    e = np.zeros_like(s.astrom_errors)
    e[:, 5] = 3.0
    sig = P.velocity_errors(s.astrom, e, s.r0)
    # the error is 3 km/s along the line of sight: its components are 3 times the unit vector's
    eta = astrometry.astrometry_to_eta(s.astrom)
    los = eta[:, :3] / np.linalg.norm(eta[:, :3], axis=1, keepdims=True)
    x, y = eta[:, 0] - s.r0, eta[:, 1]
    R = np.hypot(x, y)
    expected_R = 3.0 * np.abs((x * los[:, 0] + y * los[:, 1]) / R)
    expected_phi = 3.0 * np.abs((y * los[:, 0] - x * los[:, 1]) / R)
    assert np.allclose(sig[:, 0], expected_R, rtol=1e-3, atol=1e-6)
    assert np.allclose(sig[:, 1], expected_phi, rtol=1e-3, atol=1e-6)
    assert np.allclose(sig[:, 2], 3.0 * np.abs(los[:, 2]), rtol=1e-3, atol=1e-6)


# ---------------------------------------------------------------------------
# Figures and limits
# ---------------------------------------------------------------------------

def test_counts_figure_record_matches_the_histogram():
    rng = np.random.default_rng(1)
    x, y, w = rng.normal(size=(3, 5000))
    w = np.abs(w) + 0.5
    fig, rec = P.counts_figure(x, y, w, ('x', 'y'), [(-3, 3), (-3, 3)])
    h = np.histogram2d(x, y, bins=64, range=[[-3, 3], [-3, 3]], weights=w)[0]
    assert rec['colour_max'] == h.max()
    assert rec['bins'] == [64, 64] and rec['scale'] == 'log'
    assert rec['fraction_inside_limits'] == pytest.approx(h.sum() / w.sum())
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_count_floor_and_linear_records():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(2, 20000))
    fig, rec = P.counts_figure(x, y, np.ones(len(x)), ('x', 'y'), [(-3, 3), (-3, 3)], vmin=5, bins=(40, 30))
    assert rec['colour_min'] == 5 and rec['bins'] == [40, 30]
    assert 0 < rec['fraction_of_stars_in_bins_below_colour_min'] < 1
    fig2, rec2 = P.counts_figure(x, y, np.ones(len(x)), ('x', 'y'), [(-3, 3), (-3, 3)], linear=True)
    assert rec2['scale'] == 'linear' and rec2['colour_min'] == 0.0
    import matplotlib.pyplot as plt
    plt.close(fig); plt.close(fig2)


def test_count_colourbar_only_marks_clipped_filled_bins():
    import matplotlib.pyplot as plt

    lims = [(0, 2), (0, 2)]
    xy = np.full(6, 0.5)
    for linear in (False, True):
        fig, _ = P.counts_figure(xy, xy, np.ones(6), ('x', 'y'), lims, vmin=5, bins=2, linear=linear)
        assert fig.axes[0].collections[0].colorbar.extend == 'neither'
        plt.close(fig)

    data = np.array([[0, 5], [0, 20]])
    flow = np.array([[0, 1], [0, 24]])
    fig, _ = P.density_from_counts(data, flow, 25, 25, ('x', 'y'), lims, vmin=5, count_max=20)
    assert fig.axes[0].collections[0].colorbar.extend == 'neither'
    assert fig.axes[2].collections[0].colorbar.extend == 'both'
    plt.close(fig)


def test_auto_limit_follows_the_benchmark_rule():
    v = np.linspace(0, 10, 1001)
    low, high = np.percentile(v, [1, 99])
    margin = 0.2 * (high - low)
    assert P.auto_limit(v, 'x') == pytest.approx((low - margin, high + margin))
    assert P.auto_limit(v, 'phi') == (180, -180)
    assert P.auto_limit(v, 'cth') == (-1, 1)
    assert P.auto_limit(v, 'r')[0] == 0
    assert P.auto_limit(v - 20, 'cylR')[0] == 0 and P.auto_limit(v - 20, 'JR')[0] == 0


def test_gaia_preset_needs_physical_units_and_unknown_presets_fail():
    s = cloud(500, physical=False)
    with pytest.raises(ValueError, match='physical'):
        P.resolve_preset('gaia_4kpc', s)
    with pytest.raises(ValueError, match='Unknown'):
        P.resolve_preset('nonsense', s)


def test_gaia_limits_are_the_vetted_table():
    lim = P.gaia_4kpc_limits(8.277)
    assert lim['cylR'] == (8.277 - 4, 8.277 + 4) and lim['phi'] == (180, -180)
    p = P.resolve_preset('gaia_4kpc', cloud(500), zoom_radius=0.6)
    assert p['zoom_limits']['z'] == pytest.approx((P.Solar().z_sun-.6, P.Solar().z_sun+.6))
    assert p['zoom_limits']['vz'] == P.GAIA_600PC_LIMITS['vz']
    assert p['action_bins'] == (160, 70) and p['count_vmin'][('x', 'y')] == 50
    other = P.resolve_preset('gaia_4kpc', cloud(500), zoom_radius=1.0)
    assert other['zoom_limits']['z'] != p['zoom_limits']['z']


def test_gaia_preset_of_another_radius_widens_positions_and_actions_only():
    s = cloud(500)
    four, six = P.resolve_preset('gaia_4kpc', s), P.resolve_preset('gaia_6kpc', s)
    assert four['limits'] == P.gaia_4kpc_limits(s.r0, s.solar.z_sun)      # gaia_4kpc is unchanged
    assert four['action_limits'] == P.GAIA_ACTION_LIMITS and four['action_bins'] == P.GAIA_ACTION_BINS
    assert set(six['limits']) == set(four['limits'])
    assert six['limits']['x'] == (-6, 6) and six['limits']['r'] == (0, 6)
    assert six['limits']['cylR'] == pytest.approx((s.r0 - 6, s.r0 + 6))
    assert six['limits']['z'] == pytest.approx((s.solar.z_sun - 6, s.solar.z_sun + 6))
    for d in ('vx', 'vy', 'vz', 'cylvR', 'cylvz', 'cylvT'):                # velocity windows stay GDR3's
        assert six['limits'][d] == four['limits'][d]
    lz, jr = six['action_limits']['Lz'], six['action_limits']['JR']
    assert lz[0] < 800 and lz[1] > 2400 and jr[1] > 250
    assert six['action_bins'] == (round((lz[1] - lz[0]) / 10), round(jr[1] / 3.6))   # GDR3's bin widths
    assert P.gaia_preset_radius('gaia_6kpc') == 6 and P.gaia_preset_radius('gaia_4.5kpc') == 4.5
    assert not P.is_gaia_preset('auto') and not P.is_gaia_preset('gaia_kpc') and not P.is_gaia_preset(None)


def test_display_height_shifts_with_sun_but_survey_radius_and_latitude_do_not():
    h = .0208
    eta = np.zeros((2, 6))
    eta[:, 0] = [.1, .2]
    eta[1, 2] = -h
    sample = P.ProjectionSample(eta, solar=P.Solar(z_sun=h))
    for height in ('z', 'cylz'):
        np.testing.assert_allclose(sample.display(height), [h, 0.])
        assert P.gaia_4kpc_limits(z_sun=h)[height] == (h-4., h+4.)
    r = np.linalg.norm(eta[:, :3], axis=1)
    np.testing.assert_allclose(sample.coords['r'], r)
    np.testing.assert_allclose(sample.coords['cth'], eta[:, 2]/r)


def test_label_windows_cover_the_range():
    w = P.label_windows((-2.0, 0.5), 0.25, 0.125)
    assert len(w) == 19 and w[0] == (-2.0, -1.75) and w[-1][1] == pytest.approx(0.5)
    a = P.GAIA_ABSMAG
    assert len(P.label_windows(a['window_range'], a['width'], a['step'])) == 23


# ---------------------------------------------------------------------------
# The three families
# ---------------------------------------------------------------------------

EXPECTED = {
    'spatial': {f'sample_counts_{s}.png' for s in ['x_y', 'cylR_cylz', 'cylRphi_cylz', 'r_l', 'l_cth']},
    '6d': {f'sample_counts_{s}.png' for s in ['cylvR_cylvT', 'z_vz', 'r_vr', 'cylvz_cylvT',
                                               'cylvR_cylvT_r600pc', 'z_vz_r600pc']}
           | {f'1d_sample_counts_{s}.png' for s in ['cartesian', 'spherical', 'cylindrical']}
           | {'sample_counts_Lz_JR.png', 'sample_counts_Lz_JR_r600pc.png'}
           | {f'{k}_phi_z_R_in_{t}.png' for k in ['sample_dispersion', 'median_sigma'] for t in ['R_z', 'x_y']},
    'feh': {'1d_feh.png', 'median_feh_vz_vphi.png', 'median_feh_R_z.png', 'median_feh_x_y.png'},
}


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp('projections')
    s = cloud(20000, with_astrom=True)      # enough stars for bins of 20 in the x-y maps
    rec = P.draw_figures(s, out, 'gaia_4kpc', dict(linear_zoom=True))
    return out, rec, s


def test_every_family_writes_its_figures(run):
    out, rec, s = run
    for family, names in EXPECTED.items():
        files = {p.name for p in (out / family).iterdir() if p.suffix == '.png'}
        assert names <= files, (family, names - files)
    assert (out / '6d/sample_counts_Lz_JR_r600pc_linear.png').is_file()
    assert {p.name for p in (out / 'feh/gifs').iterdir()} == {f'sample_counts_{a}_{b}_fraction.gif'
                                                               for a, b in P.LABEL_ANIMATIONS}
    assert set(rec['families']) == {'spatial', '6d', 'feh'} and set(rec['skipped']) == {'absmag', 'pop'}
    assert rec['stars_with_feh'] == int(s.has_feh.sum()) and rec['stars_with_absmag'] is None


def test_record_is_complete_and_serialisable(run):
    _, rec, s = run
    json.dumps(rec)
    assert rec['stars_shown'] == s.n and rec['preset'] == 'gaia_4kpc'
    assert rec['limits']['cylR'] == [P.R0 - 4, P.R0 + 4]
    assert set(rec['fraction_outside_limits']) == set(rec['limits'])
    fig = rec['families']['spatial']['figures']['sample_counts_x_y']
    assert fig['colour_min'] == 50 and fig['bins'] == [64, 64]
    zoom = rec['families']['6d']['figures']['sample_counts_cylvR_cylvT_r600pc']
    assert zoom['n_stars'] == rec['zoom']['n_stars'] == int((s.coords['r'] < 0.6).sum())
    assert rec['families']['6d']['actions']['v_c_flat_km_s'] == P.Solar().v_c
    assert len(rec['families']['feh']['animations']) == len(P.LABEL_ANIMATIONS)
    assert len(rec['families']['feh']['feh_windows']) == 19
    assert rec['families']['feh']['label_fraction']['overall'] == pytest.approx(s.has_feh.mean())


def test_absmag_draws_the_label_figures_into_its_own_folder(tmp_path):
    """The absolute magnitude is a label family like [Fe/H]: the same figures, named by the column, in absmag/."""
    s = cloud(6000)
    rng = np.random.default_rng(3)
    absmag = rng.normal(0.5, 1.0, s.n)
    labelled = P.ProjectionSample(s.eta, theta=np.column_stack([s.feh, absmag]), theta_names=['feh', 'absmag'])
    rec = P.draw_figures(labelled, tmp_path, 'gaia_4kpc', dict(families=['absmag']))
    files = {p.name for p in (tmp_path / 'absmag').iterdir() if p.suffix == '.png'}
    assert files == {'1d_absmag.png', 'median_absmag_vz_vphi.png', 'median_absmag_R_z.png', 'median_absmag_x_y.png'}
    assert {p.name for p in (tmp_path / 'absmag/gifs').iterdir()} == {f'sample_counts_{a}_{b}_fraction.gif'
                                                                     for a, b in P.LABEL_ANIMATIONS}
    family = rec['families']['absmag']
    assert len(family['absmag_windows']) == 23 and family['absmag_windows'][0] == (-3.0, -2.5)
    assert family['animations'][0]['frames'][0]['absmag_window'] == [-3.0, -2.5]
    assert rec['stars_with_absmag'] == s.n and not (tmp_path / 'feh').exists()
    # Without a preset of its own, `auto` windows the label from its percentiles.
    auto = P.draw_figures(labelled, tmp_path / 'auto', 'auto', dict(families=['absmag'], figures=['1d_absmag']))
    lo, hi = auto['families']['absmag']['absmag_windows'][0][0], auto['families']['absmag']['absmag_windows'][-1][1]
    assert lo == pytest.approx(np.percentile(absmag, 0.5), abs=1e-6) and hi > np.percentile(absmag, 99)


def test_a_second_run_into_the_same_folders_is_refused(run):
    out, _, s = run
    with pytest.raises(FileExistsError):
        P.draw_figures(s, out, 'gaia_4kpc', dict(families=['spatial']))


def test_families_and_figures_select_a_subset(tmp_path):
    s = cloud(3000)
    rec = P.draw_figures(s, tmp_path, 'gaia_4kpc',
                              dict(families=['spatial', '6d'], figures=['sample_counts_x_y', 'sample_counts_Lz_JR']))
    assert {p.name for p in (tmp_path / 'spatial').iterdir()} == {'sample_counts_x_y.png'}
    assert {p.name for p in (tmp_path / '6d').iterdir()} == {'sample_counts_Lz_JR.png'}
    assert not (tmp_path / 'feh').exists() and 'feh' not in rec['families']
    with pytest.raises(ValueError, match='Unknown projection families'):
        P.draw_figures(s, tmp_path / 'x', 'gaia_4kpc', dict(families=['nope']))


def test_missing_inputs_are_skipped_with_a_reason(tmp_path):
    s = cloud(3000, with_feh=False)         # no [Fe/H], no astrometry
    rec = P.draw_figures(s, tmp_path, 'gaia_4kpc', dict(zoom_radius=None))
    assert set(rec['families']) == {'spatial', '6d'}
    assert 'feh' in rec['skipped'] and 'velocity_errors' in rec['skipped']
    assert rec['zoom'] is None
    assert not any('r600pc' in p.name for p in (tmp_path / '6d').iterdir())
    assert not (tmp_path / 'feh').exists()


def test_a_dataset_without_physical_units_uses_auto_limits_and_skips_actions(tmp_path):
    s = cloud(3000, physical=False)
    rec = P.draw_figures(s, tmp_path, 'auto', dict(families=['spatial', '6d']))
    assert rec['preset'] == 'auto' and rec['physical_units'] is False
    assert 'actions' in rec['skipped'] and 'velocity_errors' in rec['skipped']
    assert not (tmp_path / '6d/sample_counts_Lz_JR.png').exists()
    assert rec['limits']['phi'] == [180, -180]
    assert (tmp_path / 'spatial/sample_counts_x_y.png').is_file()


def test_module_loads_no_flow_or_potential_code():
    """The df diagnostics stage imports this module and must not need a model (or a GPU)."""
    code = ("import sys\n"
            "for m in ('deeppot.potential', 'deeppot.fit_all', 'deeppot.flow_sampling'):\n"
            "    sys.modules[m] = None\n"
            "from deeppot import projections\n")
    subprocess.run([sys.executable, '-c', code], check=True)


# ---------------------------------------------------------------------------
# The flow side: significance, the three-panel figure, the flow-to-flow spread
# ---------------------------------------------------------------------------

def gaussian_pair(n_data, n_flow, flow_scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(2, n_data))
    xs, ys = flow_scale * rng.normal(size=(2, n_flow))
    return x, y, xs, ys


def test_significance_matches_the_benchmarks_third_panel():
    """The same arithmetic as `flow_benchmarking.plot_simple_2d_marginal`: its significance panel is read
    back from the figure it draws."""
    import matplotlib.pyplot as plt
    from deeppot import flow_benchmarking as fb, utils
    rng = np.random.default_rng(3)
    train = rng.normal(size=(30000, 6)).astype('f4')
    sample = (rng.normal(size=(12000, 6)) * [1.1, 1, 1, 1, 1, 1]).astype('f4')
    weights = rng.uniform(0.5, 1.5, len(train))
    lims = [(-3, 3), (-3, 3)]
    fb.plot_simple_2d_marginal(utils.calc_coords(sample, (0, 0, 0), (8.277, 0, 0)),
                               utils.calc_coords(train, (0, 0, 0), (8.277, 0, 0)), weights, 'x', 'y', lims=lims,
                               fixed_layout=True)
    fig = plt.gcf()
    panels = [im.get_array() for ax in fig.axes for im in ax.images if np.shape(im.get_array()) == (64, 64)]
    plt.close(fig)
    assert len(panels) == 1
    nt = np.histogram2d(train[:, 0], train[:, 1], bins=64, range=lims, weights=weights)[0]
    ns = np.histogram2d(sample[:, 0], sample[:, 1], bins=64, range=lims)[0]
    mine = P.significance(nt, ns, weights.sum(), len(sample))
    got = np.ma.filled(np.ma.masked_invalid(panels[0]).astype(float), np.nan)
    assert np.allclose(mine.T, got, atol=1e-7, equal_nan=True)


def test_significance_is_unit_normal_for_equal_densities_and_flags_a_difference():
    edges = [(-3, 3), (-3, 3)]
    x, y, xs, ys = gaussian_pair(400000, 100000)
    nt = np.histogram2d(x, y, bins=64, range=edges)[0]
    ns = np.histogram2d(xs, ys, bins=64, range=edges)[0]
    dn = P.significance(nt, ns, len(x), len(xs))
    populated = (nt > 100) & (ns > 25)
    assert abs(dn[populated].mean()) < 0.1 and 0.9 < dn[populated].std() < 1.1
    # a flow 20% too wide has too few stars at the centre and too many in the wings
    x, y, xs, ys = gaussian_pair(400000, 100000, flow_scale=1.2)
    ns = np.histogram2d(xs, ys, bins=64, range=edges)[0]
    dn = P.significance(np.histogram2d(x, y, bins=64, range=edges)[0], ns, len(x), len(xs))
    c = np.linspace(-3, 3, 65)
    c = 0.5 * (c[1:] + c[:-1])
    r = np.hypot(*np.meshgrid(c, c, indexing='ij'))
    assert dn[r < 0.5].mean() < -2 and dn[(r > 2) & (r < 2.8)].mean() > 0.5
    assert np.nanmin(dn) < -5 < 5 < np.nanmax(dn)


def test_density_figure_resolves_three_panels():
    import matplotlib.pyplot as plt
    x, y, xs, ys = gaussian_pair(40000, 10000, flow_scale=1.15)
    w = np.full(len(x), 2.0)
    fig, rec = P.density_figure(x, y, w, xs, ys, ('x', 'y'), [(-3, 3), (-3, 3)], vmin=5)
    assert len(fig.axes) == 6        # three panels and their colourbars
    assert rec['n_data'] == w.sum() and rec['n_flow'] == len(xs) and rec['bins'] == [64, 64]
    nt = np.histogram2d(x, y, bins=64, range=[[-3, 3], [-3, 3]], weights=w)[0]
    shown = np.histogram2d(xs, ys, bins=64, range=[[-3, 3], [-3, 3]])[0] * w.sum() / len(xs)
    assert rec['colour_max'] == max(nt.max(), shown.max()) and rec['colour_min'] == 5
    assert rec['significance']['range'] == [-5, 5] and rec['significance']['n_bins_drawn'] > 0
    assert rec['significance']['bins_below'] + rec['significance']['bins_above'] > 0
    assert rec['fraction_inside_limits']['data'] > 0.99
    plt.close(fig)


def test_flow_spread_is_calibrated_on_noise_and_sees_a_wider_flow():
    n, F, edges = 100000, 4, [(-3, 3), (-3, 3)]
    def counts(scales, seed):
        rng = np.random.default_rng(seed)
        return np.stack([np.histogram2d(*(s * rng.normal(size=(2, n))), bins=64, range=edges)[0] for s in scales])
    R, mean = P.flow_spread(counts([1] * F, 1), n)
    populated = mean >= 20
    assert R[populated].size > 500
    assert abs((R[populated] ** 2).mean() - 1) < 0.05
    assert abs(R[populated].std() - 1 / np.sqrt(2 * (F - 1))) < 0.05
    R3, mean3 = P.flow_spread(counts([1, 1, 1, 1.1], 2), n)       # one flow 10% too wide
    assert (R3[mean3 >= 20] ** 2).mean() > 1.15
    with pytest.raises(ValueError, match='at least two'):
        P.flow_spread(counts([1], 3), n)


def test_spread_figure_and_member_blocks():
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(4)
    counts = [3000, 2500, 2400]                  # unequal shares
    eta = rng.normal(size=(sum(counts), 6)).astype('f4')
    flow = P.ProjectionSample(eta, member=P.member_of_rows(counts))
    assert np.array_equal(np.bincount(flow.member), counts)
    blocks = P.member_blocks(flow, 'x', 'y')
    assert [len(b[0]) for b in blocks] == [2400] * 3
    assert np.array_equal(blocks[1][0], flow.display('x')[flow.member == 1][:2400]), 'the leading rows of each flow'
    fig, rec = P.spread_figure(blocks, ('x', 'y'), [(-3, 3), (-3, 3)])
    assert rec['n_flows'] == 3 and rec['n_per_flow'] == 2400
    assert rec['sampling_noise_scatter'] == pytest.approx(0.5)
    plt.close(fig)
    fig, rec = P.spread_figure(blocks, ('x', 'y'), [(-3, 3), (-3, 3)], bins=8)      # coarse enough to have counts
    assert rec['n_bins_drawn'] > 20 and abs(rec['mean_R2_of_drawn_bins'] - 1) < 0.3, 'iid draws: sampling noise only'
    plt.close(fig)
    with pytest.raises(ValueError, match='equal sample sizes'):
        P.spread_figure([blocks[0], (blocks[1][0][:10], blocks[1][1][:10])], ('x', 'y'), [(-3, 3), (-3, 3)])
    with pytest.raises(ValueError, match='member index'):
        P.member_blocks(P.ProjectionSample(eta), 'x', 'y')
    with pytest.raises(ValueError, match='member'):
        P.ProjectionSample(eta, member=np.zeros(3))


FIGURES_WITH_FLOW = (
    [f'sample_counts_{s}' for s in ['x_y', 'cylR_cylz', 'cylRphi_cylz', 'r_l', 'l_cth', 'cylvR_cylvT', 'z_vz', 'r_vr',
                                   'cylvz_cylvT', 'Lz_JR', 'cylvR_cylvT_r600pc', 'z_vz_r600pc', 'Lz_JR_r600pc']]
    + [f'spread_{s}' for s in ['x_y', 'cylvR_cylvT']]
    + ['1d_sample_counts_cartesian', 'sample_dispersion_phi_z_R_in_x_y', 'sample_dispersion_phi_z_R_in_R_z',
       'median_sigma_phi_z_R_in_x_y', '1d_feh', 'median_feh_x_y', 'median_feh_R_z', 'sample_counts_x_y_fraction'])


def flow_draw(n=7500, parts=3, seed=7, with_feh=True):
    """A draw of `parts` flows in blocks (the cloud keeps the stars inside 4 kpc, so its size is not exactly n)."""
    s = cloud(n, seed=seed, with_feh=with_feh)
    counts = [len(a) for a in np.array_split(np.arange(s.n), parts)]
    return P.ProjectionSample(s.eta, theta=s.theta, theta_names=s.theta_names, member=P.member_of_rows(counts))


@pytest.fixture(scope='module')
def flow_run(tmp_path_factory):
    out = tmp_path_factory.mktemp('projections_flow')
    data = cloud(30000, with_astrom=True)       # enough stars for bins of 20 in the x-y maps
    flow = flow_draw(30000)
    rec = P.draw_figures(data, out, 'gaia_4kpc', dict(spread=True, figures=FIGURES_WITH_FLOW), flow=flow)
    return out, rec, data, flow


def test_with_a_flow_each_pair_has_three_panels_and_no_file_is_a_flow_copy(flow_run):
    out, rec, _, flow = flow_run
    spatial = {p.name for p in (out / 'spatial').iterdir()}
    assert {'sample_counts_x_y.png', 'sample_counts_r_l.png'} <= spatial
    six_d = {p.name for p in (out / '6d').iterdir()}
    assert {'sample_counts_Lz_JR.png', 'sample_counts_cylvz_cylvT.png'} <= six_d
    assert not any('_flow' in p.name or 'sample_density' in p.name for p in out.rglob('*') if p.is_file())
    fig = rec['families']['spatial']['figures']['sample_counts_x_y']
    assert fig['n_flow'] == flow.n and fig['significance']['n_bins_drawn'] > 0
    assert rec['flow']['rows_per_member'] == [int(c) for c in np.bincount(flow.member)] and rec['flow']['n_members'] == 3


def test_the_zooms_have_the_flow_by_default_and_the_spread_is_per_pair(flow_run):
    out, rec, _, flow = flow_run
    six_d = rec['families']['6d']['figures']
    assert rec['flow']['zoom_with_flow']
    for name in ['sample_counts_cylvR_cylvT_r600pc', 'sample_counts_z_vz_r600pc']:
        assert six_d[name]['n_flow'] > 0 and six_d[name]['n_stars'] == rec['zoom']['n_stars']
    assert rec['families']['6d']['actions']['figures']['sample_counts_Lz_JR_r600pc']['n_flow'] > 0
    assert {'spread_x_y.png'} == {n for n in (p.name for p in (out / 'spatial').iterdir()) if n.startswith('spread')}
    sp = six_d['spread_cylvR_cylvT']
    assert sp['n_flows'] == 3 and sp['n_per_flow'] == int(np.bincount(flow.member).min()), 'the leading rows of each flow'


def test_zoom_flow_false_keeps_the_zooms_to_the_data(tmp_path):
    rec = P.draw_figures(cloud(5000), tmp_path, 'gaia_4kpc', dict(families=['6d'], zoom_flow=False,
                         figures=['sample_counts_z_vz_r600pc', 'sample_counts_Lz_JR_r600pc', 'sample_counts_z_vz']),
                         flow=flow_draw())
    figures = rec['families']['6d']['figures']
    assert 'n_flow' not in figures['sample_counts_z_vz_r600pc'] and not rec['flow']['zoom_with_flow']
    assert 'n_flow' not in rec['families']['6d']['actions']['figures']['sample_counts_Lz_JR_r600pc']
    assert 'n_flow' in figures['sample_counts_z_vz']


def test_a_draw_with_no_row_inside_the_zoom_leaves_the_zoom_to_the_data(tmp_path):
    far = flow_draw()
    far = P.ProjectionSample(far.eta[far.coords['r'] > 1.0], member=far.member[far.coords['r'] > 1.0])
    rec = P.draw_figures(cloud(5000), tmp_path, 'gaia_4kpc', dict(families=['6d'], figures=['sample_counts_z_vz_r600pc']),
                         flow=far)
    assert 'zoom_flow' in rec['skipped'] and not rec['flow']['zoom_with_flow']
    assert (tmp_path / '6d/sample_counts_z_vz_r600pc.png').is_file()


def test_the_maps_and_animations_carry_the_flow_and_the_difference(flow_run):
    out, rec, _, flow = flow_run
    json.dumps(rec)         # the stage writes the record to metadata.json: numpy scalars would fail it
    maps = rec['families']['6d']['maps']['figures']
    assert set(maps) == {'sample_dispersion_phi_z_R_in_x_y', 'sample_dispersion_phi_z_R_in_R_z',
                         'median_sigma_phi_z_R_in_x_y'}
    for panel in maps['sample_dispersion_phi_z_R_in_x_y']:
        assert panel['flow']['n_bins_drawn'] > 0 and panel['difference']['range'] == [-5.0, 5.0]
        assert panel['difference']['n_bins_drawn'] > 0
    assert all('flow' not in panel for panel in maps['median_sigma_phi_z_R_in_x_y']), 'the draw has no per-star errors'
    feh = rec['families']['feh']
    assert 'difference' in feh['median_feh']['median_feh_x_y']
    assert feh['one_d']['1d_feh']['y_scale'] == 'log' and 'significance' in feh['one_d']['1d_feh']['panels']['feh']
    [animation] = feh['animations']
    assert animation['file'] == 'sample_counts_x_y_fraction.gif' and animation['with_flow']
    assert all('n_flow' in frame for frame in animation['frames'])
    assert (out / 'feh/gifs/sample_counts_x_y_fraction.gif').is_file() and (out / 'feh/median_feh_R_z.png').is_file()


def test_one_d_figures_have_a_log_axis_and_a_pull_row_beneath_each_row_of_panels(flow_run):
    out, rec, _, _ = flow_run
    one_d = rec['families']['6d']['figures']['1d_sample_counts_cartesian']
    assert one_d['y_scale'] == 'log' and set(one_d['panels']) == set(one_d['dims'])
    for dim, panel in one_d['panels'].items():
        assert 0 < panel['floor'] < 1 and panel['significance']['range'] == [-5.0, 5.0]
    assert (out / '6d/1d_sample_counts_cartesian.png').is_file()


def test_histogram_figure_layout_with_and_without_a_flow():
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(2)
    dims = ['x', 'y', 'z', 'cylvR']
    values = {d: rng.normal(size=20000) for d in dims}
    lims = {d: (-4, 4) for d in dims}
    fig, rec = P.histogram_figure(values, np.ones(20000), dims, lims, n_rows=2)
    assert len(fig.axes) == 4 and all(a.get_yscale() == 'log' for a in fig.axes) and 'significance' not in rec['panels']['x']
    plt.close(fig)
    fig, rec = P.histogram_figure(values, np.ones(20000), dims, lims, n_rows=2,
                                  flow_values={d: rng.normal(size=8000) for d in dims})
    assert len(fig.axes) == 8                               # a pull row under each of the two rows of panels
    ys = sorted({round(a.get_position().y0, 3) for a in fig.axes}, reverse=True)
    assert len(ys) == 4 and [fig.axes[i].get_yscale() for i in (0, 1, 4, 5)] == ['log'] * 4
    assert rec['panels']['x']['significance']['n_bins_drawn'] > 0
    plt.close(fig)


@pytest.mark.parametrize('kind, flow_scale, flow_shift, at_least', [('median', 1.0, 0.0, None), ('sigma', 1.0, 0.0, None),
                                                                      ('median', 1.0, 0.6, 2.5), ('sigma', 1.6, 0.0, 1.8)])
def test_the_difference_in_sigmas_is_unit_normal_without_a_difference_and_sees_one(kind, flow_scale, flow_shift, at_least):
    """~100 data and ~70 flow rows per bin: a 0.6 sigma shift of the median is 0.6 / 0.19 = 3 errors, a flow 1.6 times
    as wide in sigma 0.6 / 0.25 = 2.4."""
    rng = np.random.default_rng(11)
    lo = [(-3, 3), (-3, 3)]

    def draw(n, scale, shift):
        x, y = rng.uniform(-3, 3, size=(2, n))
        return x, y, shift + scale * rng.normal(size=n)
    x, y, v = draw(400000, 1.0, 0.0)
    fx, fy, fv = draw(300000, flow_scale, flow_shift)
    _, stat, n, scale = P.bin_statistic(x, y, v, lo, kind, with_scale=True)
    _, fstat, fn, fscale = P.bin_statistic(fx, fy, fv, lo, kind, with_scale=True)
    z = P.statistic_difference(kind, stat, scale, n, fstat, fscale, fn)
    z = z[np.isfinite(z)]
    assert len(z) > 3000
    if at_least is None:
        assert abs(z.mean()) < 0.1 and 0.85 < z.std() < 1.15
    else:
        assert z.mean() > at_least


def test_bins_with_too_few_rows_have_no_statistic():
    x = y = np.zeros(10)
    _, stat, counts, _ = P.bin_statistic(x, y, np.arange(10.0), [(-1, 1), (-1, 1)], 'median')
    assert np.isnan(stat).all() and counts.max() == 10


def test_comparison_statistic_figures_are_three_columns_and_a_vertical_stack_without_a_flow():
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(5)
    n = 200000
    x, y = rng.uniform(-3, 3, size=(2, n))
    base = dict(dims=('x', 'y'), x=x, y=y, lims=[(-3, 3), (-3, 3)], kind='sigma', cmap='magma')
    flow = dict(x=x, y=y, values=rng.normal(size=n))
    panels = [dict(base, values=rng.normal(size=n), label=f'v{i}', flow=flow) for i in range(3)]
    fig, rec = P.statistic_figure(panels)
    assert len(fig.axes) == 18          # 3 x 3 panels and their colourbars
    corners = {(round(a.get_position().x0, 2), round(a.get_position().y0, 2)) for a in fig.axes}
    assert len({c[0] for c in corners}) == 3 and len({c[1] for c in corners}) == 6
    assert all('flow' in r and 'difference' in r for r in rec)
    plt.close(fig)
    fig, rec = P.statistic_figure([{k: v for k, v in p.items() if k != 'flow'} for p in panels], layout='column')
    assert len(fig.axes) == 6 and len({round(a.get_position().x0, 2) for a in fig.axes}) == 1
    assert all('flow' not in r for r in rec)
    plt.close(fig)
    with pytest.raises(ValueError, match='every panel'):
        P.statistic_figure([panels[0], {k: v for k, v in panels[1].items() if k != 'flow'}])


def test_a_flow_without_theta_or_members_is_skipped_with_a_reason(tmp_path):
    data = cloud(4000)
    flow = flow_draw(3000, parts=1, with_feh=False)
    flow.member = None
    rec = P.draw_figures(data, tmp_path, 'gaia_4kpc', dict(spread=True, zoom_radius=None,
                         figures=['sample_counts_x_y', 'spread_x_y', 'median_feh_x_y', '1d_feh']), flow=flow)
    assert 'feh_flow' in rec['skipped'] and 'spread' in rec['skipped']
    assert (tmp_path / 'feh/median_feh_x_y.png').is_file() and (tmp_path / 'feh/1d_feh.png').is_file()
    assert 'flow' not in rec['families']['feh']['median_feh']['median_feh_x_y'], 'the draw has no [Fe/H]: data alone'
    assert not (tmp_path / 'spatial/spread_x_y.png').exists() and (tmp_path / 'spatial/sample_counts_x_y.png').is_file()


def test_the_flow_must_share_units_r0_and_solar(tmp_path):
    data = cloud(2000)
    other = P.ProjectionSample(data.eta, solar=P.Solar(v_c=200.0))
    with pytest.raises(ValueError, match='share'):
        P.draw_figures(data, tmp_path, 'gaia_4kpc', flow=other)
    with pytest.raises(ValueError, match='share'):
        P.draw_figures(data, tmp_path, 'gaia_4kpc', flow=P.ProjectionSample(data.eta, r0=8.0))


# ---------------------------------------------------------------------------
# The df stage of deeppot.diagnostics: the projections_* suites
# ---------------------------------------------------------------------------

def stage_inputs(tmp_path, monkeypatch, member_counts=(1500, 1500), n_uniform=0, marked=True):
    """A catalogue (with [Fe/H], weights), its saved gradients and a plot draw of two flows, as the workflow lays them out."""
    import h5py
    from argparse import Namespace
    from deeppot import utils
    monkeypatch.chdir(tmp_path)
    star = cloud(4000, seed=3)
    eta = star.eta
    with h5py.File('input.h5', 'w') as f:
        f.create_dataset('eta', data=eta).attrs['r_out'] = 4.0
        f['weights'] = np.full(len(eta), 2.0, 'f4')
        utils.save_theta(f, star.theta, ['feh'])
    out = tmp_path / 'outputs/bestfit/data'
    (out / 'df_gradients_individual').mkdir(parents=True)
    for name in ('df_gradients_n2.h5', 'df_gradients_individual/df_gradients0.h5', 'df_gradients_individual/df_gradients1.h5'):
        with h5py.File(out / name, 'w') as f:
            f['eta'] = eta[:1000]
            f['lnp'] = f['lnf'] = np.zeros(1000)
            f['dlnp_deta'] = f['dlnf_deta'] = np.zeros((1000, 6))
    draw = cloud(sum(member_counts), seed=9, with_feh=False)
    counts = [int(c) for c in member_counts]
    with h5py.File(out / 'df_plot_samples_n2.h5', 'w') as f:
        f['eta'] = draw.eta[:sum(counts)] if draw.n >= sum(counts) else np.vstack([draw.eta] * 2)[:sum(counts)]
        if marked:
            f.attrs['n_uniform'] = n_uniform
            f.attrs['member_counts'] = counts
    (tmp_path / 'options.json').write_text(json.dumps(dict(df=dict(validation_frac=0.25))))
    (tmp_path / 'config.yaml').write_text('{}')
    config = dict(n_flows=2, n_potentials=0, input_data='input.h5', gaia_units=True,
                  plots=dict(suites=['projections_spatial', 'projections_6d', 'projections_feh'],
                             projections=dict(zoom_radius=None, spread=True, figures=[
                                 'sample_counts_x_y', 'spread_x_y', 'sample_counts_cylvR_cylvT',
                                 'median_feh_x_y', 'sample_dispersion_phi_z_R_in_x_y'])))
    args = Namespace(config='config.yaml', source='bestfit', output_dir='fresh', suites=None, members=None, plots=None,
                     include_experimental=False, max_samples=None, preview=False, limits_preset='gaia_4kpc',
                     limits_file=None, member_plots=False)
    return config, args, eta


def test_df_stage_draws_the_projection_suites_from_the_saved_draw(tmp_path, monkeypatch):
    """The stage reads the catalogue and the plot draw and loads no flow or potential; the record carries
    what was shown; one metadata.json for the stage."""
    from deeppot import diagnostics as d
    config, args, eta = stage_inputs(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, 'deeppot.potential', None)
    monkeypatch.setitem(sys.modules, 'deeppot.fit_all', None)
    meta = d.run_stage(config, json.loads((tmp_path / 'options.json').read_text()), args, 'df')
    root = tmp_path / 'fresh/df/ensemble/projections_3k'          # the draw's 3000 rows name the folder
    assert (root / 'spatial/sample_counts_x_y.png').is_file() and (root / 'spatial/spread_x_y.png').is_file()
    assert meta['projections']['folder'] == str(root.relative_to(tmp_path))
    assert (root / 'feh/median_feh_x_y.png').is_file(), 'the data have [Fe/H]'
    assert not (tmp_path / 'fresh/df/projections').exists() and not (tmp_path / 'fresh/projections_suites').exists()
    assert 'feh_flow' in meta['projections']['figures']['skipped'], 'the draw has none'
    rec = meta['projections']
    assert rec['data']['validation_rows_dropped'] == int(len(eta) * 0.25)
    assert rec['data']['stars_shown'] == rec['figures']['stars_shown'] <= len(eta) - int(len(eta) * 0.25)
    assert rec['flow']['member_counts'] == [1500, 1500] and rec['flow']['theta_names'] == []
    flow = rec['figures']['flow']
    assert flow['n_members'] == 2 and sum(flow['rows_per_member']) == flow['n_rows'] <= 3000 and flow['spread']
    assert any(i['path'].endswith('df_plot_samples_n2.h5') for i in meta['inputs'])
    assert 'projections.py' in meta['source_hashes']
    assert len(list((tmp_path / 'fresh/df').rglob('metadata.json'))) == 1


def test_df_stage_without_the_draw_shows_the_catalogue_alone(tmp_path, monkeypatch):
    from deeppot import diagnostics as d
    config, args, _ = stage_inputs(tmp_path, monkeypatch)
    (tmp_path / 'outputs/bestfit/data/df_plot_samples_n2.h5').unlink()
    config['plots']['suites'] = ['projections_spatial']
    meta = d.run_stage(config, json.loads((tmp_path / 'options.json').read_text()), args, 'df')
    assert (tmp_path / 'fresh/df/ensemble/projections_data/spatial/sample_counts_x_y.png').is_file()
    assert 'absent' in meta['projections']['skipped_flow'] and meta['projections']['figures']['flow'] is None


@pytest.mark.parametrize('n, label', [(1048576, '1M'), (4194304, '4.2M'), (2097152, '2.1M'), (262144, '260k'),
                                      (65536, '66k'), (3000, '3k'), (600, '600')])
def test_the_folder_names_the_size_of_the_draw(n, label):
    from deeppot import diagnostics as d
    assert d.sample_label(n) == label


def test_a_stage_directory_may_hold_other_folders_but_not_a_second_set_of_products(tmp_path, monkeypatch):
    """fit_all's per-flow folders sit in plots/df; the stage refuses only its own products."""
    from deeppot import diagnostics as d
    config, args, _ = stage_inputs(tmp_path, monkeypatch)
    (tmp_path / 'fresh/df/members/flow_0/checkpoint_1').mkdir(parents=True)
    (tmp_path / 'fresh/df/members/flow_0/checkpoint_1/loss.png').write_text('x')
    options = json.loads((tmp_path / 'options.json').read_text())
    d.run_stage(config, options, args, 'df')
    assert (tmp_path / 'fresh/df/members/flow_0/checkpoint_1/loss.png').read_text() == 'x'
    with pytest.raises(FileExistsError, match='projections_3k'):
        d.run_stage(config, options, args, 'df')
    # Another stage product of the same directory alone is refused too: the record is one metadata.json per stage.
    (tmp_path / 'fresh/df/ensemble/projections_3k/spatial/sample_counts_x_y.png').unlink()
    with pytest.raises(FileExistsError, match='metadata.json'):
        d.run_stage(config, options, args, 'df')


@pytest.mark.parametrize('kw, message', [(dict(marked=False), 'not a plot draw'),
                                         (dict(n_uniform=100), 'uniform-position rows')])
def test_df_stage_refuses_a_draw_that_is_not_proportional_to_the_df(tmp_path, monkeypatch, kw, message):
    """The master sample does not mark its uniform-position rows, so a draw without the marks is refused; one with
    uniform rows is not proportional to the DF."""
    from deeppot import diagnostics as d
    config, args, _ = stage_inputs(tmp_path, monkeypatch, **kw)
    with pytest.raises(ValueError, match=message):
        d.run_stage(config, json.loads((tmp_path / 'options.json').read_text()), args, 'df')


def test_the_potential_stage_leaves_the_projection_suites_to_the_df_stage():
    from deeppot import diagnostics as d
    assert set(d.PROJECTION_SUITES) <= set(d.SUITES)
    assert set(d.PROJECTION_SUITES.values()) == set(P.FAMILIES)
    paths = d.source_paths(dict(n_flows=3, n_potentials=1, input_data='x.h5', suffix='s'), 'bestfit')
    assert paths['plot_samples'] == 'outputs/bestfit/data/df_plot_samples_s_n3.h5'
    x0v0 = d.source_paths(dict(n_flows=3, n_potentials=1, input_data='x.h5'), 'x0v0_2')
    assert x0v0['plot_samples'] == 'outputs/bestfit/data/df_plot_samples_n3.h5', 'x0v0 members reuse the bestfit flows'


def test_the_workflow_draws_the_plot_sample_only_where_the_projections_run(tmp_path):
    """Dry run of the DAG: `sample_for_plots` is a job of each source that shows the projections, and of none
    otherwise (default `plots.projections.sources` is the best fit alone, so bootstrap members draw nothing)."""
    pytest.importorskip('snakemake')
    import yaml
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / 'data/bootstrap').mkdir(parents=True)
    for name in ('data.h5', 'data/bootstrap/stars_bootstrap_0.h5', 'data/bootstrap/stars_bootstrap_1.h5'):
        (tmp_path / name).write_bytes(b'')
    (tmp_path / 'options.json').write_text('{}')
    base = dict(input_data='data.h5', input_dir='data', input_basename='stars', n_flows=2, n_potentials=0,
                enable_bootstrap=True, n_bootstrap=2, n_flows_per_bootstrap=1, n_potentials_per_bootstrap=1)

    def jobs(plots, rule='sample_for_plots'):
        (tmp_path / 'config.yaml').write_text(yaml.safe_dump({**base, 'plots': plots}))
        run = subprocess.run([sys.executable, '-m', 'snakemake', '--snakefile', str(repo / 'workflow/Snakefile'),
                              '--workflow-profile', str(repo / 'workflow/profiles/local'), '-n', 'all_df_diagnostics'],
                             cwd=tmp_path, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-2000:]
        rows = [line.split() for line in run.stdout.splitlines() if line.split()[:1] == [rule]]
        return int(rows[0][1]) if rows else 0

    assert jobs(dict(suites=['projections_6d'])) == 1, 'the best fit only'
    assert jobs(dict(suites=['projections_6d'], projections=dict(sources='all'))) == 3
    assert jobs(dict(suites=['projections_6d'], projections=dict(sources=['bestfit', 'bootstrap_1']))) == 2
    assert jobs(dict(suites=['basic_plots'])) == 0, 'no projection suite, no draw'
