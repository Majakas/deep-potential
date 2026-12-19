"""Scientific reductions and file-only diagnostics, independent of trained models."""
from argparse import Namespace
from pathlib import Path
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from deeppot import diagnostics as d, plotting, utils
from deeppot import potential_benchmarking as pb
from deeppot import flow_benchmarking_df_gradients as fb


def cloud(n=3000):
    rng = np.random.default_rng(82)
    return np.column_stack([rng.uniform(-.75, .75, (n, 3)), rng.normal(0, .3, (n, 3))]).astype('f4')


def geometry(eta):
    attrs = dict(r_in=0., r_out=1.)
    valid = d.validity(None, attrs)
    geo, bins = d.make_geometry(eta, attrs, dict(map_spacing=.25, phase_bins=5, min_count=1,
        slab_z=[-.5, .5], phase_z=[-.8, .8], profile_spacing=.25, profile_z_points=9,
        slab_z_points=8), .25, False, (8., 0., 0.), (0., 0., 0.), valid)
    geo['gradient_key'] = 'dlnp_deta'
    return geo, bins, valid


def write_gradients(path, eta, lnp=None, grads=None):
    with h5py.File(path, 'w') as f:
        f['eta'] = eta
        f['lnp'] = np.zeros(len(eta)) if lnp is None else lnp
        f['lnf'] = f['lnp'][:]
        f['dlnp_deta'] = np.zeros_like(eta) if grads is None else grads
        f['dlnf_deta'] = f['dlnp_deta'][:]


def test_cuboid_planes_and_star_bins_use_galactic_height(tmp_path):
    attrs = dict(r_out=1.)
    valid = d.validity(None, attrs)
    eta = np.zeros((2, 6))
    eta[:, 2] = [-.2, 0.]
    settings = dict(slab_z=[-.03, .03], phase_z=[-.04, .04], min_count=1, slab_z_points=3,
                    velocity_limits={k: [-1., 1.] for k in ('vz', 'vR', 'vphi')})
    geo, bins = d.make_geometry(eta, attrs, settings, .25, False, (8., 0., -.2), (0., 0., 0.), valid)
    assert bins['x_y'].statistic(kind='count').sum() == 1
    assert bins['z_vz'].statistic(kind='count').sum() == 1
    np.testing.assert_allclose(np.unique(geo['slab_q'][:, 2]), [-.22, -.20, -.18])
    np.testing.assert_allclose(np.unique(geo['profile_q'][:, 2]), geo['profile_z']-.2)
    cat = tmp_path/'catalogue.h5'
    write_gradients(cat, eta)
    xy, phase = d.catalogue_counts(cat, geo, valid, phase=True)
    assert np.nansum(xy) == 1 and phase.sum() == 1


def test_alignment_checks_rows_outside_preview(tmp_path):
    eta = cloud(100)
    ref, one = tmp_path/'combined.h5', tmp_path/'one.h5'
    write_gradients(ref, eta); write_gradients(one, eta)
    data, lp, g, rows, info = d.load_saved_gradients(ref, [one], max_samples=3)
    assert rows.tolist() == [0, 49, 99]
    assert info['alignment_checked_all_rows']
    with h5py.File(one, 'r+') as f:
        f['eta'][20, 0] += 1
    with pytest.raises(ValueError, match='Unaligned eta rows'):
        d.load_saved_gradients(ref, [one], max_samples=3)


def test_magnitude_completeness_cdf_and_reconstructed_provider(tmp_path, monkeypatch):
    from deeppot.milkyway.selection_function import completeness_table, load_reconstructed
    radii = np.array([.01, .1, 1., 4.])
    magnitude = np.array([0., 5., 10., 15.])
    table = completeness_table(magnitude, np.ones(4), [0., 1.], radii)
    np.testing.assert_allclose(table[0], [.75, .5, .25, .25])
    assert np.all(np.diff(table, axis=1) <= 0)
    assert np.all(np.diff(table, axis=0) <= 0)
    dust = tmp_path/'dust.h5'
    with h5py.File(dust, 'w') as f:
        f['map_1/E_map_int'] = np.zeros((1, 12))
        f['distance_bins'] = [0., 4.]
    np.savez(tmp_path/'reference.npz', reddening=[0., 1.], radii=radii, completeness=table)
    metadata = dict(validated=False, dust_map=str(dust), nside=1)
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='contour checks'):
        load_reconstructed(tmp_path)
    metadata['validated'] = True
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    fn = load_reconstructed(tmp_path)
    np.testing.assert_allclose(fn(np.column_stack([radii, np.zeros((4, 2))])), table[0])


def test_basic_ensemble_reuses_original_panels(tmp_path, monkeypatch):
    import matplotlib.figure
    captured = {}
    def capture(fig, path, **kw):
        captured[Path(path).name] = [(a.get_title(), len(a.collections), [t.get_text() for t in a.texts])
                               for a in fig.axes]
    monkeypatch.setattr(matplotlib.figure.Figure, 'savefig', capture)
    monkeypatch.setattr(utils, 'get_phi_values', lambda m, q, **kw:
        (np.zeros(len(q)), -m*q, np.full(len(q), m)))
    limits, skipped = pb.benchmark_potential_ensemble([1., 3.], {'r_out': 1., 'r_in': 0.},
        lambda q: np.ones(len(q), bool), (8., 0., 0.), tmp_path/'basic',
        {'basic': {'potential': {'plots': ['rho_slices', 'rho_integrated', 'acc_integrated']}}},
        False, {}, n_points=1000)
    assert not skipped
    assert len(captured) == 5
    assert all(len(axes) == 6 for axes in captured.values())  # 3 maps + 3 colorbars
    for name, axes in captured.items():
        if 'slices' in name:
            assert sum(any(t.startswith('Slice:') for t in texts) for _, _, texts in axes) == 3
    assert not list((tmp_path/'basic').glob('*.npz'))
    # A mask with an inner radius beyond the 200 pc gauge sphere skips the n slices instead of crashing.
    member = SimpleNamespace(log_selection_function_model=object())
    _, skipped = pb.benchmark_potential_ensemble([member], {'r_out': 1., 'r_in': 0.},
        lambda q: np.linalg.norm(np.asarray(q)[:, :3], axis=1) > .3, (8., 0., 0.), tmp_path/'holed',
        {'basic': {'potential': {'plots': ['n_slices']}}}, False, {}, n_points=1000)
    assert 'inner-200-pc' in skipped['n_slices']
    # Bin means before ensemble median; reversing these operations gives 40, not 50.
    values = np.array([[0., 100.], [100., 0.], [40., 40.]])
    actual = pb.ensemble_binned_statistic([.2, .3], [.2, .3], values, np.mean, [[0, 1], [0, 1]])
    np.testing.assert_allclose(actual, [[50.]])


def test_df_lnp_and_vector_scatter():
    # p factors matter: exp(lnp) is [1, 2, 4], scores all equal.
    lp = np.log(np.array([[1., 4.], [2., 8.], [4., 16.]]))
    gradients = np.broadcast_to([1., 2., 3.], (3, 2, 3)).copy()
    expected = np.std([1., 2., 4.], ddof=1)/np.mean([1., 2., 4.])
    np.testing.assert_allclose(fb.relative_gradient_scatter(lp, gradients), expected)
    np.testing.assert_allclose(fb.relative_gradient_scatter(lp-1000, gradients[:, :, ::-1]*100), expected)
    gradients[1] *= -1
    assert np.isnan(fb.relative_gradient_scatter(np.zeros((2, 2)), gradients[:2])).all()
    eta = np.tile([.05, .05, .05, .1, .1, .1], (4, 1))
    geo, bins, _ = geometry(eta)
    lnp = np.array([[-1., -5., -3., -1.], [-3., -7., -5., -3.]])
    fields = fb.cuboid_fields(eta, lnp, np.ones((2, 4, 6)), bins, geo)
    assert {f['id'] for f in fields} == {5, 6, 7, 12, 13}
    assert sum(len(plotting.ensemble_plot_values(f)) for f in fields) == 8  # plus shared count = 9
    assert all('fractional_std' not in plotting.ensemble_plot_values(f) for f in fields)
    field = next(f for f in fields if f['id'] == 5)
    assert np.nanmax(plotting.ensemble_plot_values(field)['signal']) == -3.
    lo, hi = plotting.plot_range(field['members'], 'linear')
    assert lo < hi < 0.
    single = fb.cuboid_fields(eta, lnp[:1], np.ones((1, 4, 6)), bins, geo)
    assert {f['id'] for f in single} == {5, 6, 7}
    assert all(list(plotting.ensemble_plot_values(f)) == ['signal'] for f in single)


def test_nobs_log_interpolation_and_no_extrapolation(tmp_path):
    axis = np.linspace(-1, 1, 5)
    q = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    logn = q @ [1., 2., 3.]
    logn[np.linalg.norm(q, axis=1) == 0] = np.nan
    # An unstored boundary cell must remain unsupported.
    path = tmp_path/'nobs.h5'
    with h5py.File(path, 'w') as f:
        f['q'], f['lnn_obs'] = q[1:], logn[1:]
    fn = d.saved_nobs_grid(path)
    np.testing.assert_allclose(fn([[0, 0, 0], [.1, .2, .3]]), np.exp([0., 1.4]))
    assert np.isnan(fn([[2., 0, 0], [-.9, -.9, -.9]])).all()
    assert fn.provenance['isolated_stored_holes_filled'] == 1


def test_saved_basic_autodetects_samples_without_evaluating_df(tmp_path, monkeypatch):
    from deeppot import flow_benchmarking as legacy
    eta = cloud(20)
    for name in ('samples.h5', 'catalogue.h5'):
        with h5py.File(tmp_path/name, 'w') as f:
            f['eta'] = eta
    calls = []
    monkeypatch.setattr(legacy, 'do_plots', lambda *args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(legacy, 'benchmark', lambda *a, **k: pytest.fail('No flow evaluation allowed'))
    skipped, used = fb.plot_saved_basic(eta, np.zeros((1, 20)), np.zeros((1, 20, 6)), {},
        tmp_path/'basic', samples_path=tmp_path/'samples.h5', catalogue_path=tmp_path/'catalogue.h5')
    assert len(calls) == 1 and len(used) == 2
    assert set(skipped) == {'gradient_comparison', 'uncut_comparison'}
    np.testing.assert_array_equal(calls[0][0][0]['x'], eta[:, 0])
    skipped, _ = fb.plot_saved_basic(eta, np.zeros((1, 20)), np.zeros((1, 20, 6)), {},
        tmp_path/'missing', samples_path=tmp_path/'absent.h5', catalogue_path=tmp_path/'catalogue.h5')
    assert 'sample_comparisons' in skipped
    assert len(calls) == 1
    skipped, used = fb.plot_saved_basic(eta, np.zeros((1, 20)), np.zeros((1, 20, 6)), {},
        tmp_path/'mixed', samples_path=tmp_path/'samples.h5', catalogue_path=tmp_path/'catalogue.h5',
        fraction_uniform=.25)
    assert 'projections_' in skipped['sample_comparisons']
    assert not used and len(calls) == 1


def test_df_label_coverage_uses_matched_support_and_catalogue_tertiles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    eta = np.zeros((7, 6), dtype='f4')
    eta[:, 0] = [.05, .1, .2, .3, .4, .5, 1.2]
    feh = [-.6, -.5, -.4, -.3, -.2, -.1, -99.]
    with h5py.File('input.h5', 'w') as f:
        f['eta'] = eta
        f['eta'].attrs['r_out'] = 1.
        utils.save_theta(f, np.column_stack([np.zeros(len(eta)), feh]), ['age', 'feh'])
    directory = Path('outputs/bestfit/data')
    (directory/'df_gradients_individual').mkdir(parents=True)
    combined = directory/'df_gradients_n1.h5'
    write_gradients(combined, eta, lnp=[0., 0., 0., 0., 0., np.nan, 0.])
    with h5py.File(combined, 'a') as f:
        utils.save_theta(f, np.array([.1, .2, -.4, -.3, np.nan, -.6, -.7])[:, None], ['feh'])
    write_gradients(directory/'df_gradients_individual/df_gradients0.h5', eta)
    Path('options.json').write_text('{}')
    Path('config.yaml').write_text('{}')
    config = dict(n_flows=1, n_potentials=0, input_data='input.h5', gaia_units=True,
                  plots=dict(cuboids=dict(df_groups=[])))
    args = Namespace(config='config.yaml', source='bestfit', output_dir='fresh', suites=None, members=None,
                     plots=None, include_experimental=False, max_samples=None, preview=False,
                     limits_preset='auto', limits_file=None, member_plots=False)
    meta = d.run_stage(config, {}, args, 'df')
    coverage, = meta['label_coverage']
    np.testing.assert_allclose(coverage['tertile_edges'], np.quantile(feh[:6], [1/3, 2/3]))
    assert coverage['catalogue_counts'] == [2, 2, 2]
    assert coverage['gradient_counts'] == [0, 2, 2]
    assert coverage['cell_size'] == 1 and coverage['min_count'] == 5
    assert coverage['file'] == 'ensemble/label_coverage/feh.png'
    assert (Path('fresh/df')/coverage['file']).is_file()


def test_joint_flow_benchmark_matches_plot_support_and_retains_raw_draws(tmp_path, monkeypatch):
    import jax
    from deeppot import flow_benchmarking as legacy

    eta = np.zeros((4096, 6), dtype='f4')
    eta[:, 0] = np.resize([.2, 1.2], len(eta))
    theta = np.arange(len(eta))[:, None]
    flow = SimpleNamespace(model_dir=tmp_path/'flow', checkpoint_index=1, theta_dim=1, theta_names=['feh'],
                           sample_with_theta=lambda key, n: (eta[:n], theta[:n]))
    calls = {}
    monkeypatch.setattr(legacy, 'do_plots', lambda s, t, w, *a: calls.update(sample_x=s['x'], train_x=t['x'], weights=w))
    monkeypatch.setattr(legacy, 'plot_theta_marginals', lambda s, t, w, *a: calls.update(sample_theta=s, train_theta=t, theta_weights=w))
    monkeypatch.setattr(legacy, 'plot_theta_slices', lambda *a, **k: {})
    monkeypatch.setattr(legacy, 'value_and_grad_fn', lambda *a: (None, None))
    train = dict(eta=eta[:3], theta=theta[:3], weights=np.array([4, 9, 2]))
    legacy.benchmark(flow, jax.random.key(0), utils.TimeLogger(), train, None, None, n_samples=len(eta),
                     skip_loss_calculation=True, valid_points=d.validity(None, dict(r_out=1.)),
                     theta_source='flow', save_dir=tmp_path/'figures')
    np.testing.assert_array_equal(calls['weights'], [4, 2])
    np.testing.assert_array_equal(calls['theta_weights'], calls['weights'])
    np.testing.assert_array_equal(calls['train_theta'], theta[[0, 2]])
    np.testing.assert_array_equal(calls['sample_theta'], theta[::2])
    np.testing.assert_array_equal(calls['sample_x'], eta[::2, 0])
    np.testing.assert_array_equal(calls['train_x'], eta[[0, 2], 0])
    with np.load(tmp_path/'figures/flow_samples.npz') as cache:
        np.testing.assert_array_equal(cache['samples'], eta)
        np.testing.assert_array_equal(cache['theta'], theta)


def test_benchmark_without_trained_g_draws_catalogue_labels(tmp_path, monkeypatch):
    """A stitched search pair has an untrained g(θ): auto conditions the draws on the
    catalogue's labels, resampled by weight, and keeps them apart from draws from g."""
    import jax
    from deeppot import flow_benchmarking as legacy

    eta = np.zeros((4096, 6), dtype='f4')
    seen = []
    def sample(key, n, theta):
        seen.append(np.asarray(theta))
        return eta[:n]
    flow = SimpleNamespace(model_dir=tmp_path/'flow', checkpoint_index=0, theta_dim=1, theta_names=['feh'],
                           sample=sample,
                           sample_with_theta=lambda *a: pytest.fail('drew θ from the untrained g'))
    monkeypatch.setattr(legacy, 'do_plots', lambda *a: None)
    monkeypatch.setattr(legacy, 'value_and_grad_fn', lambda *a: (None, None))
    train = dict(eta=np.zeros((3, 6), 'f4'), theta=np.array([[-1.], [0.], [1.]], 'f4'),
                 weights=np.array([0., 1., 3.]))
    legacy.benchmark(flow, jax.random.key(0), utils.TimeLogger(), train, None, None, n_samples=len(eta),
                     skip_loss_calculation=True, save_dir=tmp_path/'figures')
    drawn = np.concatenate(seen)[:, 0]
    assert set(np.unique(drawn)) == {0., 1.}                     # the zero-weight label never appears
    assert np.mean(drawn == 1.) == pytest.approx(0.75, abs=0.03)
    out = tmp_path/'figures/theta_catalogue'
    with np.load(out/'flow_samples.npz') as cache:
        np.testing.assert_array_equal(cache['theta'][:, 0], drawn)
    perf = json.loads((out/'performance.json').read_text())
    assert perf['theta_source'] == 'catalogue'
    assert {p.name for p in out.glob('theta_*_feh.png')} == {'theta_slices_feh.png', 'theta_profiles_feh.png'}


def test_tomography_single_member_fixed_slice_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, 'get_phi_values', lambda m, q, **kw:
        (np.zeros(len(q)), -q, np.exp(q[:, 2])))
    d.plot_tomography([None], {'r_out': 1.}, lambda q: np.ones(len(q), bool),
                      (8., 0., 0.), tmp_path/'tomography', {'bins': 5, 'z': [-.5, .5]}, False)
    meta = json.loads((tmp_path/'tomography/metadata.json').read_text())
    assert len(meta['files']) == 8
    for quantity in ('rho', 'a_R', 'a_phi', 'a_z'):
        records = [r for r in meta['files'] if r['quantity'] == quantity]
        assert records[0]['limits'] == records[1]['limits']
        assert all(r['variant'] == 'signal' for r in records)
    assert sorted(meta['gifs']) == sorted(f'gifs/{q}.gif' for q in ('rho', 'a_R', 'a_phi', 'a_z'))
    assert all((tmp_path/'tomography'/g).stat().st_size > 0 for g in meta['gifs'])


def test_linear_p_median_and_common_support():
    b = utils.BinnedValues([0, 0, 1, -1], (2,), min_count=2)
    np.testing.assert_allclose(b.statistic([1., 9., 5., 7.]), [5., np.nan], equal_nan=True)
    assert np.exp(np.median(np.log([1., 9.]))) != pytest.approx(5.)
    field = dict(members=[[1., 1.], [3., np.nan]], fractional=True)
    values = plotting.ensemble_plot_values(field)
    np.testing.assert_allclose(values['signal'], [2., np.nan], equal_nan=True)
    assert values['std'][0] == pytest.approx(np.sqrt(2))
    assert values['fractional_std'][0] == pytest.approx(np.sqrt(2)/2)
    assert list(plotting.ensemble_plot_values(dict(members=[[3., 4.]], fractional=True))) == ['signal']
    assert list(plotting.ensemble_plot_values(dict(values=[3., 4.]))) == ['signal']


def test_df_disagreement_survives_bin_cancellation():
    eta = np.tile(np.array([.05, .05, .05, .1, .1, .1]), (4, 1))
    geo, bins, _ = geometry(eta)
    g = np.zeros((2, 4, 6))
    g[0, :, 2] = [-1, 1, -1, 1]
    g[1, :, 2] = [1, -1, 1, -1]
    fields = fb.cuboid_fields(eta, np.zeros((2, 4)), g, bins, geo, selected={8, 14})
    by_id = {f['id']: f for f in fields}
    assert np.nanmax(plotting.ensemble_plot_values(by_id[8])['std']) == 0
    assert np.nanmax(by_id[14]['values']) == pytest.approx(np.sqrt(2))
    single = fb.cuboid_fields(eta, np.zeros((1, 4)), g[:1], bins, geo, selected={2, 3, 4, 14, 15, 16, 17, 20})
    assert {f['id'] for f in single} == {2, 3, 4, 17, 20}
    assert all('members' not in f for f in single)


def test_inner_sphere_gauge_ratio_and_profile_force(monkeypatch):
    eta = cloud()
    geo, bins, valid = geometry(eta)
    models = [SimpleNamespace(a=a, log_selection_function_model=True) for a in (1., 2., 4.)]
    def n_values(m, q, **kw):
        return 10**m.a*np.exp(q[:, 2]), np.zeros_like(q)
    def phi_values(m, q, **kw):
        return np.zeros(len(q)), -m.a*q, np.full(len(q), m.a)
    monkeypatch.setattr(utils, 'get_n_values', n_values)
    monkeypatch.setattr(utils, 'get_phi_values', phi_values)
    fields, missing, cache = pb.cuboid_fields(models, {'eta': eta}, bins, geo, valid,
        selected={7, 8, 9, 10, 11}, nobs=lambda q: np.exp(2*q[:, 2]))
    assert not missing
    by_id = {f['id']: f for f in fields}
    # Uniform midpoint sphere is symmetric: the arithmetic median of exp(z) has
    # the same factor for every member; arbitrary 10**a amplitudes cancel exactly.
    factors = cache['n_normalization']/10**np.array([m.a for m in models])
    np.testing.assert_allclose(factors, np.full(3, factors[0]), rtol=3e-7)
    assert np.nanmax(plotting.ensemble_plot_values(by_id[9])['std']) < 1e-6
    # For nobs ~ exp(2z), pointwise nobs/n ~ exp(z); ratio of symmetric slab
    # means would differ. Compare the central complete column to the exact mean.
    qref = cache['n_reference_q']
    q = geo['slab_q'].reshape((*geo['slab_shape'], 3))
    exact = np.mean(np.exp(q[:, :, :, 2])*factors[0]/np.median(np.exp(2*qref[:, 2])), axis=2)
    center = geo['slab_shape'][0]//2
    assert by_id[8]['members'][0, center, center] == pytest.approx(exact[center, center], rel=1e-6)
    central_cell = geo['cells'].index((0, 0))
    force = plotting.ensemble_plot_values(by_id[10])
    np.testing.assert_allclose(force['signal'][central_cell], -2*geo['profile_z'], atol=1e-6)
    assert np.isnan(force['fractional_std'][central_cell, len(geo['profile_z'])//2])
    missing_fields, skipped, _ = pb.cuboid_fields(models, {'eta': eta}, bins, geo, valid, selected={8, 12})
    assert not missing_fields and set(skipped) == {8, 12}


def test_saved_field_does_not_invent_grid_support(tmp_path):
    path = tmp_path/'field.npz'
    np.savez(path, q=[[0, 0, 0], [.1, 0, 0]], nobs=[1., 2.])
    fn = d.saved_field(path, 'nobs')
    np.testing.assert_array_equal(fn([[.1, 0, 0]]), [2.])
    with pytest.raises(ValueError, match='does not cover'):
        fn([[.05, 0, 0]])


def test_sources_and_independent_members():
    config = dict(n_flows=4, n_potentials=2, n_flows_per_bootstrap=3,
                  n_potentials_per_bootstrap=1, input_data='data.h5', input_dir='data', input_basename='stars')
    b = d.source_paths(config, 'bootstrap_7')
    assert b['input_data'] == 'data/bootstrap/stars_bootstrap_7.h5'
    assert len(b['individuals']) == 3 and len(b['potentials']) == 1
    x = d.source_paths(config, 'x0v0_3')
    assert 'bestfit' in x['combined'] and len(x['potentials']) == 1
    with pytest.raises(ValueError):
        d.select_members([0, 0], 2)


def test_df_cli_without_model_imports(tmp_path, monkeypatch):
    import sys
    eta = cloud(2000)
    monkeypatch.chdir(tmp_path)
    data = tmp_path/'input.h5'
    with h5py.File(data, 'w') as f:
        f['eta'] = eta
        f['eta'].attrs['r_out'] = 1.
    directory = tmp_path/'outputs/bestfit/data'
    (directory/'df_gradients_individual').mkdir(parents=True)
    write_gradients(directory/'df_gradients_n1.h5', eta)
    write_gradients(directory/'df_gradients_individual/df_gradients0.h5', eta)
    monkeypatch.setitem(sys.modules, 'deeppot.potential', None)
    monkeypatch.setitem(sys.modules, 'deeppot.fit_all', None)
    config = dict(n_flows=1, n_potentials=0, input_data='input.h5', plots=dict(cuboids=dict(cell_sizes=[.25])))
    (tmp_path/'options.json').write_text('{}')
    (tmp_path/'config.yaml').write_text('{}')
    args = Namespace(config='config.yaml', source='bestfit', output_dir='fresh', suites=None, members=None,
                     plots='2', include_experimental=False, max_samples=1000, preview=True,
                     limits_preset='auto', limits_file=None, member_plots=False)
    meta = d.run_stage(config, {}, args, 'df')
    assert [f['name'] for f in meta['files']] == ['cuboids_2_count_x_y_df']
    assert meta['n_ensemble'] == 1
    assert 'sample_comparisons' in meta['skipped']
    assert not (tmp_path/'fresh/df/limits.json').exists()
    assert not list((tmp_path/'fresh/df').rglob('*.npz'))
    # One tree: metadata.json beside ensemble/<suite>/, and no members/ unless asked for.
    stage = tmp_path/'fresh/df'
    assert {q.name for q in stage.iterdir()} == {'metadata.json', 'ensemble'}
    assert {q.name for q in (stage/'ensemble').iterdir()} == {'basic', 'cuboids'}
    assert meta['files'][0]['file'].startswith('ensemble/cuboids/')
    assert 'member_plots' not in meta['skipped']
    with pytest.raises(FileExistsError):
        d.run_stage(config, {}, args, 'df')
    # Snakemake creates the output's directory before the plot rule runs; empty is fresh.
    (tmp_path/'snakemake/df').mkdir(parents=True)
    d.run_stage(config, {}, Namespace(**{**vars(args), 'output_dir': 'snakemake'}), 'df')
    assert (tmp_path/'snakemake/df/metadata.json').exists()


def test_potential_stage_draws_member_figures_only_on_request(tmp_path, monkeypatch):
    """Everything of the ensemble is in ensemble/; a potential's own figures are in members/Phi_<i>/ and only
    with `member_plots` (the `--member-plots` flag or `plots.member_plots`)."""
    from deeppot import potential as potential_module
    eta = cloud(300)
    monkeypatch.chdir(tmp_path)
    with h5py.File('input.h5', 'w') as f:
        f['eta'] = eta
        f['eta'].attrs['r_out'] = 1.
    directory = Path('outputs/bestfit/data')
    directory.mkdir(parents=True)
    write_gradients(directory/'df_gradients_n1.h5', eta)
    Path('options.json').write_text('{}')
    Path('config.yaml').write_text('{}')
    for i in range(2):
        (Path('outputs/bestfit/models/Phi_n1')/f'Phi_{i}').mkdir(parents=True)
        (Path('outputs/bestfit/models/Phi_n1')/f'Phi_{i}/potential-0_model.eqx').write_text('weights')
    monkeypatch.setattr(potential_module.PotentialModel, 'load',
                        staticmethod(lambda path, load_history=False:
                                     (SimpleNamespace(theta_dim=1, theta_names=['age'], checkpoint_index=0), {})))
    drawn = []
    def ensemble(models, attrs, valid, origin, output, *a, **k):
        Path(output).mkdir(parents=True)
        (Path(output)/'2d_rho_integrated.png').write_text('x')
        return {}, {}
    def member(model, history, mask, data, attrs, df, *, save_dir, **k):
        drawn.append(Path(save_dir))
        Path(save_dir).mkdir(parents=True)
        (Path(save_dir)/'loss.png').write_text('x')
    monkeypatch.setattr(pb, 'benchmark_potential_ensemble', ensemble)
    monkeypatch.setattr(pb, 'benchmark_potential', member)
    config = dict(n_flows=1, n_potentials=2, input_data='input.h5', gaia_units=True,
                  plots=dict(suites=['basic_plots', 'feh'], theta=[9.], cuboids=dict(cell_sizes=[.25])))
    args = Namespace(config='config.yaml', source='bestfit', output_dir='off', suites=None, members=None,
                     plots=None, include_experimental=False, max_samples=None, preview=True,
                     limits_preset='auto', limits_file=None, member_plots=False)
    meta = d.run_stage(config, {}, args, 'potential')
    assert not drawn and not (tmp_path/'off/potential/members').exists()
    assert (tmp_path/'off/potential/ensemble/basic/2d_rho_integrated.png').is_file()
    assert meta['basic_files'] == ['ensemble/basic/2d_rho_integrated.png'] and meta['member_files'] == []
    assert 'feh' not in meta['suites'] and not (tmp_path/'off/potential/ensemble/feh').exists()
    d.run_stage(config, {}, Namespace(**{**vars(args), 'output_dir': 'on', 'member_plots': True}), 'potential')
    assert drawn == [Path('on/potential/members/Phi_0'), Path('on/potential/members/Phi_1')]
    assert not (tmp_path/'on/potential/ensemble/basic/loss.png').exists()
    # The member folders are products of the stage too: a second render refuses them.
    with pytest.raises(FileExistsError, match='Phi_0'):
        d.run_stage(config, {}, Namespace(**{**vars(args), 'output_dir': 'on', 'member_plots': True}), 'potential')


def test_potential_stage_animates_n_across_every_label_the_ensemble_conditions_on(tmp_path, monkeypatch):
    """An ensemble conditioned on absmag gets ensemble/absmag/, drawn by the [Fe/H] animation code with label='absmag';
    one without feh draws no feh folder."""
    from deeppot import potential as potential_module, tracer_density_feh
    eta = cloud(300)
    monkeypatch.chdir(tmp_path)
    with h5py.File('input.h5', 'w') as f:
        f['eta'] = eta
        f['eta'].attrs['r_out'] = 1.
    directory = Path('outputs/bestfit/data')
    directory.mkdir(parents=True)
    write_gradients(directory/'df_gradients_n1.h5', eta)
    Path('options.json').write_text('{}')
    Path('config.yaml').write_text('{}')
    (Path('outputs/bestfit/models/Phi_n1')/'Phi_0').mkdir(parents=True)
    (Path('outputs/bestfit/models/Phi_n1')/'Phi_0/potential-0_model.eqx').write_text('weights')
    monkeypatch.setattr(potential_module.PotentialModel, 'load',
                        staticmethod(lambda path, load_history=False:
                                     (SimpleNamespace(theta_dim=1, theta_names=['absmag'], checkpoint_index=0), {})))
    monkeypatch.setattr(pb, 'benchmark_potential_ensemble', lambda *a, **k: ({}, {}))
    calls = []
    def animate(models, attrs, valid, origin, output, theta, normalization=None, preview=False, label='feh'):
        calls.append((label, Path(output), list(theta)))
        (Path(output)/'gifs').mkdir(parents=True)
        (Path(output)/'gifs/n_R_z.gif').write_text('x')
        return {'label': label, f'{label}_midpoints': [0.]}
    monkeypatch.setattr(tracer_density_feh, 'plot_suite', animate)
    config = dict(n_flows=1, n_potentials=1, input_data='input.h5', gaia_units=True,
                  plots=dict(suites=['basic_plots'], theta=[0.2], cuboids=dict(cell_sizes=[.25])))
    args = Namespace(config='config.yaml', source='bestfit', output_dir='out', suites=None, members=None,
                     plots=None, include_experimental=False, max_samples=None, preview=True,
                     limits_preset='auto', limits_file=None, member_plots=False)
    meta = d.run_stage(config, {}, args, 'potential')
    assert calls == [('absmag', Path('out/potential/ensemble/absmag'), [0.2])]
    assert 'absmag' in meta['suites'] and 'feh' not in meta['suites']
    assert meta['absmag']['folder'] == 'ensemble/absmag' and meta['feh'] is None
    assert (tmp_path/'out/potential/ensemble/absmag/gifs/n_R_z.gif').is_file()
    assert not (tmp_path/'out/potential/ensemble/feh').exists()
