"""A mixture of discrete populations (`deeppot.populations`): the stacking of the populations' samples, gradients and
plot draws, and the categorical label family `pop` of the projection figures and the tracer-density animations."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import h5py
import numpy as np
import pytest

from deeppot import diagnostics as d, populations, projections as P, utils


NAMES = ['thin', 'thick', 'halo']


def write(path, attrs=None, dataset_attrs=None, **arrays):
    with h5py.File(path, 'w') as f:
        f.attrs.update(attrs or {})
        for key, value in arrays.items():
            f.create_dataset(key, data=value)
        for key, extra in (dataset_attrs or {}).items():
            f[key].attrs.update(extra)
    return path


def gradient_files(tmp_path, n=50, shared=True):
    """One master sample and one member's gradients per population, as `flow_sampling` writes them."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    samples, gradients = [], []
    for k, name in enumerate(NAMES):
        eta = np.hstack([x if shared else rng.normal(size=(n, 3)), rng.normal(size=(n, 3)) + k]).astype('f4')
        samples.append(write(tmp_path / f'{name}_samples.h5', dict(spatial_cut_applied=True, n_uniform=n,
                                                                   member_counts=[0, 0]), eta=eta))
        gradients.append(write(tmp_path / f'{name}_grads.h5', dict(spatial_cut_applied=True),
                               dict(eta=dict(unit='kpc', population=name)), eta=eta,
                               lnp=np.full(n, k, 'f4'), dlnp_deta=np.full((n, 6), k, 'f4')))
    return samples, gradients


def test_stacked_gradients_keep_every_row_in_population_order_with_one_hot_theta(tmp_path):
    _, gradients = gradient_files(tmp_path)
    attrs = populations.stack_files(gradients, NAMES, tmp_path / 'stack.h5')
    with h5py.File(tmp_path / 'stack.h5') as f:
        assert utils.theta_names_in(f) == ['pop_thin', 'pop_thick', 'pop_halo']
        theta = f['theta'][:]
        np.testing.assert_array_equal(f['lnp'][:], np.repeat([0, 1, 2], 50))
        np.testing.assert_array_equal(theta, np.eye(3)[np.repeat([0, 1, 2], 50)])
        # What every population agrees on is kept; what they do not is dropped.
        assert f.attrs['spatial_cut_applied'] and f['eta'].attrs['unit'] == 'kpc' and 'population' not in f['eta'].attrs
    assert attrs['population_rows'] == [50, 50, 50] and attrs['positions_shared']
    assert 'n_uniform' not in attrs and utils.category_columns(utils.theta_names_in(tmp_path / 'stack.h5'), 'pop') == \
        [(0, 'thin'), (1, 'thick'), (2, 'halo')]


def test_a_stack_of_uniform_samples_is_all_uniform_and_says_whether_positions_are_shared(tmp_path):
    samples, _ = gradient_files(tmp_path)
    attrs = populations.stack_files(samples, NAMES, tmp_path / 'stack.h5')
    assert attrs['n_uniform'] == 150 and list(attrs['member_counts']) == [0, 0] and attrs['positions_shared']
    (tmp_path / 'apart').mkdir()
    samples, _ = gradient_files(tmp_path / 'apart', shared=False)
    assert not populations.stack_files(samples, NAMES, tmp_path / 'apart.h5')['positions_shared']


def test_own_df_samples_stack_whole_and_the_df_stage_does_not_compare_the_stack_with_the_catalogue(tmp_path):
    from deeppot import flow_benchmarking_df_gradients as fb
    rng = np.random.default_rng(1)
    samples = [write(tmp_path / f'{name}.h5', dict(spatial_cut_applied=True, n_uniform=0, member_counts=[n // 2, n - n // 2]),
                     eta=rng.normal(size=(n, 6)).astype('f4')) for name, n in zip(NAMES, (40, 31, 7))]
    attrs = populations.stack_files(samples, NAMES, tmp_path / 'stack.h5')
    assert attrs['population_rows'] == [40, 31, 7] and not attrs['positions_shared']
    assert 'n_uniform' not in attrs and 'member_counts' not in attrs
    skipped, used = fb.plot_saved_basic(np.zeros((78, 6)), [], [], {}, tmp_path / 'basic', samples_path=tmp_path / 'stack.h5',
                                        catalogue_path=samples[0], settings=dict(gradient_comparison=False))
    assert 'populations' in skipped['sample_comparisons'] and used == []


def test_populations_already_conditioned_on_labels_or_with_other_columns_are_refused(tmp_path):
    _, gradients = gradient_files(tmp_path)
    with h5py.File(gradients[1], 'a') as f:
        utils.save_theta(f, np.zeros((50, 1)), ['feh'])
    with pytest.raises(NotImplementedError, match='theta'):
        populations.stack_files(gradients, NAMES, tmp_path / 'stack.h5')
    with h5py.File(gradients[1], 'a') as f:
        del f['theta']
        del f['lnp']
    with pytest.raises(ValueError, match='holds'):
        populations.stack_files(gradients, NAMES, tmp_path / 'stack.h5')
    with pytest.raises(ValueError, match='distinct'):
        populations.stack_files(gradients, ['thin', 'thin', 'halo'], tmp_path / 'stack.h5')


def draw(path, counts, k):
    """A plot draw of len(counts) flows; a row's vz is its population and vy the index of its row."""
    n = sum(counts)
    eta = np.zeros((n, 6), 'f4')
    eta[:, 4], eta[:, 5] = np.arange(n), k
    return write(path, dict(n_uniform=0, member_counts=counts, spatial_cut_applied=False), eta=eta)


def test_draw_shares_follow_the_stars_and_the_scarcest_population_keeps_every_row():
    assert populations.draw_shares([1000, 1000, 1000], [3000, 300, 30]) == [1000, 100, 10]
    assert populations.draw_shares([100, 1000, 1000], [3000, 300, 30]) == [100, 10, 1]
    assert populations.split_evenly(10, [5, 5, 6]) == [3, 3, 4]
    assert sum(populations.split_evenly(7, [3, 3, 3])) == 7


def test_the_stacked_draw_is_in_proportion_to_the_stars_and_ordered_flow_by_flow(tmp_path):
    inputs = [draw(tmp_path / f'{name}.h5', [500, 500], k) for k, name in enumerate(NAMES)]
    attrs = populations.stack_files(inputs, NAMES, tmp_path / 'stack.h5', stars=[2000, 400, 100])
    assert attrs['population_rows'] == [1000, 200, 50] and attrs['n_uniform'] == 0
    assert list(attrs['member_counts']) == [625, 625] and not attrs['positions_shared']
    with h5py.File(tmp_path / 'stack.h5') as f:
        eta, theta = f['eta'][:], f['theta'][:]
    pop = np.argmax(theta, axis=1)
    np.testing.assert_array_equal(pop, eta[:, 5])
    # Block i holds every population's rows of flow i, each taken from the start of that flow's block.
    first = eta[:625]
    assert np.bincount(pop[:625]).tolist() == [500, 100, 25]
    assert set(first[pop[:625] == 1, 4]) == set(range(100))
    assert set(eta[625:][pop[625:] == 2, 4]) == set(range(500, 525))
    with pytest.raises(ValueError, match='not a plot draw'):
        populations.stack_files(gradient_files(tmp_path)[0], NAMES, tmp_path / 'x.h5', stars=[1, 1, 1])


def test_the_cli_stacks_draws_in_proportion_to_the_catalogues_and_never_overwrites(tmp_path):
    inputs = [draw(tmp_path / f'{name}.h5', [300, 300], k) for k, name in enumerate(NAMES)]
    catalogues = [write(tmp_path / f'cat_{name}.h5', eta=np.zeros((n, 6))) for name, n in zip(NAMES, (60, 30, 6))]
    out = tmp_path / 'stack.h5'
    cmd = [sys.executable, '-m', 'deeppot.populations', 'stack', '--names', *NAMES, '--inputs', *map(str, inputs),
           '--catalogues', *map(str, catalogues), '--out', str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    with h5py.File(out) as f:
        assert list(f.attrs['population_rows']) == [600, 300, 60] and list(f.attrs['population_stars']) == [60, 30, 6]
    assert subprocess.run(cmd, capture_output=True).returncode != 0


# --- the categorical label family ---

def mixture(n=9000, seed=0, member=False):
    """Three populations of increasing scale height inside 4 kpc, with one-hot θ `pop_<name>`."""
    rng = np.random.default_rng(seed)
    pop = rng.choice(3, size=n, p=[.6, .3, .1])
    scale = np.column_stack([np.full(n, 1.2), np.full(n, 1.2), 0.2 * np.array([1., 2., 6.])[pop]])
    pos = rng.normal(size=(n, 3)) * scale
    keep = np.linalg.norm(pos, axis=1) < 3.9
    pos, pop = pos[keep], pop[keep]
    vel = rng.normal(size=(len(pos), 3)) * 0.2 * (1 + pop[:, None])
    eta = np.hstack([pos, vel]).astype('f4')
    kw = dict(member=P.member_of_rows([len(eta) // 2, len(eta) - len(eta) // 2])) if member else {}
    return P.ProjectionSample(eta, theta=np.eye(3)[pop], theta_names=populations.theta_names(NAMES), **kw), pop


def test_a_categorical_label_is_the_index_of_the_column_holding_the_one():
    s, pop = mixture(300)
    np.testing.assert_array_equal(s.label('pop'), pop)
    assert s.categories('pop') == NAMES and s.has_label('pop').all()
    bad = P.ProjectionSample(s.eta[:2], theta=np.array([[1., 1, 0], [0, 0, 0]]), theta_names=s.theta_names)
    assert np.isnan(bad.label('pop')).all()
    assert P.ProjectionSample(s.eta, theta=s.theta[:, :1], theta_names=['feh']).label('pop') is None


def test_the_pop_family_animates_a_frame_per_population_beside_the_flow(tmp_path):
    data, pop = mixture(20000)
    flow, fpop = mixture(20000, seed=1, member=True)
    rec = P.draw_figures(data, tmp_path, 'gaia_4kpc', dict(families=['pop']), flow=flow)
    assert {p.name for p in (tmp_path / 'pop/gifs').iterdir()} == {f'sample_counts_{a}_{b}_fraction.gif'
                                                                  for a, b in P.LABEL_ANIMATIONS}
    assert not [p for p in (tmp_path / 'pop').iterdir() if p.suffix == '.png'], 'no median maps or histogram'
    family = rec['families']['pop']
    assert family['categories'] == NAMES and family['names'] == ['thin disk', 'thick disk', 'halo']
    assert family['counts']['thick'] == dict(n_stars=int((pop == 1).sum()), n_flow=int((fpop == 1).sum()))
    frames = family['animations'][0]['frames']
    assert [f['pop'] for f in frames] == NAMES and all(a['with_flow'] for a in family['animations'])
    assert frames[2]['n_stars'] == int((pop == 2).sum()) and 'pop' not in rec['skipped']
    # A draw whose populations are in another order would mislabel every frame: the figures show the data alone.
    other = P.ProjectionSample(flow.eta, theta=flow.theta[:, ::-1], theta_names=flow.theta_names[::-1])
    rec = P.draw_figures(data, tmp_path / 'other', 'auto', dict(families=['pop']), flow=other)
    assert 'pop_flow' in rec['skipped'] and not rec['families']['pop']['animations'][0]['with_flow']


def test_label_frames_set_one_population_at_a_time_and_keep_the_other_labels():
    from deeppot import tracer_density_feh as T
    names = ['age', 'pop_thin', 'pop_thick', 'pop_halo']
    frames, varied = T.label_frames(names, 'pop', [2., 1., 0., 0.])
    assert varied == [1, 2, 3] and [f[0] for f in frames] == ['thin disk', 'thick disk', 'halo']
    np.testing.assert_array_equal(frames[2][1], [2., 0., 0., 1.])
    assert [f[2] for f in frames] == [{'pop': 'thin'}, {'pop': 'thick'}, {'pop': 'halo'}]
    with pytest.raises(ValueError, match='plots.theta'):
        T.label_frames(names, 'pop', [np.nan, 1., 0., 0.])
    with pytest.raises(ValueError, match='not conditioned'):
        T.label_frames(['age'], 'pop', [2.])


def test_the_tracer_density_animates_each_populations_n(tmp_path, monkeypatch):
    import equinox as eqx
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    from deeppot import tracer_density_feh as T

    class Correction(eqx.Module):
        def __call__(self, q, theta):        # ln n = -c z^2, c = 0 for the thin disk: its n is flat
            return jnp.dot(theta, jnp.array([0., 0., 3., 9.])) * q[2]**2

    frames = []

    def capture(fig):
        frames.append(np.ma.filled(fig.axes[0].images[0].get_array(), np.nan))
        plt.close(fig)
        return b'frame'

    monkeypatch.setattr(P, 'png_bytes', capture)
    monkeypatch.setattr(P, 'gif', lambda frames, path: path.write_bytes(b'gif'))
    names = ['age', 'pop_thin', 'pop_thick', 'pop_halo']
    models = [SimpleNamespace(theta_names=names, theta_dim=4, log_selection_function_model=Correction())
              for _ in range(2)]
    attrs = dict(r_out=.4)
    record = T.plot_suite(models, attrs, d.validity(None, attrs), (3., 0., 0.), tmp_path, [2., 1., 0., 0.],
                          preview=True, label='pop')
    assert record['categories'] == NAMES and record['fixed_labels'] == {'age': 2.}
    assert len(list((tmp_path / 'gifs').glob('*.gif'))) == 4
    n_R_z = frames[:3]
    supported = np.isfinite(n_R_z[0])
    np.testing.assert_allclose(n_R_z[0][supported], 1., rtol=1e-6)
    assert np.nanmin(n_R_z[2]) < np.nanmin(n_R_z[1]) < 1.


def test_the_potential_stage_finds_a_population_mixture_by_its_one_hot_columns():
    assert d.conditions_on(['pop_thin', 'pop_halo'], 'pop') and not d.conditions_on(['feh_raw'], 'feh')
    assert d.conditions_on(['feh'], 'feh') and not d.conditions_on(['feh'], 'pop')
    assert d.PROJECTION_SUITES['projections_pop'] == 'pop' and 'pop' in d.LABEL_SUITES
