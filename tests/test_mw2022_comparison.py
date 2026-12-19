"""Scientific ratio definitions, identical projections and panel organisation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deeppot import utils
from deeppot.milkyway import mw2022_comparison as comparison, clearpotential_projections as paper


def test_ratio_retains_sign_and_masks_near_zero_without_changing_denominator():
    reference = np.array([-.01, 0., .01, -2., 2., np.nan])
    members = np.array([[1., 1., 1., 3., 3., 1.], [2., 2., 2., 4., 4., 2.]])
    ratio = comparison.projected_ratios(members, reference, .05)
    assert np.isnan(ratio[:, :3]).all() and np.isnan(ratio[:, -1]).all()
    np.testing.assert_allclose(ratio[:, 3:5], [[-1.5,1.5],[-2.,2.]])
    np.testing.assert_allclose(np.median(ratio[:, 3:5], axis=0), [-1.75,1.75])


def test_reference_reuses_weights_and_applies_height_only_to_field_evaluation(monkeypatch):
    grid = paper.projection_grid('x_y', 1., 3., 16, 8,
        lambda q: (np.linalg.norm(q,axis=1)<1) & (q[:,2]>0), .05)
    original_q = grid['q'].copy()
    monkeypatch.setattr(utils, 'get_phi_values', lambda model,q,**kw:
        (np.zeros(len(q)), np.zeros_like(q), 2+q[:,2]))
    got = comparison.reference_fields(grid, ['rho'], (3.,0,0), .02)['rho']
    expected = paper.project(2+grid['q'][:,2]+.02, grid)
    np.testing.assert_allclose(got, expected, atol=2e-7, equal_nan=True)
    np.testing.assert_array_equal(grid['q'], original_q)


def test_requested_comparisons_have_matched_three_panel_layouts(tmp_path, monkeypatch):
    import matplotlib.figure
    monkeypatch.setattr(utils,'get_phi_values',lambda model,q,**kw:
        (np.zeros(len(q)), -q, .1+q[:,2]**2))
    captured={}
    monkeypatch.setattr(matplotlib.figure.Figure,'savefig',lambda fig,path,**kw:
        captured.setdefault(Path(path).name,len(fig.axes)))
    records = comparison.plot_suite([SimpleNamespace()], {'r_out':1.},
        lambda q: np.linalg.norm(q,axis=1)<1., (3.,0,0), tmp_path/'comparison',
        dict(rz_bins=16,xy_bins=16,azimuth_nodes=8,slab_nodes=8))
    assert set(captured)=={'a_R_R_z.png','a_z_R_z.png','rho_R_z.png',
                          'a_R_x_y_zmax_0p05kpc.png', 'rho_x_y_zmax_0p05kpc.png',
                          'rho_x_y_zmax_0p2kpc.png'}
    assert len(records)==6 and set(captured.values())=={6}


def test_rz_zoom_adds_three_figures_on_a_grid_within_z_max(tmp_path, monkeypatch):
    import matplotlib.figure
    monkeypatch.setattr(utils,'get_phi_values',lambda model,q,**kw:
        (np.zeros(len(q)), -q, .1+q[:,2]**2))
    monkeypatch.setattr(matplotlib.figure.Figure,'savefig',lambda fig,path,**kw: None)
    records = comparison.plot_suite([SimpleNamespace()], {'r_out':1.},
        lambda q: np.linalg.norm(q,axis=1)<1., (3.,0,0), tmp_path/'comparison',
        dict(rz_bins=16,xy_bins=16,azimuth_nodes=8,slab_nodes=8,rz_zoom=.3), label='rung')
    zoom = [r['file'] for r in records if r['z_max'] is not None]
    assert sorted(zoom)==['a_R_R_z_zoom_0p3kpc.png','a_z_R_z_zoom_0p3kpc.png','rho_R_z_zoom_0p3kpc.png']
    grid = paper.projection_grid('R_z', 1., 3., 16, 8, lambda q: np.ones(len(q), bool), z_sun=.02, z_max=.3)
    np.testing.assert_allclose(grid['edges'][1][[0, -1]], [-.3, .3])
    assert np.abs(grid['q'][:, 2] + .02).max() <= .3
