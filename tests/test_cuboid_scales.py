"""Run-level medians, independently scaled scatter, and meaningful fractional errors."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pytest

from deeppot import potential_benchmarking as pb, utils


@pytest.mark.parametrize('side', [1., .5])
def test_ensemble_signals_and_independent_scatter_scales(monkeypatch, side):
    rng = np.random.default_rng(12)
    eta = np.column_stack((rng.uniform(-3.5, 3.5, (15000, 3)), rng.normal(size=(15000, 3)))).astype('f4')
    coords = utils.calc_coords(eta, (0, 0, 0), (8.277, 0, 0))
    captured = {}
    stats = {}
    def capture(fig, im, cax, name, *args, **kwargs):
        ax = fig.axes[1+pb.cuboid_cells(4, side).index((0, 0))]
        captured[name] = dict(scale=(type(im.norm), im.norm.vmin, im.norm.vmax) if im is not None
                             else (ax.get_yscale(), *ax.get_ylim()),
                             values=np.array(im.get_array()) if im is not None else
                             next(line.get_ydata() for line in ax.lines if line.get_color()=='tab:blue'))
        plt.close(fig)
    monkeypatch.setattr(pb, '_save_tessellation', capture)
    models = [SimpleNamespace(a=a, log_selection_function_model=True) for a in (1, 2, 4)]
    def phi_values(m, q, **kwargs):
        return np.zeros(len(q)), -m.a*q, m.a*(1 + q[:, 2]**2)
    def selfn_values(m, q, **kwargs):
        return (10.**m.a*np.exp(.1*q[:, 1].astype(float)),)
    monkeypatch.setattr(utils, 'get_phi_values', phi_values)
    monkeypatch.setattr(utils, 'get_selfn_values', selfn_values)
    residuals = [np.full(len(eta), a) for a in (1, 2, 4)]
    common = dict(cell_size=side, ensemble_median=True, statistics=stats)
    pb.plot_cuboids_z_vz(residuals[0], coords, 4, dfdt_lims=(-2, 2), other_dlnf_dt=residuals[1:], **common)
    pb.plot_cuboids_xy(models[0], {'eta': eta}, {'r_in': 0, 'r_out': 4}, None,
                       conditional=True, other_models=models[1:],
                       dlnf_dt=residuals[0], coords=coords, other_dlnf_dt=residuals[1:], dfdt_lims=(-2, 2), **common)
    # z_sun=0 puts a grid node at the heliocentric plane, where the mock force is exactly zero (the last assert).
    limits = pb.plot_cuboids_profiles(models[0], {'r_in': 0, 'r_out': 4}, None,
                                     other_models=models[1:], z_sun=0., **common)
    for original, scatter in [(1, 11), (7, 12), (4, 13), (5, 14), (8, 15), (9, 16), (10, 17)]:
        entries = [next(v['scale'] for k, v in captured.items() if k.startswith(f'cuboids_{n}_')) for n in (original, scatter)]
        assert entries[0] != entries[1], (original, scatter, entries)
    assert captured['cuboids_13_std_rho_xy']['scale'] == (LogNorm, *pb.RHO_STD_LIMS_GAIA)
    assert captured['cuboids_14_std_selfn_shape_xy']['scale'] == (LogNorm, *pb.CORRECTION_STD_LIMS_GAIA)
    assert captured['cuboids_17_std_rho_z']['scale'] == ('log', *pb.RHO_STD_LIMS_GAIA)
    assert captured['cuboids_10_rho_z']['scale'] == ('log', *pb.RHO_Z_LIMS_GAIA)
    assert pb.RHO_STD_LIMS_GAIA[0] < pb.RHO_Z_LIMS_GAIA[0]
    assert limits['Kz'][0] < 0 < limits['Kz'][1]
    for name,key in [('cuboids_4_rho','xy_rho_members'),('cuboids_5_selfn','xy_correction_members'),
                     ('cuboids_8_dlnf_dt_xy','xy_residual_members')]:
        np.testing.assert_allclose(captured[name]['values'], np.median(stats[key],axis=0), equal_nan=True)
    np.testing.assert_allclose(captured['cuboids_1_dlnf_dt']['values'],
                               np.median(stats['phase_z_vz_members'],axis=0)[-1], equal_nan=True)
    centre = pb.cuboid_cells(4, side).index((0,0))
    for n,key in [(9,'profile_Kz_members'),(10,'profile_rho_members')]:
        np.testing.assert_allclose(captured[next(k for k in captured if k.startswith(f'cuboids_{n}_'))]['values'],
                                   np.median(stats[key],axis=0)[centre])
    assert np.nanmax(np.std(stats['xy_correction_members'],axis=0,ddof=1)) < 1e-12
    for n,key in [(20,'xy_rho_members'),(21,'xy_correction_members')]:
        field=stats[key]
        expected=pb._fractional_std(np.std(field,axis=0,ddof=1),np.median(field,axis=0))
        np.testing.assert_allclose(captured[next(k for k in captured if k.startswith(f'cuboids_{n}_'))]['values'],
                                   np.maximum(expected,pb.FRACTIONAL_STD_LIMS[0]), equal_nan=True)
    assert np.isnan(captured['cuboids_18_fractional_std_Kz']['values'][40])
    assert len(captured) == 21


def test_fractional_scatter_masks_undefined_denominators():
    np.testing.assert_allclose(pb._fractional_std(np.ones(4), np.array([-1.,0.,2.,4.])),
                               [np.nan,np.nan,.5,.25], equal_nan=True)
    np.testing.assert_allclose(pb._fractional_std(np.ones((1,4)),np.array([[-2.,0.,1e-5,1.]]),signed=True),
                               [[.5,np.nan,np.nan,1.]],equal_nan=True)


def test_ensemble_median_is_taken_after_slab_mean(monkeypatch):
    # Two crossing profiles average to about 50 each; a third is 40 everywhere.
    # Mean of their pointwise median is 40; median of member slab means is >47.
    models=[SimpleNamespace(i=i,log_selection_function_model=None) for i in range(3)]
    def values(m,q,**kw):
        rho = np.where(q[:,2]<0,0.,100.) if m.i==0 else np.where(q[:,2]<0,100.,0.) if m.i==1 else np.full(len(q),40.)
        return np.zeros(len(q)),np.zeros_like(q),rho
    monkeypatch.setattr(utils,'get_phi_values',values)
    captured={}
    def capture(fig,im,cax,name,*args,**kw):
        captured[name]=np.array(im.get_array());plt.close(fig)
    monkeypatch.setattr(pb,'_save_tessellation',capture)
    pb.plot_cuboids_xy(models[0],{'eta':np.zeros((1,6))},{'r_in':0,'r_out':4},None,
                       n_bins=1,other_models=models[1:],ensemble_median=True,only={'cuboids_4_rho'})
    assert np.nanmedian(captured['cuboids_4_rho']) > 47
