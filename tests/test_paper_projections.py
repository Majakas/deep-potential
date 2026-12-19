"""Projection geometry, saved n_obs provenance, and matched DF selections."""
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import pytest

from deeppot import diagnostics as d, utils
from deeppot.milkyway import clearpotential_projections as paper
from deeppot import flow_benchmarking_df_gradients as fb


def test_quadrature_resolves_thin_slab_without_sampling_noise():
    grid = paper.projection_grid('x_y', 1., 3., 20, 8, lambda q: np.linalg.norm(q,axis=1)<1, .2)
    q = grid['q']
    values = 2+q[:,0]+q[:,2]**2
    actual = paper.project(values,grid)
    valid = np.isfinite(actual)
    np.testing.assert_allclose(actual[valid],(2+grid['x']+.2**2/3)[valid],rtol=1e-6)
    assert np.isnan(actual[0,0])


def test_rz_projection_averages_actual_survey_azimuth():
    grid = paper.projection_grid('R_z',1.,3.,16,24,lambda q: np.linalg.norm(q,axis=1)<1)
    actual = paper.project(grid['q'][:,0],grid)
    R,z=grid['x'],grid['y']
    width=np.arccos(np.clip((R*R+9+z*z-1)/(6*R),-1,1))
    good=np.isfinite(actual)
    expected=3-R[good]*np.sin(width[good])/width[good]
    np.testing.assert_allclose(actual[good],expected,atol=2e-7)


def test_xy_zero_height_is_an_exact_midplane_slice():
    grid = paper.projection_grid('x_y', 1., 3., 20, 16,
                                 lambda q: np.linalg.norm(q, axis=1) < 1., 0.)
    q = grid['q']
    assert grid['shape'][-1] == 1
    np.testing.assert_array_equal(q[:, 2], 0.)
    actual = paper.project(2+q[:, 0]+q[:, 2]**2, grid)
    ok = np.isfinite(actual)
    np.testing.assert_allclose(actual[ok], (2+grid['x'])[ok], atol=1e-7)
    assert np.isnan(actual[0, 0])


def test_galactic_plot_grids_intersect_the_sun_centred_sphere():
    valid = d.validity(None, {'r_out': 1.})
    z_sun = .2
    rz = paper.projection_grid('R_z', 1., 3., 40, 12, valid, z_sun=z_sun)
    np.testing.assert_array_equal(
        rz['weights'].sum(-1) > 0, (rz['x']-3.)**2+(rz['y']-z_sun)**2 < 1.)
    assert np.any((rz['y'] > 1.) & (rz['weights'].sum(-1) > 0))

    xy = paper.projection_grid('x_y', 1., 3., 40, 12, valid, .15, clip_slab=True, z_sun=z_sun)
    q = xy['q'][xy['support']]
    assert valid(q).all() and np.all(np.abs(q[:, 2]+z_sun) < .15)
    chord = np.sqrt(np.maximum(1.-xy['x']**2-xy['y']**2, 0.))
    low, high = np.maximum(-chord, -.15-z_sun), np.minimum(chord, .15-z_sun)
    np.testing.assert_allclose(xy['weights'].sum(-1), np.maximum(high-low, 0.), atol=1e-12)

    midplane = paper.projection_grid('x_y', 1., 3., 40, 12, valid, 0., z_sun=z_sun)
    np.testing.assert_allclose(midplane['q'][midplane['support'], 2], -z_sun)


def test_feh_animations_project_each_conditioned_member_at_the_window_midpoint(tmp_path, monkeypatch):
    import equinox as eqx
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    from deeppot import projections, tracer_density_feh

    class Correction(eqx.Module):
        offset: float

        def __call__(self, q, theta):
            age, feh = theta
            return self.offset * feh - jnp.log1p((age + feh) * q[2]**2)

    windows = [(0., .25), (.25, .5)]
    monkeypatch.setattr(projections, 'label_windows', lambda *args: windows)
    frames = []

    def capture(fig):
        frames.append(np.ma.filled(fig.axes[0].images[0].get_array(), np.nan))
        plt.close(fig)
        return b'frame'

    monkeypatch.setattr(projections, 'png_bytes', capture)
    monkeypatch.setattr(projections, 'gif', lambda frames, path: path.write_bytes(b'gif'))
    models = [SimpleNamespace(theta_names=['age', 'feh'], theta_dim=2,
                              log_selection_function_model=Correction(offset))
              for offset in (-100., 200.)]
    attrs = dict(r_out=.4)
    valid = d.validity(None, attrs)
    record = tracer_density_feh.plot_suite(models, attrs, valid, (3., 0., 0.), tmp_path, [2., 0.], preview=True)
    assert record['fixed_labels'] == {'age': 2.}
    assert record['feh_midpoints'] == [.125, .375]
    assert len(list((tmp_path/'gifs').glob('*.gif'))) == 4
    # The 500 pc slab reaches the sphere boundary in every XY column of the 400 pc volume.
    grid = paper.projection_grid('x_y', .4, 3., 32, 6, valid, .5, clip_slab=True)
    local_height_squared = .4**2 - grid['x']**2 - grid['y']**2
    ref_z2 = np.median(utils.inner_sphere_grid()[:, 2]**2)
    for frame, feh in zip(frames[-2:], record['feh_midpoints']):
        slope = 2. + feh
        expected = (1. + slope * local_height_squared / 3.) / (1. + slope * ref_z2)
        expected[local_height_squared <= 0.] = np.nan
        np.testing.assert_allclose(frame, expected, rtol=1e-5)


def test_ratio_color_bands_match_tenth_ticks_and_fixed_comparison_geometry():
    import matplotlib.pyplot as plt
    grid = paper.projection_grid('x_y', 1., 3., 10, 4, lambda q: np.linalg.norm(q, axis=1)<1., .1)
    fig, axs, caxs = paper._axes(2)
    boundaries = paper.ratio_boundaries()
    paper._map(axs[0], caxs[0], fig, np.ones((10,10)), grid, 'ratio',
               'coolwarm', (.5,1.5), boundaries=boundaries)
    np.testing.assert_allclose(np.diff(axs[0].collections[0].norm.boundaries), .1)
    np.testing.assert_allclose(caxs[0].get_xticks(), np.linspace(.5,1.5,11))
    np.testing.assert_allclose((boundaries[:-1]+boundaries[1:])/2, caxs[0].get_xticks())
    other, axs2, _ = paper._axes(2, contour=True)
    np.testing.assert_array_equal(axs[0].get_position().bounds, axs2[0].get_position().bounds)
    plt.close(fig); plt.close(other)


def test_zhang_shells_keep_missing_values_and_do_not_extrapolate(tmp_path):
    from deeppot.milkyway.galactic_context import Zhang24
    path = tmp_path/'dust.h5'
    with h5py.File(path, 'w') as f:
        f['distance_bins'] = [0., 1., 2.]
        g = f.create_group('map_1'); g['nside']=1; g['hp_order']=np.bytes_('nested')
        for key in ('AV_map_diff', 'AV_map_int'):
            g[key]=np.array([np.full(12, 2.),np.full(12, np.nan)])
    query = Zhang24(path, 1)
    values = query(np.array([[.5,0,0],[1.5,0,0],[3.,0,0],[0.,0,0]]), 'AV_map_diff')
    assert values[0] == 2.
    assert np.isnan(values[1:]).all()


def test_acceleration_zero_and_requested_extremes_are_band_centres():
    for key, projection, low, high in [('a_phi','R_z',-1.5,1.5),('a_phi','x_y',-1.5,1.5),
                                     ('a_z','R_z',-6.,6.),('a_z','x_y',-.5,.5)]:
        edges = paper.acceleration_boundaries(key, projection)
        centres = (edges[:-1]+edges[1:])/2
        np.testing.assert_allclose(centres[[0,-1]], [low,high])
        np.testing.assert_allclose(centres[len(centres)//2],0.,atol=1e-12)
        np.testing.assert_allclose(edges, -edges[::-1], atol=1e-12)


def test_fourfold_colour_refinement_preserves_major_tick_centres():
    import matplotlib.pyplot as plt
    grid=paper.projection_grid('x_y',1.,3.,10,4,lambda q: np.linalg.norm(q,axis=1)<1.,.1)
    values=np.geomspace(.001,3.,100).reshape(10,10)
    for log in (False,True):
        fig,axs,caxs=paper._axes(2)
        kwargs=dict(log=log, boundaries=None if log else paper.ratio_boundaries())
        for i,factor in enumerate((1,4)):
            paper._map(axs[i],caxs[i],fig,values,grid,'value',color_refinement=factor,**kwargs)
        old,new=[a.collections[0] for a in axs]
        assert new.cmap.N==4*(old.cmap.N-1)+1
        np.testing.assert_allclose(caxs[0].get_xticks(),caxs[1].get_xticks())
        if not log:
            centres=(new.norm.boundaries[:-1]+new.norm.boundaries[1:])/2
            np.testing.assert_allclose(centres[::4],caxs[1].get_xticks())
            np.testing.assert_allclose(np.diff(centres),.025)
        else:
            edges=new.levels
            np.testing.assert_allclose(np.diff(np.log10(edges)),.125)
        plt.close(fig)


def test_log_n_has_explicit_decade_labels_and_continuous_ratio_has_no_boundaries():
    import matplotlib.pyplot as plt
    from matplotlib import colors
    grid = paper.projection_grid('x_y',1.,3.,10,4,lambda q: np.linalg.norm(q,axis=1)<1.,.1)
    fig,axs,caxs=paper._axes(2)
    values = np.geomspace(.001,3.,100).reshape(10,10)
    paper._map(axs[0],caxs[0],fig,values,grid,'n (arbitrary units)',log=True)
    np.testing.assert_allclose(np.log10(caxs[0].get_xticks()),np.arange(-3,1))
    assert all('10^' in t.get_text() for t in caxs[0].get_xticklabels())
    assert caxs[0].get_xlabel()=='n (arbitrary units)'
    assert not caxs[0].xaxis.get_offset_text().get_visible()
    assert caxs[0].get_xscale() == 'log'
    paper._map(axs[1],caxs[1],fig,values,grid,'Ours/MW2022','coolwarm',(0.,2.),continuous=True)
    norm = axs[1].collections[0].norm
    assert isinstance(norm,colors.Normalize) and not isinstance(norm,colors.BoundaryNorm)
    assert (norm.vmin,norm.vmax)==(0.,2.)
    plt.close(fig)


def test_spiral_reference_radius_and_rotation_sign():
    from deeppot.milkyway.galactic_context import spiral_xy, ARMS
    r0, arms = ARMS['2014']
    row = arms[2]  # Local arm, Table 2
    x,y = spiral_xy([0., row[3]],row,r0)
    assert y[0] == 0
    assert y[1] > 0
    np.testing.assert_allclose(np.hypot(r0-x[1],y[1]),8.4)
    np.testing.assert_allclose(np.arctan2(y[1],r0-x[1]),np.deg2rad(8.9))


def test_reference_uses_identical_vertical_average_and_mask(monkeypatch):
    monkeypatch.setattr(utils, 'get_phi_values', lambda model, q, **kw:
                        (None, None, 2+q[:, 2]**2))
    grid = paper.projection_grid('x_y', 1., 3., 20, 8,
                                 lambda q: (np.linalg.norm(q, axis=1) < 1.) & (q[:, 2] >= 0), .2)
    actual = paper.reference_density(grid, 3., z_sun=.02)
    expected = paper.project(2+(grid['q'][:, 2]+.02)**2, grid)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_axisymmetric_ratio_preserves_constant_and_masks_invalid_reference():
    grid=paper.projection_grid('x_y',1.,3.,32,8,lambda q: np.linalg.norm(q,axis=1)<1,.1)
    values=np.where(grid['weights'].sum(axis=-1)>0,2.,np.nan)
    ratio=paper.axisymmetric_ratio([values,-values],grid,3.,1.,12)
    np.testing.assert_allclose(ratio[0][np.isfinite(ratio[0])],1.)
    assert np.isnan(ratio[1]).all()


def test_north_south_ratio_uses_reflected_pairs_and_masks_missing_values():
    z = np.linspace(-1., 1., 9)[:, None]
    values = np.broadcast_to(2.+.4*z, (9, 3)).copy()
    values[0, 0] = np.nan
    values[1, 1] = 0.
    ratio = paper.north_south_ratio(values)
    good = np.isfinite(ratio)
    np.testing.assert_allclose(ratio[good], np.broadcast_to(1.+.2*z, values.shape)[good])
    np.testing.assert_allclose((ratio+ratio[::-1])[good], 2.)
    assert np.isnan(ratio[[0, -1], 0]).all()
    assert np.isnan(ratio[[1, -2], 1]).all()


def test_north_south_matches_azimuthal_support_without_reevaluating_n(monkeypatch):
    # An asymmetric mask and azimuth-dependent n would falsely suggest z asymmetry.
    valid = lambda q: (np.linalg.norm(q, axis=1) < 1.) & ((q[:, 2] < 0) | (q[:, 1] > 0))
    grid = paper.projection_grid('R_z', 1., 3., 20, 16, valid)
    calls = []
    def get_n(model, q, **kwargs):
        calls.append(len(q))
        return 2.+.3*q[:, 1], np.zeros_like(q)
    monkeypatch.setattr(utils, 'get_n_values', get_n)
    result = paper.evaluate([object()], grid, ['n'], (3., 0., 0.), [1.], north_south=True)
    assert len(calls) == 1
    naive = paper.north_south_ratio(result['n'])
    assert np.nanmax(np.abs(naive-1.)) > .01
    paired = result['n_north_south_ratio']
    np.testing.assert_allclose(paired[np.isfinite(paired)], 1., atol=1e-12)
    assert np.isnan(paired[0, 0, 0])


def test_off_plane_sun_keeps_galactic_z_reflections_on_the_same_azimuth():
    z_sun = .0208
    valid = lambda q: (np.linalg.norm(q, axis=1) < 1.) & ((q[:, 2] < 0.) | (q[:, 1] > 0.))
    grid = paper.projection_grid('R_z', 1., 3., 32, 16, valid, z_sun=z_sun, matched_azimuth=True)
    grid = paper.north_south_grid(grid)
    q = grid['q'].reshape((*grid['shape'], 3))
    np.testing.assert_allclose(q[..., :2], q[::-1, ..., :2])
    np.testing.assert_allclose(q[..., 2]+q[::-1, ..., 2], -2*z_sun, atol=1e-7)
    np.testing.assert_allclose(q[:, :, 0, 2]+z_sun, grid['y'], atol=1e-7)
    # Reflectively symmetric in Galactocentric z, with a nonuniform density in azimuth.
    n = np.exp(grid['q'][:, 1] - ((grid['q'][:, 2]+z_sun)/.3)**2)
    ratio = paper.north_south_ratio(paper.project(n, grid))
    np.testing.assert_allclose(ratio[np.isfinite(ratio)], 1., atol=2e-6)
    assert np.isnan(ratio[0, 0])


def test_nobs_join_retains_original_gradients_and_rejects_wrong_rows(tmp_path):
    eta=np.arange(60).reshape(10,6).astype('f4')
    base,extra,out=[tmp_path/k for k in ('base.h5','extra.h5','view.h5')]
    with h5py.File(base,'w') as f:
        f['eta']=eta; f['dlnp_deta']=np.full((10,6),1.123456789,dtype='f8')
    with h5py.File(extra,'w') as f:
        f['eta']=eta; f['lnn_obs']=np.ones(10); f['dlnp_deta']=np.zeros((10,6))
    d.join_saved_nobs(base,extra,out,spatial_cut_applied=True)
    with h5py.File(base) as a,h5py.File(out) as b:
        np.testing.assert_array_equal(a['dlnp_deta'][:],b['dlnp_deta'][:])
        assert b['dlnp_deta'].dtype==np.dtype('f8')
        assert b.attrs['spatial_cut_applied']
        assert not Path(b.get('eta',getlink=True).filename).is_absolute()
    assert set(d.gradient_dependencies(out))=={str(base),str(extra),str(out)}
    with h5py.File(extra,'r+') as f: f['eta'][3,0]+=1
    with pytest.raises(ValueError,match='different eta'):
        d.join_saved_nobs(base,extra,tmp_path/'bad.h5')
    assert not (tmp_path/'bad.h5').exists()


def test_nobs_interpolator_uses_saved_values_and_gradients_only():
    rng=np.random.default_rng(9)
    q=rng.uniform(-1,1,(200,3)); gradient=np.array([.5,-.2,.3])
    data=dict(eta=q,lnn_obs=q@gradient,dlnn_obs_dq=np.tile(gradient,(len(q),1)))
    fn=d.nobs_from_gradients(data,neighbors=4,max_distance=.8)
    points=rng.uniform(-.4,.4,(10,3))
    np.testing.assert_allclose(fn(points),np.exp(points@gradient),rtol=1e-12)
    assert np.isnan(fn([[5.,0.,0.]])).all()
    assert d.nobs_from_gradients({'eta':q}) is None


def test_df_comparisons_share_cuts_and_uncut_requires_proof(tmp_path,monkeypatch):
    from deeppot import flow_benchmarking as legacy
    eta=np.array([[.2,0,.1,1,1,1],[.4,0,.1,1,1,1],[2.,0,.1,1,1,1]])
    samples,catalogue,grads=[tmp_path/k for k in ('sample.h5','catalogue.h5','gradients.h5')]
    for p in (samples,catalogue,grads):
        with h5py.File(p,'w') as f: f['eta']=eta
    with h5py.File(catalogue,'r+') as f: f['weights']=[1.,2.,3.]
    seen=[]
    monkeypatch.setattr(legacy,'do_plots',lambda *a,**k: seen.append(a))
    kwargs=dict(samples_path=samples,catalogue_path=catalogue,gradients_path=grads,
        valid_points=lambda q: np.linalg.norm(q[:,:3],axis=1)<1,settings={'gradient_comparison':False})
    fb.plot_saved_basic(eta,np.zeros((1,3)),np.zeros((1,3,6)),{},tmp_path/'cut',**kwargs)
    assert len(seen)==1
    np.testing.assert_array_equal(seen[0][0]['x'],eta[:2,0])
    np.testing.assert_array_equal(seen[0][1]['x'],eta[:2,0])
    np.testing.assert_array_equal(seen[0][2],[1.,2.])
    assert not (tmp_path/'cut/uncut_comparison').exists()
    with h5py.File(grads,'r+') as f: f.attrs['spatial_cut_applied']=False
    fb.plot_saved_basic(eta,np.zeros((1,3)),np.zeros((1,3,6)),{},tmp_path/'proven',**kwargs)
    assert len(seen)==3 and len(seen[-1][0]['x'])==3 and len(seen[-1][1]['x'])==3
    assert seen[-1][3]==tmp_path/'proven/uncut_comparison'


def test_paper_suite_keeps_accelerations_in_one_row(tmp_path,monkeypatch):
    import matplotlib.figure
    models=[SimpleNamespace(a=a) for a in [1.,2.,4.]]
    monkeypatch.setattr(utils,'get_phi_values',lambda m,q,**kw:
        (np.zeros(len(q)),-q,np.exp(-q[:,2]**2)*getattr(m,'a',1.)))
    monkeypatch.setattr(utils,'get_n_values',lambda m,q,**kw:
        (m.a*np.exp(-q[:,2]**2),np.zeros_like(q)))
    captured={}
    monkeypatch.setattr(matplotlib.figure.Figure,'savefig',lambda fig,path,**kw:
        captured.setdefault(Path(path).name, len(fig.axes)))
    records=paper.plot_suite(models,{'r_out':1.},lambda q: np.linalg.norm(q,axis=1)<1,
        (3.,0,0),tmp_path/'paper',{'rz_bins':16,'xy_bins':16,'slab_nodes':4,'azimuth_nodes':8,'radial_bins':8})
    assert len(records)==14 and len(captured)==14
    assert {'rho_R_z_contours_2014.png', 'rho_R_z_contours_2022.png',
            'rho_x_y_zmax_0p5kpc_contours_2014.png', 'rho_x_y_zmax_0p5kpc_contours_2022.png',
            'rho_x_y_zmax_0p2kpc_contours_2014.png', 'rho_x_y_zmax_0p2kpc_contours_2022.png',
            'rho_x_y_zmax_0p05kpc_contours_2014.png', 'rho_x_y_zmax_0p05kpc_contours_2022.png'} <= set(captured)
    assert 'n_over_axisymmetric_x_y.png' not in captured
    assert captured['accelerations_x_y_zmax_0p05kpc.png']==6
    assert captured['accelerations_R_z.png']==6  # 3 maps + 3 colorbars
    assert 'rho_over_axisymmetric_x_y.png' not in captured
    assert all(captured[name]==4 for name in captured if name.startswith('rho_x_y'))
    assert captured['sigma_R_absz_contours_2014.png']==captured['sigma_R_absz_contours_2022.png']==4
    assert captured['n_x_y.png']==captured['n_R_z.png']==4  # 2 maps + 2 colorbars
    assert all(count==2 for name,count in captured.items()
               if name not in ('accelerations_R_z.png', 'accelerations_x_y_zmax_0p05kpc.png', 'n_x_y.png', 'n_R_z.png')
               and not name.startswith(('rho_x_y', 'sigma_R_absz')))


def test_column_density_integrates_both_sides_and_stops_at_the_first_hole():
    grid=paper.projection_grid('R_z',1.,3.,8,4,lambda q: np.ones(len(q),bool))
    rho=np.where(grid['y']>0,2.,1.)                          # M_sun/pc^3, different above and below
    rho=np.where(grid['support'].reshape(grid['shape']).any(-1),rho,np.nan)
    sigma,sg=paper.column_density(rho[None],grid)
    assert sigma.shape==(1,4,8) and sg['kind']=='R_absz'
    np.testing.assert_allclose(sg['y'][:,0],[.25,.5,.75,1.])
    np.testing.assert_allclose(sigma[0,:2,3],[3.*250,3.*500])  # (2+1) M_sun/pc^3 x |z| in pc
    hole=rho.copy(); hole[5,3]=np.nan                          # z in (0.25, 0.5) at the fourth R
    s=paper.column_density(hole,grid)[0]
    assert np.isfinite(s[0,3]) and np.isnan(s[1:,3]).all() and np.isfinite(s[1,4])
    with pytest.raises(ValueError):
        paper.column_density(rho[:-1],{**grid,'edges':(grid['edges'][0],grid['edges'][1][:-1])})
