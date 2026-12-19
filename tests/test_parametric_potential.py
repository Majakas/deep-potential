"""parametric_potential: MW2022 against gala's values, the MN3 expansion, frozen parameters,
save/load, Poisson densities and the non-axisymmetric components' azimuthal means."""
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deeppot import potential
from deeppot.parametric_potential import G_NATIVE, MW2022, ParametricPotential, mn3_expansion
from deeppot.milkyway.reference_potentials import MWReferencePotential

Q = jnp.array([[0, 0, 0], [2.277, 1, .35], [-1.723, -2, -1]], dtype=jnp.float32)
lap = lambda f: jax.vmap(lambda x: jnp.trace(jax.hessian(f)(x)))


def test_mw2022_preset_matches_gala_and_reference():
    # The same Gala 1.12.0 MWP v2 fixture as tests/test_reference_potentials.py, at z_sun = 0.
    acc = [[.6347184827754775, 0, 0], [.8284403338458247, -.13807338897430413, -.2783315626440776],
           [.4699208851588053, .09398417703176105, .10499680511434413]]
    laplacian = [.6681839309261897, .27402564301479976, .03776683488802234]
    model = ParametricPotential(MW2022, z_sun=0.)
    ref = MWReferencePotential('MilkyWayPotential2022')
    np.testing.assert_allclose(-jax.vmap(jax.grad(model))(Q), acc, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(lap(model)(Q), laplacian, rtol=2e-5)
    np.testing.assert_allclose(jax.vmap(model)(Q), jax.vmap(ref)(Q), rtol=2e-6)


def test_mn3_expansion_reproduces_gala():
    masses, radii, b = mn3_expansion(4.7717e10, 2.6, 0.3)
    np.testing.assert_allclose(np.asarray(masses, dtype=float),
                               (7872306998.700792, -275625221944.33154, 320618418897.9487), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(radii, dtype=float),
                               (1.5259431976529216, 6.782764436261113, 5.894799616164217), rtol=1e-12)
    assert b == pytest.approx(.20663742603550295, rel=1e-14)


def test_z_sun_is_a_height_offset():
    shifted = ParametricPotential(MW2022, z_sun=.05)
    plane = ParametricPotential(MW2022, z_sun=0.)
    np.testing.assert_allclose(jax.vmap(shifted)(Q), jax.vmap(plane)(Q + jnp.array([0, 0, .05])), rtol=1e-6)


def test_hernquist_and_nfw_poisson_densities():
    M, c, r_s = 3e10, 0.8, 12.
    comps = [dict(kind='hernquist', name='h', M=M, c=c), dict(kind='nfw', name='n', M=M, r_s=r_s)]
    model = ParametricPotential(comps, z_sun=0.)
    r = jnp.sqrt(jnp.sum((Q - jnp.array([8.277, 0, 0]))**2, axis=1))
    rho_h = M * c / (2 * math.pi * r * (r + c)**3)
    rho_n = M / (4 * math.pi * r * (r + r_s)**2)
    for name, rho in (('h', rho_h), ('n', rho_n)):
        np.testing.assert_allclose(lap(lambda x: model(x, only=name))(Q), 4 * math.pi * G_NATIVE * rho, rtol=1e-4)


def test_miyamoto_nagai_poisson_density():
    M, a, b = 3e10, 3., .3
    model = ParametricPotential([dict(kind='miyamoto_nagai', name='d', M=M, a=a, b=b)], z_sun=0.)
    X = Q - jnp.array([8.277, 0, 0])
    R2, zb = X[:, 0]**2 + X[:, 1]**2, jnp.sqrt(X[:, 2]**2 + b * b)
    rho = b * b * M / (4 * math.pi) * (a * R2 + (a + 3 * zb) * (a + zb)**2) / ((R2 + (a + zb)**2)**2.5 * zb**3)
    np.testing.assert_allclose(lap(model)(Q), 4 * math.pi * G_NATIVE * rho, rtol=1e-4)


def test_mn3_disk_density_positive():
    model = ParametricPotential([dict(kind='mn3_exp_disk', name='d', M=3e10, h_R=2.2, h_z=0.25)], z_sun=0.)
    q = jax.random.uniform(jax.random.PRNGKey(0), (512, 3), minval=-6., maxval=6.)
    assert np.all(np.asarray(lap(model)(q)) > 0)


@pytest.mark.parametrize('comp', [
    dict(kind='dehnen_bar', name='bar', A=.2, angle=.47, R_b=4.),
    dict(kind='cox_gomez_spiral', name='arms', rho0=1e7, pitch=.21, phase=.3),
])
def test_non_axisymmetric_components_average_to_zero(comp):
    model = ParametricPotential([comp], z_sun=0.)
    phi = jnp.linspace(0, 2 * math.pi, 720, endpoint=False)
    for R, z in ((6., 0.), (8.3, .4), (10., -.8)):
        q = jnp.stack([8.277 + R * jnp.cos(phi), R * jnp.sin(phi), jnp.full_like(phi, z)], axis=1)
        values = jax.vmap(model)(q)
        assert float(jnp.max(jnp.abs(values))) > 0
        assert abs(float(jnp.mean(values))) < 1e-5 * float(jnp.max(jnp.abs(values)))
        assert np.all(np.isfinite(np.asarray(lap(model)(q))))


def test_bar_is_deepest_along_its_near_end():
    angle = .47
    model = ParametricPotential([dict(kind='dehnen_bar', name='bar', A=.2, angle=angle, R_b=4.)], z_sun=0.)
    near_end = jnp.array([8.277 - 5 * math.cos(angle), 5 * math.sin(angle), 0.])
    minor = jnp.array([8.277 - 5 * math.cos(angle + math.pi / 2), 5 * math.sin(angle + math.pi / 2), 0.])
    assert float(model(near_end)) < 0 < float(model(minor))


NEEDLE = dict(kind='long_murali_bar', name='bar', M=1e10, a=3.5, c=1.0, angle=.44)


def test_needle_bar_is_long_and_murali_s_logarithm():
    """The asinh form against the paper's logarithm in float64, beside the rod and far from it; and the bar's
    major axis lies where dehnen_bar's does."""
    model = ParametricPotential([dict(NEEDLE, b=.3)], z_sun=0.)
    q = np.asarray(jax.random.uniform(jax.random.PRNGKey(1), (2000, 3), minval=-9., maxval=9.), dtype=np.float64)
    q[:200, 1:] *= 1e-2                                            # along the Sun-GC line, close to the rod
    X, Y, Z = q[:, 0] - 8.277, q[:, 1], q[:, 2]
    xb, yb = -X * math.cos(.44) + Y * math.sin(.44), X * math.sin(.44) + Y * math.cos(.44)
    soft2 = (.3 + np.sqrt(Z**2 + 1.))**2
    t_minus, t_plus = np.sqrt((3.5 - xb)**2 + yb**2 + soft2), np.sqrt((3.5 + xb)**2 + yb**2 + soft2)
    ref = .5 * G_NATIVE * 1e10 / 3.5 * np.log((xb - 3.5 + t_minus) / (xb + 3.5 + t_plus))
    np.testing.assert_allclose(np.asarray(jax.vmap(model)(jnp.asarray(q, jnp.float32))), ref, rtol=2e-5)
    near_end = jnp.array([8.277 - 5 * math.cos(.44), 5 * math.sin(.44), 0.])
    minor = jnp.array([8.277 - 5 * math.cos(.44 + math.pi / 2), 5 * math.sin(.44 + math.pi / 2), 0.])
    assert float(model(near_end)) < float(model(minor))


def test_needle_bar_has_positive_density_and_a_point_mass_far_field():
    model = ParametricPotential([NEEDLE], z_sun=0.)
    q = jax.random.uniform(jax.random.PRNGKey(0), (512, 3), minval=-6., maxval=6.)
    assert np.all(np.asarray(lap(model)(q)) > 0)
    far = jnp.array([8.277 + 300., 200., 100.])
    np.testing.assert_allclose(float(model(far)), -G_NATIVE * 1e10 / math.sqrt(300.**2 + 200.**2 + 100.**2), rtol=1e-4)


def test_frozen_parameters_never_move():
    from deeppot.fit_all import get_optimizer_and_schedule
    model = ParametricPotential(MW2022, free=['disk.M', 'halo.r_s', 'z_sun'])
    opt, _ = get_optimizer_and_schedule(dict(type='CosineAnnealing', init=1e-2, lr_factor=1e-3, num_cycles=1,
                                             decay_factor=.5, warmup_epochs=1), steps_per_epoch=5, epochs=4)
    state = opt.init(eqx.filter(model, eqx.is_array))
    loss = lambda m: jnp.sum(jax.vmap(jax.grad(m))(Q)**2) + jnp.sum(jax.vmap(m)(Q))
    for _ in range(20):
        g = eqx.filter_grad(loss)(model)
        updates, state = opt.update(g, state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
    u = np.asarray(model.u)
    free = np.array(model.free)
    assert np.all(u[~free] == 0) and np.all(u[free] != 0)
    assert set(model.free_values()) == {'phi.disk.M', 'phi.halo.r_s', 'phi.z_sun'}


def test_potential_model_roundtrip(tmp_path):
    phi = dict(type='Parametric', components=[dict(c) for c in MW2022], r0=8.277, free=['disk.h_R', 'bulge.M'],
               scale=[1., 1., 1.])
    model = potential.PotentialModel(jax.random.PRNGKey(3), str(tmp_path), phi,
                                     frameshift_params=dict(omega=-.4, r0=8.277),
                                     selection_function_params=dict(type='MLP', width=8, depth=1))
    model = eqx.tree_at(lambda m: m.phi_model.net.u, model, jnp.arange(len(model.phi_model.net.u)) * .01)
    model.save()
    loaded, _ = potential.PotentialModel.load(tmp_path, load_history=False)
    np.testing.assert_array_equal(loaded.phi_model.net.u, model.phi_model.net.u)
    np.testing.assert_array_equal(jax.vmap(loaded.phi_model)(Q), jax.vmap(model.phi_model)(Q))
    history = potential.get_trainable_scalar_history(loaded)
    assert {'phi.disk.h_R', 'phi.bulge.M', 'omega'} <= set(history)
    assert history["phi.disk.h_R"] == pytest.approx(2.6 * math.exp(.02), rel=1e-6)


def test_unknown_names_raise():
    with pytest.raises(ValueError, match='unknown parameters'):
        ParametricPotential(MW2022, free=['disk.mass'])
    with pytest.raises(ValueError, match='unknown component kind'):
        ParametricPotential([dict(kind='plummer', name='p', M=1.)])


def test_summary_is_physical():
    s = ParametricPotential(MW2022).summary()
    assert 200 < s['v_c_sun'] < 260
    assert 0.005 < s['rho_dm_sun'] < 0.02
    assert 0.05 < s['rho_sun'] < 0.2
    assert 40 < s['Sigma_1p1'] < 100
    bar = ParametricPotential([*MW2022, dict(kind='dehnen_bar', name='bar', A=.2, angle=.4, R_b=3.)]).summary()
    assert bar['bar.A_Rb3'] == pytest.approx(.2 * 27, rel=1e-6)


def test_warp_moves_only_the_disks_mid_plane():
    A, R_w, phi_w = -.03, 9., math.pi
    disk = dict(kind='mn3_exp_disk', name='d', M=3e10, h_R=2.6, h_z=.3)
    halo = dict(kind='nfw', name='h', M=8e11, r_s=17.)
    flat = ParametricPotential([disk, halo], z_sun=0.)
    warped = ParametricPotential([disk, halo, dict(kind='warp', name='w', A=A, R_w=R_w, phi_w=phi_w)], z_sun=0.)
    zero = ParametricPotential([disk, halo, dict(kind='warp', name='w', A=0., R_w=R_w, phi_w=phi_w)], z_sun=0.)
    q = jnp.array([[8.277 - 13 * math.cos(.4), 13 * math.sin(.4), .3],     # R 13, Y > 0
                   [8.277 - 13 * math.cos(.4), -13 * math.sin(.4), .3],    # R 13, Y < 0
                   [3., 1., -.2]])                                         # inside R_w
    np.testing.assert_array_equal(jax.vmap(zero)(q), jax.vmap(flat)(q))
    np.testing.assert_allclose(jax.vmap(lambda x: warped(x, only='h'))(q), jax.vmap(lambda x: flat(x, only='h'))(q))
    X, Y = q[:, 0] - 8.277, q[:, 1]
    z_w = A * np.maximum(np.hypot(X, Y) - R_w, 0)**2 * np.sin(np.arctan2(Y, X) - phi_w)
    assert z_w[0] > 0 > z_w[1] and z_w[2] == 0            # A < 0, phi_w = pi: up at l = 90 deg, down at 270
    shifted = q - jnp.stack([jnp.zeros(3), jnp.zeros(3), jnp.asarray(z_w, jnp.float32)], axis=1)
    np.testing.assert_allclose(jax.vmap(lambda x: warped(x, only='d'))(q),
                               jax.vmap(lambda x: flat(x, only='d'))(shifted), rtol=1e-6)
    assert np.all(np.isfinite(np.asarray(jax.vmap(jax.grad(warped))(q))))


BOUNDS = {'disk.h_z': (0.1, 1.0), 'halo.q': (0.5, 1.5), 'z_sun': (-0.05, 0.1), 'halo.M': (1e11, 5e12)}


def test_bounded_parameters_start_at_init_with_unit_slope_and_stay_inside():
    free = list(BOUNDS) + ['disk.M']
    plain = ParametricPotential(MW2022, free=free)
    bounded = ParametricPotential(MW2022, free=free, bounds=BOUNDS)
    values = lambda m: lambda u: eqx.tree_at(lambda x: x.u, m, u).values()
    np.testing.assert_array_equal(bounded.values(), plain.values())            # u = 0 is the initial value, exactly
    np.testing.assert_allclose(jax.jacfwd(values(bounded))(bounded.u), jax.jacfwd(values(plain))(plain.u), rtol=1e-6)
    rows = [bounded.names.index(n) for n in BOUNDS]
    lo, hi = np.array([BOUNDS[n] for n in BOUNDS]).T
    slack = 1e-6 * np.maximum(np.abs(lo), np.abs(hi))                           # float32 rounds a value onto its bound
    for seed in range(8):                                                       # any u: inside
        v = np.asarray(values(bounded)(jax.random.normal(jax.random.PRNGKey(seed), bounded.u.shape) * 3), dtype=float)
        assert np.all((v[rows] >= lo - slack) & (v[rows] <= hi + slack))
    v = np.asarray(values(bounded)(jnp.full(bounded.u.shape, 0.02)), dtype=float)   # a small step: strictly inside
    assert np.all((v[rows] > lo) & (v[rows] < hi))
    for sign, edge in ((-1., lo), (1., hi)):                                    # far along u: at the bound, not past it
        far = jnp.zeros_like(bounded.u).at[jnp.array(rows)].set(sign * 200.)
        np.testing.assert_allclose(np.asarray(values(bounded)(far), dtype=float)[rows], edge, rtol=1e-5, atol=1e-7)
        assert np.all(np.isfinite(np.asarray(jax.jacfwd(values(bounded))(far))))
    unbounded = bounded.names.index('disk.M')                                   # an unbounded parameter is untouched
    u = jnp.zeros_like(bounded.u).at[unbounded].set(0.7)
    assert float(values(bounded)(u)[unbounded]) == pytest.approx(4.7717e10 * math.exp(0.7), rel=1e-6)


def test_at_bounds_names_the_parameters_a_bound_stopped():
    model = ParametricPotential(MW2022, free=list(BOUNDS), bounds=BOUNDS)
    assert model.at_bounds() == {}
    u = model.u.at[model.names.index('disk.h_z')].set(-50.).at[model.names.index('halo.q')].set(50.)
    assert eqx.tree_at(lambda m: m.u, model, u).at_bounds() == {'disk.h_z': 'lower', 'halo.q': 'upper'}
    assert ParametricPotential(MW2022).at_bounds() == {}


def test_bounds_must_contain_the_initial_value():
    for bounds, match in (({'disk.h_z': (0.4, 1.0)}, 'must contain'), ({'disk.h_z': (0.1, 0.3)}, 'must contain'),
                          ({'disk.h_z': (0., 1.)}, 'positive'), ({'disk.height': (0.1, 1.)}, 'unknown parameters')):
        with pytest.raises(ValueError, match=match):
            ParametricPotential(MW2022, bounds=bounds)


def test_bounded_model_roundtrip(tmp_path):
    phi = dict(type='Parametric', components=[dict(c) for c in MW2022], r0=8.277, free=list(BOUNDS),
               bounds={k: list(v) for k, v in BOUNDS.items()}, scale=[1., 1., 1.])
    model = potential.PotentialModel(jax.random.PRNGKey(3), str(tmp_path), phi, frameshift_params=dict(omega=-.4, r0=8.277),
                                     selection_function_params=dict(type='MLP', width=8, depth=1))
    model = eqx.tree_at(lambda m: m.phi_model.net.u, model, jnp.linspace(-4., 4., len(model.phi_model.net.u)))
    model.save()
    loaded, _ = potential.PotentialModel.load(tmp_path, load_history=False)
    assert loaded.phi_model.net.bounded == model.phi_model.net.bounded and len(loaded.phi_model.net.bounded) == len(BOUNDS)
    np.testing.assert_array_equal(loaded.phi_model.net.values(), model.phi_model.net.values())
    np.testing.assert_array_equal(jax.vmap(loaded.phi_model)(Q), jax.vmap(model.phi_model)(Q))
