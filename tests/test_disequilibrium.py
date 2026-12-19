"""The experimental disequilibrium terms (`deeppot.disequilibrium`). CPU, seconds.

Each term is checked against the flow it stands for, written here with autodiff independently of the library: the rate
T is d ln f / dt of a DF carried by that flow. The shear term's velocity moments are checked on a Gaussian (it changes
neither n nor the mean velocity, and shears the ellipsoid at gamma Var(V_phi)). Off is the frame it was, and a model
with terms trains, is logged and round-trips with its mean-velocity table.
"""
import numpy as np
import pytest

R0, V0 = 8.277, np.array([-0.093, -2.515, -0.0859])
FRAME = {"omega": -0.26, "r0": R0, **{f"v0_{k}": float(v) for k, v in zip("xyz", V0)}}
KNOTS = [4.3, 8.3, 12.3]
MLP = {"type": "MLP", "width": 16, "depth": 2, "scale": [1.0] * 3}
LAYER = dict(layer_r=(0.5, 8.0, 14.0), layer_tilt_x=(0.0, 0.0, 0.02), layer_tilt_y=(0.0, 0.01, -0.03), z_sun=0.03)
MU = np.array([0.1, -2.2, 0.05])


def _points(n=512, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-3.0, 3.0, size=(n, 3)).astype("f4"), (rng.normal(scale=0.4, size=(n, 3)) + [0, -2.0, 0]).astype("f4")


def _ln_n(qi):
    import jax.numpy as jnp
    X = qi - jnp.array([R0, 0.0, 0.0])
    R, phi = jnp.sqrt(X[0]**2 + X[1]**2), jnp.arctan2(X[1], X[0])
    return -R / 3.0 + 0.3 * jnp.cos(2 * phi - 0.2 * R) - 2.0 * (X[2] - 0.05 * R * jnp.sin(phi))**2


def _ln_p(qi, pi):
    import jax.numpy as jnp
    V = pi - jnp.asarray(MU, dtype=jnp.float32)
    return -V[0]**2 * (1 + 0.1 * qi[2]) - (V[1] + 0.1 * qi[0])**2 / 0.5 - (V[2] - 0.2 * V[0] + 0.05 * qi[1])**2 - 0.3 * V[0] * V[1]


def _grads(q, p):
    import jax
    import jax.numpy as jnp
    q, p = jnp.asarray(q), jnp.asarray(p)
    gq, gp = jax.vmap(jax.grad(_ln_p, argnums=(0, 1)))(q, p)
    return q, p, gq, gp, jax.vmap(jax.grad(_ln_n))(q)


def _frame(**block):
    from deeppot.potential import FrameShift
    return FrameShift(**FRAME, disequilibrium=block)


def _with_mean(fs, mu=MU):
    """The frame with a constant mean-velocity table."""
    import equinox as eqx
    import jax.numpy as jnp
    return eqx.tree_at(lambda f: f.diseq.mean_v, fs, jnp.zeros_like(fs.diseq.mean_v) + jnp.asarray(mu, dtype=jnp.float32))


def _cyl(qi):
    import jax.numpy as jnp
    X, Y = qi[0] - R0, qi[1]
    return X, Y, jnp.sqrt(X**2 + Y**2), jnp.arctan2(Y, X)


def test_off_is_the_frame_it_was():
    import jax
    from deeppot.potential import FrameShift
    a, b = FrameShift(**FRAME), FrameShift(**FRAME, disequilibrium=None)
    assert a.diseq is None and b.diseq is None
    c = _frame(split=0.0)
    assert len(jax.tree_util.tree_leaves(c)) == len(jax.tree_util.tree_leaves(a)) + 2      # the number and its flag
    q, p, gq, gp, gn = _grads(*_points())
    assert np.all(np.asarray(_frame(split=0.0, bend_m=[0, 2], knots=KNOTS).diseq.rate(c, q, p, gq, gp, gn)) == 0)
    assert _frame().diseq is None               # an empty block is off
    with pytest.raises(ValueError):
        _frame(z_sun=0.0)                       # a block turns on at least one term
    with pytest.raises(ValueError):
        _frame(bend_m=[0])                      # a spline needs knots
    with pytest.raises(ValueError):
        _frame(shear=[0.0, 0.0])                # coefficients need knots
    with pytest.raises(ValueError):
        c.diseq.rate(c, q, p, gq, gp, None)     # the split acts on ln n


def test_split_turns_n_alone():
    import jax
    import jax.numpy as jnp
    from deeppot.potential import bspline_basis
    q, p, gq, gp, gn = _grads(*_points())
    coef = np.array([1.5, -0.7, 0.4, 2.0, -1.1], dtype="f4")

    def rate(d_omega):
        def moved(eps, qi):                     # n turned by eps * d_omega about the GC's z axis
            X, Y, R, phi = _cyl(qi)
            a = phi - eps * d_omega(R)
            return _ln_n(jnp.array([R0 + R * jnp.cos(a), R * jnp.sin(a), qi[2]]))
        return jax.vmap(jax.grad(moved), in_axes=(None, 0))(0.0, q)

    fs = _frame(split=3.0)
    assert np.allclose(fs.diseq.rate(fs, q, p, gq, gp, gn), rate(lambda R: 0.03), rtol=2e-4, atol=2e-5)
    fs = _frame(split=coef, knots=KNOTS)
    spline = lambda R: 0.01 * bspline_basis(R, KNOTS)[0] @ coef
    assert np.allclose(fs.diseq.rate(fs, q, p, gq, gp, gn), rate(spline), rtol=2e-4, atol=2e-5)


def test_bend_moves_the_layer_vertically():
    import jax
    import jax.numpy as jnp
    from deeppot.potential import bspline_basis
    q, p, gq, gp, gn = _grads(*_points())
    coef = np.random.default_rng(3).normal(size=(3, 5)).astype("f4")
    fs = _frame(bend_m=[0, 2], bend=coef.ravel(), knots=KNOTS)

    def moved(eps, qi, pi):
        X, Y, R, phi = _cyl(qi)
        b = bspline_basis(R, KNOTS)[0]
        B = 0.01 * (b @ coef[0] + jnp.cos(2 * phi) * (b @ coef[1]) + jnp.sin(2 * phi) * (b @ coef[2]))
        qm = qi - eps * jnp.array([0.0, 0.0, 1.0]) * B
        return _ln_n(qm) + _ln_p(qm, pi)
    want = jax.vmap(jax.grad(moved), in_axes=(None, 0, 0))(0.0, q, p)
    assert np.allclose(fs.diseq.rate(fs, q, p, gq, gp, gn), want, rtol=2e-4, atol=2e-5)
    assert np.any(np.abs(want) > 1e-3)


def test_breathing_is_a_volume_preserving_flow_about_the_layer():
    import jax
    import jax.numpy as jnp
    q, p, gq, gp, gn = _grads(*_points())
    fs = _with_mean(_frame(breathe=4.0, **LAYER))
    lr, tx, ty = (jnp.asarray(LAYER[k], dtype=jnp.float32) for k in ("layer_r", "layer_tilt_x", "layer_tilt_y"))

    def zeta(qi):
        X, Y = qi[0] - R0, qi[1]
        zg = qi[2] + LAYER["z_sun"]
        r = jnp.sqrt(X**2 + Y**2 + zg**2)
        return zg + jnp.interp(r, lr, tx) * X + jnp.interp(r, lr, ty) * Y

    def moved(eps, qi, pi):                     # d zeta/dt = kappa zeta, dV_z/dt = -kappa (V_z - mu_z), traced back by eps
        k = 0.04
        qm = qi - eps * k * zeta(qi) * jnp.array([0.0, 0.0, 1.0])
        pm = pi + eps * k * (pi[2] - MU[2]) * jnp.array([0.0, 0.0, 1.0])
        return _ln_n(qm) + _ln_p(qm, pm)
    want = jax.vmap(jax.grad(moved), in_axes=(None, 0, 0))(0.0, q, p)
    assert np.allclose(fs.diseq.rate(fs, q, p, gq, gp, gn), want, rtol=2e-4, atol=2e-5)
    assert np.allclose(fs.diseq.zeta(q[:, 0] - R0, q[:, 1], q[:, 2]), jax.vmap(zeta)(q), atol=1e-6)


def test_shear_changes_neither_density_nor_mean_velocity():
    import jax.numpy as jnp
    rng = np.random.default_rng(5)
    n = 400_000
    cov = np.array([[0.16, 0.03, 0.01], [0.03, 0.09, -0.02], [0.01, -0.02, 0.04]])
    q = np.tile(np.array([[1.0, 2.0, 0.1]], dtype="f4"), (n, 1))
    X, Y = q[0, 0] - R0, q[0, 1]
    eR, ephi = np.array([X, Y, 0]) / np.hypot(X, Y), np.array([-Y, X, 0]) / np.hypot(X, Y)
    d = rng.multivariate_normal(np.zeros(3), cov, size=n)
    p = (MU + d).astype("f4")
    gp = (-d @ np.linalg.inv(cov)).astype("f4")
    fs = _with_mean(_frame(shear=5.0))
    T = np.asarray(fs.diseq.rate(fs, jnp.asarray(q), jnp.asarray(p), jnp.zeros((n, 3)), jnp.asarray(gp), None), dtype=np.float64)
    dR, dphi = d @ eR, d @ ephi
    se = lambda x: 5 * np.std(x) / np.sqrt(n)
    assert abs(np.mean(T)) < se(T)                                          # d ln n / dt = 0
    for v in (dR, dphi, d[:, 2]):
        assert abs(np.mean(v * T)) < se(v * T)                              # the mean velocity stays
    want = 0.05 * ephi @ cov @ ephi                                         # d Cov(V_R, V_phi) / dt = gamma Var(V_phi)
    assert abs(np.mean(dR * dphi * T) - want) < se(dR * dphi * T)
    # A wrong mean passes as a force along R: the first moment is gamma (mean - mu)_phi.
    off = _with_mean(fs, MU + 0.5 * ephi)
    T = np.asarray(off.diseq.rate(off, jnp.asarray(q), jnp.asarray(p), jnp.zeros((n, 3)), jnp.asarray(gp), None), dtype=np.float64)
    assert abs(np.mean(dR * T) - 0.05 * -0.5) < se(dR * T)
    # The taper: all of the term at the mid-plane, none above b.
    tap = _with_mean(_frame(shear=5.0, shear_taper=[0.2, 0.6], z_sun=0.0))
    for z, frac in ((0.1, 1.0), (0.4, 0.5), (0.7, 0.0)):
        qz = jnp.asarray(q).at[:, 2].set(z)
        Tz = tap.diseq.rate(tap, qz, jnp.asarray(p), jnp.zeros((n, 3)), jnp.asarray(gp), None)
        assert np.allclose(Tz[:64], frac * fs.diseq.rate(fs, qz, jnp.asarray(p), jnp.zeros((n, 3)), jnp.asarray(gp), None)[:64], atol=1e-6)


def test_mean_velocity_table_reads_back_a_linear_field():
    import jax.numpy as jnp
    from deeppot.disequilibrium import mean_velocity_table
    rng = np.random.default_rng(7)
    q = rng.uniform(-2.0, 2.0, size=(400_000, 3))
    A = np.array([[0.1, -0.05, 0.3], [0.02, 0.2, -0.1], [0.0, 0.04, 0.05]])
    p = MU + q @ A.T + rng.normal(scale=0.3, size=q.shape)
    fs = _frame(breathe=0.0, mean_extent=3.0, mean_cell=0.5)
    table = mean_velocity_table(q, p, 3.0, 0.5)
    assert table.shape == fs.diseq.mean_v.shape == (13, 13, 13, 3) and np.all(np.isfinite(table))
    assert np.all(np.isnan(np.asarray(fs.diseq.mean_v)))                   # unprepared: loudly wrong
    fs = _with_mean(fs, table)
    inner = rng.uniform(-1.4, 1.4, size=(256, 3)).astype("f4")
    assert np.allclose(fs.diseq.mean(jnp.asarray(inner)), MU + inner @ A.T, atol=0.03)
    # Outside the rows the table holds the nearest supported node, and beyond the grid its edge.
    assert np.all(np.isfinite(np.asarray(fs.diseq.mean(jnp.asarray([[2.9, 2.9, 2.9], [9.0, 0.0, 0.0]], dtype=jnp.float32)))))


def test_terms_train_are_logged_and_round_trip(tmp_path):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from deeppot import disequilibrium, potential as P
    block = dict(split=0.5, shear=-2.0, breathe=1.0, bend_m=[0], knots=KNOTS, shear_taper=[0.2, 0.6], mean_extent=3.0, mean_cell=1.0, **LAYER)
    sel = {"type": "MLP", "width": 16, "depth": 2, "scale": [1.0] * 3}
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params={**FRAME, "disequilibrium": block},
                         selection_function_params=sel)
    q, p = _points(16384)
    g = np.random.default_rng(1).normal(size=(16384, 6)).astype("f4")
    with_nan = P.cbe_residual(m, q, p, g[:, :3], g[:, 3:], batch_size=4096)
    assert np.all(np.isnan(with_nan))
    m = disequilibrium.prepare(m, q, p)
    d = m.frameshift_model.diseq
    assert np.all(np.isfinite(np.asarray(d.mean_v)))
    hist = P.get_trainable_scalar_history(m)
    assert hist["split"] == 0.5 and hist["shear"] == -2.0 and hist["breathe"] == 1.0 and "bend_5" in hist and "mean_v" not in hist
    spec = P.build_trainable_filter(m, train_selfn=True).frameshift_model.diseq
    assert spec.split is True and spec.shear is True and spec.bend is True and spec.breathe is True and spec.mean_v is False
    held = P.FrameShift(**FRAME, disequilibrium=dict(shear=1.0, shear_trainable=False))
    assert held.diseq.shear_trainable is False

    args = [jnp.asarray(x) for x in (q, p, g[:, :3], g[:, 3:])]
    loss = lambda fm: P.get_phi_loss(m.phi_model, fm, m.log_selection_function_model, *args)[0]
    grads = eqx.filter_grad(loss)(m.frameshift_model).diseq
    for c in (grads.split, grads.shear, grads.bend, grads.breathe):
        assert np.all(np.isfinite(c)) and np.all(np.asarray(c) != 0)
    assert np.all(np.asarray(grads.mean_v) == 0)
    with pytest.raises(NotImplementedError):
        P.get_phi_loss(m.phi_model, m.frameshift_model, m.log_selection_function_model, *args, core=jnp.ones(16384))

    # The residual is the frame's own plus the terms' rate, in the loss and in cbe_residual alike.
    plain = P.PotentialModel(jax.random.key(0), str(tmp_path / "plain"), phi_params=dict(MLP), frameshift_params=dict(FRAME),
                             selection_function_params=sel)
    plain = eqx.tree_at(lambda t: (t.phi_model, t.log_selection_function_model), plain, (m.phi_model, m.log_selection_function_model))
    gn = -jax.vmap(jax.grad(m.log_selection_function_model))(args[0])
    T = np.asarray(d.rate(m.frameshift_model, *args, gn))
    r0, r1 = (P.cbe_residual(x, q, p, g[:, :3], g[:, 3:], batch_size=4096) for x in (plain, m))
    assert np.allclose(r1 - r0, T, atol=1e-4) and np.std(T) > 1e-3

    m.save()
    loaded, _ = P.PotentialModel.load(tmp_path, load_history=False)
    ld = loaded.frameshift_model.diseq
    assert np.array_equal(np.asarray(ld.mean_v), np.asarray(d.mean_v)) and float(ld.shear) == -2.0 and ld.shear_taper == (0.2, 0.6)
    assert np.allclose(P.cbe_residual(loaded, q, p, g[:, :3], g[:, 3:], batch_size=4096), r1, atol=1e-6)
