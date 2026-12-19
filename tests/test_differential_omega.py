"""Differential rotation Omega(R) in `potential.FrameShift`. CPU, seconds.

Stationarity in the frame is {f, H - Omega(R) L_z} = 0, so the frame terms of the CBE are
derivatives of K = |p - v0|^2 / 2 - Omega(R) L_z: p - u = dK/dp and w = dK/dq. The tests
check that against autodiff of a K written here independently of the library, that a DF
f(H - Omega(R) L_z) has zero residual, and that a rigid frame is what it was before.

The annulus frame (`omega_frame='annulus'`) is dt f = -Omega(R) df/dphi instead: its terms must be
Omega(R) times the derivative along a rotation of positions and velocities together, and any
axisymmetric DF must be stationary in it whatever Omega(R) is.
"""
import numpy as np

R0, V0 = 8.277, np.array([-0.093, -2.515, -0.0859])
FRAME = {"omega": -0.4, "r0": R0, **{f"v0_{k}": float(v) for k, v in zip("xyz", V0)}}   # plain floats: the metadata is static
COEFFS, R_SCALE = [0.06, -0.03, 0.02], 4.0
CUBIC = {**FRAME, "omega_degree": 3, "omega_poly": COEFFS, "omega_R_scale": R_SCALE}
MLP = {"type": "MLP", "width": 16, "depth": 2, "scale": [1.0] * 3}
# The leaves of a FrameShift before Omega(R): a checkpoint is read leaf by leaf, in this order.
RIGID_LEAVES = ["omega", "r0", "v0_x", "v0_y", "v0_z", "n_dim", "omega_trainable", "r0_trainable",
                "v0_x_trainable", "v0_y_trainable", "v0_z_trainable"]


def _points(n=512, seed=0):
    """Heliocentric positions in a 4 kpc cube and velocities of a disc rotating past the Sun."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-4.0, 4.0, size=(n, 3))
    p = rng.normal(scale=0.4, size=(n, 3))
    return q.astype("f4"), p.astype("f4")


def _omega_true(R):
    import jax.numpy as jnp
    s = (R - R0) / R_SCALE
    return -0.4 + COEFFS[0] * s + COEFFS[1] * s**2 + COEFFS[2] * s**3 + 0 * jnp.asarray(R)


def _K(qi, pi):
    """|V|^2 / 2 - Omega(R) L_z for one point, in Galactocentric X = q - (r0, 0, 0), V = p - v0."""
    import jax.numpy as jnp
    X, V = qi - jnp.array([R0, 0.0, 0.0]), pi - jnp.asarray(V0, dtype=jnp.float32)
    Lz = X[0] * V[1] - X[1] * V[0]
    return 0.5 * jnp.sum(V**2) - _omega_true(jnp.sqrt(X[0]**2 + X[1]**2)) * Lz


def test_rigid_frame_keeps_its_leaves_and_terms():
    import jax
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    fs = FrameShift(**FRAME)
    assert [path[-1].name for path, _ in jax.tree_util.tree_flatten_with_path(fs)[0]] == RIGID_LEAVES
    q, p = _points()
    u, w = (np.asarray(x) for x in fs(jnp.asarray(q), jnp.asarray(p)))
    om = FRAME["omega"]
    u_old = np.stack([-om * q[:, 1] + V0[0], om * (q[:, 0] - R0) + V0[1], np.full(len(q), V0[2])], axis=1)
    w_old = np.stack([-om * (p[:, 1] - V0[1]), om * (p[:, 0] - V0[0]), np.zeros(len(q))], axis=1)
    assert np.allclose(u, u_old, atol=1e-5) and np.allclose(w, w_old, atol=1e-5)
    # A cubic with zero coefficients is the rigid frame.
    u3, w3 = FrameShift(**{**FRAME, "omega_degree": 3, "omega_R_scale": R_SCALE})(jnp.asarray(q), jnp.asarray(p))
    assert np.allclose(u3, u, atol=1e-5) and np.allclose(w3, w, atol=1e-5)


def test_frame_terms_are_the_derivatives_of_omega_lz():
    import jax
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    fs = FrameShift(**CUBIC)
    q, p = _points()
    u, w = (np.asarray(x) for x in fs(jnp.asarray(q), jnp.asarray(p)))
    dK_dq, dK_dp = (np.asarray(x) for x in jax.vmap(jax.grad(_K, argnums=(0, 1)))(jnp.asarray(q), jnp.asarray(p)))
    assert np.allclose(p - u, dK_dp, atol=1e-5)
    assert np.allclose(w, dK_dq, atol=1e-5)
    # The differential term is not negligible here: the test would fail without it.
    assert np.abs(w - np.asarray(FrameShift(**FRAME)(jnp.asarray(q), jnp.asarray(p))[1])).max() > 0.05
    # Omega(R) and its derivative, against the independent polynomial.
    R = jnp.linspace(4.0, 12.0, 33)
    val, der = fs.omega_of_R(R)
    assert np.allclose(val, _omega_true(R), atol=1e-6)
    assert np.allclose(der, jax.vmap(jax.grad(_omega_true))(R), atol=1e-6)
    assert np.isclose(fs.omega_of_R(jnp.array([R0]))[0][0], FRAME["omega"])    # omega is Omega at |r0|


def test_df_of_the_frame_hamiltonian_has_zero_residual(tmp_path):
    """f = exp(-(H - Omega(R) L_z) / sigma^2) is stationary in the differential frame, not in a rigid one."""
    import jax
    import jax.numpy as jnp
    from deeppot import potential as P
    v_c, sigma2 = 2.3, 0.5

    def phi(qi):                     # a logarithmic halo about the GC
        X = qi - jnp.array([R0, 0.0, 0.0])
        return 0.5 * v_c**2 * jnp.log(X[0]**2 + X[1]**2 + (X[2] / 0.8)**2 + 1.0)

    def ln_f(qi, pi):
        return -(_K(qi, pi) + phi(qi)) / sigma2

    q, p = _points(seed=1)
    gq, gp = (np.asarray(x) for x in jax.vmap(jax.grad(ln_f, argnums=(0, 1)))(jnp.asarray(q), jnp.asarray(p)))
    force = -np.asarray(jax.vmap(jax.grad(phi))(jnp.asarray(q)))
    scale = np.mean(np.abs(np.sum((p - V0) * gq, axis=1)))       # the size of one term of the residual
    for frame, stationary in ((CUBIC, True), (FRAME, False)):
        m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params=frame)
        r = np.abs(P.cbe_residual(m, q, p, gq, gp, 256, force=force)) / scale
        assert (r.max() < 1e-4) if stationary else (r.mean() > 1e-2), (frame, r.mean(), r.max())


def test_cubic_frame_trains_logs_and_round_trips(tmp_path):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from deeppot import potential as P
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params=dict(CUBIC))
    fs = m.frameshift_model
    assert fs.omega_degree == 3 and fs.omega_poly_trainable
    hist = P.get_trainable_scalar_history(m)
    assert np.allclose([hist["omega"]] + [hist[f"omega_poly_{k}"] for k in (1, 2, 3)], [FRAME["omega"]] + COEFFS)
    assert P.build_trainable_filter(m).frameshift_model.omega_poly is True
    # The coefficients follow omega_trainable unless told otherwise.
    fixed = P.FrameShift(**{**CUBIC, "omega_trainable": False})
    assert fixed.omega_poly_trainable is False
    only_omega = P.PotentialModel(jax.random.key(0), str(tmp_path / "b"), phi_params=dict(MLP),
                                  frameshift_params={**CUBIC, "omega_poly_trainable": False})
    spec = P.build_trainable_filter(only_omega).frameshift_model
    assert spec.omega is True and spec.omega_poly is False
    # The CBE loss reaches the coefficients.
    q, p = (jnp.asarray(x) for x in _points(64))
    g = jnp.asarray(np.random.default_rng(2).normal(size=(64, 6)).astype("f4"))
    grads = eqx.filter_grad(lambda f: P.get_phi_loss(m.phi_model, f, None, q, p, g[:, :3], g[:, 3:])[0])(fs)
    assert np.all(np.isfinite(grads.omega_poly)) and np.all(np.asarray(grads.omega_poly) != 0)
    # Saved and loaded with its coefficients and static settings.
    m = eqx.tree_at(lambda t: t.frameshift_model.omega_poly, m, jnp.array([0.1, 0.2, -0.3]))
    m.save()
    loaded, _ = P.PotentialModel.load(tmp_path, load_history=False)
    assert np.allclose(loaded.frameshift_model.omega_poly, [0.1, 0.2, -0.3])
    assert loaded.frameshift_model.omega_R_scale == R_SCALE and loaded.frameshift_model.omega_R_ref is None


def test_l2_omega_poly_adds_its_penalty_outside_the_cbe_term(tmp_path):
    import jax
    import jax.numpy as jnp
    from deeppot import potential as P
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params=dict(CUBIC))
    q, p = (jnp.asarray(x) for x in _points(64))
    g = jnp.asarray(np.random.default_rng(3).normal(size=(64, 6)).astype("f4"))
    loss = lambda lam: P.get_phi_loss(m.phi_model, m.frameshift_model, None, q, p, g[:, :3], g[:, 3:], l2_omega_poly=lam)
    (l0, n0), (l1, n1) = loss(0.0), loss(0.5)
    assert np.isclose(float(l1 - l0), 0.5 * np.sum(np.square(COEFFS)), rtol=1e-4) and float(n1) == float(n0)


ANNULUS = {**CUBIC, "omega_frame": "annulus"}


def _ln_f_bar(qi, pi):
    """A non-axisymmetric ln f: an m = 2 density pattern times a velocity ellipsoid tilted with phi."""
    import jax.numpy as jnp
    X, V = qi - jnp.array([R0, 0.0, 0.0]), pi - jnp.asarray(V0, dtype=jnp.float32)
    R, phi = jnp.sqrt(X[0]**2 + X[1]**2), jnp.arctan2(X[1], X[0])
    vR, vphi = (X[0] * V[0] + X[1] * V[1]) / R, (X[0] * V[1] - X[1] * V[0]) / R
    return (-R / 3.0 + 0.3 * jnp.cos(2 * phi - 0.2 * R) - X[2]**2 - (vR**2 + 0.5 * vR * vphi * jnp.sin(2 * phi))
            - (vphi + 2.2)**2 / 0.5 - V[2]**2)


def test_annulus_frame_terms_turn_the_pattern_at_omega_of_R():
    """(u - v0) . df/dq + w . df/dp is Omega(R) times d/d(eps) f at positions and velocities rotated by eps."""
    import jax
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    fs = FrameShift(**ANNULUS)
    q, p = _points()
    u, w = (np.asarray(x) for x in fs(jnp.asarray(q), jnp.asarray(p)))
    gq, gp = (np.asarray(x) for x in jax.vmap(jax.grad(_ln_f_bar, argnums=(0, 1)))(jnp.asarray(q), jnp.asarray(p)))
    c = jnp.array([R0, 0.0, 0.0])

    def turned(eps, qi, pi):          # positions about the GC, velocities relative to v0, by the same angle
        rot = jnp.array([[jnp.cos(eps), -jnp.sin(eps), 0.0], [jnp.sin(eps), jnp.cos(eps), 0.0], [0.0, 0.0, 1.0]])
        v0 = jnp.asarray(V0, dtype=jnp.float32)
        return _ln_f_bar(rot @ (qi - c) + c, rot @ (pi - v0) + v0)

    dphi = np.asarray(jax.vmap(jax.grad(turned), in_axes=(None, 0, 0))(0.0, jnp.asarray(q), jnp.asarray(p)))
    R = np.hypot(q[:, 0] - R0, q[:, 1])
    lhs = np.sum((u - V0) * gq, axis=1) + np.sum(w * gp, axis=1)
    assert np.allclose(lhs, np.asarray(_omega_true(R)) * dphi, atol=2e-4 * np.abs(lhs).max())
    # It is the rigid frame's w with Omega replaced by Omega(R): no L_z dOmega/dR term.
    om = np.asarray(_omega_true(R))
    assert np.allclose(w[:, :2], np.stack([-om * (p[:, 1] - V0[1]), om * (p[:, 0] - V0[0])], axis=1), atol=1e-5)
    # The canonical frame differs from it by that term.
    w_c = np.asarray(FrameShift(**CUBIC)(jnp.asarray(q), jnp.asarray(p))[1])
    assert np.abs(w_c - w).max() > 0.05


def test_axisymmetric_df_is_stationary_in_the_annulus_frame_only(tmp_path):
    """f(H, L_z) has zero residual for any Omega(R) in the annulus frame; the canonical one adds L_z Omega' df/dv_R."""
    import jax
    import jax.numpy as jnp
    from deeppot import potential as P
    v_c, sigma2 = 2.3, 0.5

    def phi(qi):
        X = qi - jnp.array([R0, 0.0, 0.0])
        return 0.5 * v_c**2 * jnp.log(X[0]**2 + X[1]**2 + (X[2] / 0.8)**2 + 1.0)

    def ln_f(qi, pi):                 # H - Omega0 L_z with a constant Omega0: a function of H and L_z only
        X, V = qi - jnp.array([R0, 0.0, 0.0]), pi - jnp.asarray(V0, dtype=jnp.float32)
        return -(0.5 * jnp.sum(V**2) + phi(qi) + 0.3 * (X[0] * V[1] - X[1] * V[0])) / sigma2

    q, p = _points(seed=4)
    gq, gp = (np.asarray(x) for x in jax.vmap(jax.grad(ln_f, argnums=(0, 1)))(jnp.asarray(q), jnp.asarray(p)))
    force = -np.asarray(jax.vmap(jax.grad(phi))(jnp.asarray(q)))
    scale = np.mean(np.abs(np.sum((p - V0) * gq, axis=1)))
    for frame, stationary in ((ANNULUS, True), (CUBIC, False)):
        m = P.PotentialModel(jax.random.key(0), str(tmp_path / frame.get("omega_frame", "canonical")),
                             phi_params=dict(MLP), frameshift_params=frame)
        r = np.abs(P.cbe_residual(m, q, p, gq, gp, 256, force=force)) / scale
        assert (r.max() < 1e-4) if stationary else (r.mean() > 1e-2), (frame, r.mean(), r.max())


def test_annulus_flag_is_static_checked_and_round_trips(tmp_path):
    import jax
    import pytest
    from deeppot import potential as P
    with pytest.raises(ValueError):
        P.FrameShift(**{**CUBIC, "omega_frame": "annuli"})
    assert P.FrameShift(**CUBIC).omega_frame == "canonical"       # metadata from before the flag still loads
    rigid = [x for x in jax.tree_util.tree_leaves(P.FrameShift(**FRAME))]
    assert len(jax.tree_util.tree_leaves(P.FrameShift(**{**FRAME, "omega_frame": "annulus"}))) == len(rigid)
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params=dict(ANNULUS))
    m.save()
    loaded, _ = P.PotentialModel.load(tmp_path, load_history=False)
    assert loaded.frameshift_model.omega_frame == "annulus"
    assert np.allclose(loaded.frameshift_model.omega_poly, COEFFS)


# ---- Omega(R) as a B-spline (`omega_knots`) ----

KNOTS = [2.5, 5.0, 7.0, 9.0, 11.0, 14.5]
SPLINE_C = [0.05, -0.02, 0.03, 0.0, -0.04, 0.01, 0.06, -0.03]     # len(KNOTS) - 1 + 3
SPLINE = {**FRAME, "omega_knots": KNOTS, "omega_spline": SPLINE_C}


def test_bspline_basis_is_scipys_and_constant_outside():
    from scipy.interpolate import BSpline
    from deeppot.potential import bspline_basis
    for degree in (1, 2, 3):
        t = np.concatenate([np.repeat(KNOTS[0], degree), KNOTS, np.repeat(KNOTS[-1], degree)])
        n = len(KNOTS) - 1 + degree
        x = np.concatenate([np.linspace(KNOTS[0], KNOTS[-1], 401), KNOTS])
        B, dB = (np.asarray(a) for a in bspline_basis(x, KNOTS, degree))
        assert B.shape == dB.shape == (len(x), n)
        assert np.allclose(B.sum(axis=1), 1, atol=1e-5) and B.min() >= 0
        ref = np.stack([BSpline(t, np.eye(n)[j], degree)(x) for j in range(n)], axis=1)
        assert np.allclose(B, ref, atol=2e-5), degree
        inner = (x > KNOTS[0] + 1e-3) & (x < KNOTS[-1] - 1e-3) & ~np.isin(x, KNOTS)   # a degree-1 derivative jumps at knots
        dref = np.stack([BSpline(t, np.eye(n)[j], degree).derivative()(x) for j in range(n)], axis=1)
        assert np.allclose(dB[inner], dref[inner], atol=2e-4), degree
        # Outside the knots: the end value, and no slope.
        Bo, dBo = (np.asarray(a) for a in bspline_basis(np.array([0.0, 1.0, 20.0]), KNOTS, degree))
        assert np.allclose(Bo[:2], np.eye(n)[0], atol=1e-6) and np.allclose(Bo[2], np.eye(n)[-1], atol=1e-6)
        assert np.all(dBo == 0)


def test_spline_frame_is_rigid_at_zero_and_keeps_omega_at_the_sun():
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    q, p = (jnp.asarray(x) for x in _points())
    u0, w0 = FrameShift(**FRAME)(q, p)
    for frame in ("canonical", "annulus"):
        u, w = FrameShift(**{**FRAME, "omega_knots": KNOTS, "omega_frame": frame})(q, p)
        assert np.allclose(u, u0, atol=1e-6) and np.allclose(w, w0, atol=1e-6)
    fs = FrameShift(**SPLINE)
    assert fs.differential and fs.omega_degree == 0 and fs.omega_spline_trainable
    assert np.isclose(float(fs.omega_of_R(R0)[0]), FRAME["omega"], atol=1e-6)
    # One number added to every coefficient changes nothing.
    shifted = FrameShift(**{**SPLINE, "omega_spline": [c + 0.7 for c in SPLINE_C]})
    R = np.linspace(1.0, 16.0, 200)
    assert np.allclose(fs.omega_of_R(R)[0], shifted.omega_of_R(R)[0], atol=1e-5)
    # dOmega/dR is the derivative of Omega(R).
    Rm = np.linspace(2.6, 14.4, 300)
    num = (np.asarray(fs.omega_of_R(Rm + 5e-3)[0]) - np.asarray(fs.omega_of_R(Rm - 5e-3)[0])) / 1e-2
    assert np.allclose(fs.omega_of_R(Rm)[1], num, atol=2e-3)


def test_cubic_spline_reproduces_the_cubic_polynomial_frame():
    import jax.numpy as jnp
    from deeppot.potential import FrameShift, bspline_basis
    # A cubic is in the span of a cubic spline: solve for its coefficients, then the two frames must agree.
    R = np.linspace(KNOTS[0], KNOTS[-1], 400)
    B = np.asarray(bspline_basis(R, KNOTS, 3)[0], dtype=np.float64)
    c = np.linalg.lstsq(B, np.asarray(_omega_true(R), dtype=np.float64) - FRAME["omega"], rcond=None)[0]
    rng = np.random.default_rng(5)                      # points with Galactocentric R inside the knots
    Rq, ang = rng.uniform(3.0, 14.0, 400), rng.uniform(0, 2 * np.pi, 400)
    q = np.stack([R0 + Rq * np.cos(ang), Rq * np.sin(ang), rng.uniform(-2, 2, 400)], axis=1).astype("f4")
    p = rng.normal(scale=0.4, size=(400, 3)).astype("f4")
    for frame in ("canonical", "annulus"):
        spline = FrameShift(**{**FRAME, "omega_knots": KNOTS, "omega_spline": c.tolist(), "omega_frame": frame})
        poly = FrameShift(**{**CUBIC, "omega_frame": frame})
        assert np.allclose(spline.omega_of_R(Rq)[0], _omega_true(Rq), atol=2e-5)
        (us, ws), (up, wp) = spline(jnp.asarray(q), jnp.asarray(p)), poly(jnp.asarray(q), jnp.asarray(p))
        assert np.allclose(us, up, atol=3e-4) and np.allclose(ws, wp, atol=3e-4), frame


def test_spline_coefficient_acts_locally_where_a_polynomial_one_does_not():
    from deeppot.potential import FrameShift
    R_in = np.linspace(2.5, 10.9, 100)                  # inside the next-to-last knot
    base = np.asarray(FrameShift(**SPLINE).omega_of_R(R_in)[0])
    outer = list(SPLINE_C)
    outer[-1] += 1.0                                     # the outermost basis function lives in 11-14.5 kpc
    assert np.allclose(FrameShift(**{**SPLINE, "omega_spline": outer}).omega_of_R(R_in)[0], base, atol=1e-6)
    R_out = np.linspace(11.5, 14.5, 20)
    assert np.abs(np.asarray(FrameShift(**{**SPLINE, "omega_spline": outer}).omega_of_R(R_out)[0])
                  - np.asarray(FrameShift(**SPLINE).omega_of_R(R_out)[0])).max() > 0.1
    # The same change of the outer disk in a polynomial moves the inner disk.
    poly = lambda c3: np.asarray(FrameShift(**{**CUBIC, "omega_poly": COEFFS[:2] + [c3]}).omega_of_R(np.array([4.0]))[0])
    assert abs(poly(COEFFS[2] + 0.5) - poly(COEFFS[2]))[0] > 0.1


def test_spline_frame_trains_logs_penalises_and_round_trips(tmp_path):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import pytest
    from deeppot import potential as P
    with pytest.raises(ValueError):
        P.FrameShift(**{**CUBIC, "omega_knots": KNOTS})             # a polynomial and a spline
    with pytest.raises(ValueError):
        P.FrameShift(**{**FRAME, "omega_knots": KNOTS, "omega_spline": [0.0] * 3})
    with pytest.raises(ValueError):
        P.FrameShift(**{**FRAME, "omega_knots": [5.0, 5.0, 9.0]})
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params=dict(SPLINE))
    fs = m.frameshift_model
    hist = P.get_trainable_scalar_history(m)
    assert np.allclose([hist[f"omega_spline_{k}"] for k in range(1, len(SPLINE_C) + 1)], SPLINE_C)
    spec = P.build_trainable_filter(m).frameshift_model
    assert spec.omega is True and spec.omega_spline is True
    fixed = P.PotentialModel(jax.random.key(0), str(tmp_path / "b"), phi_params=dict(MLP),
                             frameshift_params={**SPLINE, "omega_spline_trainable": False})
    assert P.build_trainable_filter(fixed).frameshift_model.omega_spline is False
    # The CBE loss reaches the coefficients, along directions other than the constant one.
    rng = np.random.default_rng(2)
    Rq, ang = rng.uniform(3.0, 14.0, 256), rng.uniform(0, 2 * np.pi, 256)
    q = jnp.asarray(np.stack([R0 + Rq * np.cos(ang), Rq * np.sin(ang), rng.uniform(-2, 2, 256)], axis=1).astype("f4"))
    p = jnp.asarray(rng.normal(scale=0.4, size=(256, 3)).astype("f4"))
    g = jnp.asarray(rng.normal(size=(256, 6)).astype("f4"))
    loss = lambda f, lam=0.0: P.get_phi_loss(m.phi_model, f, None, q, p, g[:, :3], g[:, 3:], l2_omega_spline=lam)
    grads = np.asarray(eqx.filter_grad(lambda f: loss(f)[0])(fs).omega_spline)
    assert np.all(np.isfinite(grads)) and np.abs(grads).max() > 0 and abs(grads.sum()) < 1e-4 * np.abs(grads).sum()
    # The penalty is on second differences, outside the CBE term: a linear trend costs nothing.
    (l0, n0), (l1, n1) = loss(fs), loss(fs, 0.5)
    c = np.asarray(SPLINE_C)
    assert np.isclose(float(l1 - l0), 0.5 * np.sum((c[2:] - 2 * c[1:-1] + c[:-2])**2), rtol=1e-4) and float(n1) == float(n0)
    line = eqx.tree_at(lambda f: f.omega_spline, fs, jnp.linspace(-0.1, 0.2, len(SPLINE_C)))
    assert np.isclose(float(loss(line, 0.5)[0]), float(loss(line)[0]), atol=1e-6)
    # Saved and loaded with its coefficients and knots; a rigid frame's leaves are untouched by the new fields.
    m.save()
    loaded, _ = P.PotentialModel.load(tmp_path, load_history=False)
    assert np.allclose(loaded.frameshift_model.omega_spline, SPLINE_C)
    assert loaded.frameshift_model.omega_knots == tuple(KNOTS) and loaded.frameshift_model.omega_spline_degree == 3
    assert [path[-1].name for path, _ in jax.tree_util.tree_flatten_with_path(P.FrameShift(**FRAME))[0]] == RIGID_LEAVES
