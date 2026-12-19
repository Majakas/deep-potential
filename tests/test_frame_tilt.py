"""The tilt rate of `potential.FrameShift` (`tilt_degree`). CPU, seconds.

The frame's angular velocity is Omega(R) z + omega_perp(r), omega_perp in the plane and a polynomial in the spherical
radius r. The tests check, against rotation matrices and autodiff written here independently of the library, that
the terms are rotations of positions and velocities together about the in-plane axes, that the flow preserves volume,
that a rigidly tilted disc precessing at Omega_w is exactly stationary in the frame the docstring gives, that a warped
one is to first order in its tilt, and that the coefficients train, are logged and round-trip. The warp term (`warp_r`:
the tilt's shape given, the precession rate fitted) is checked the same way, and that the rate is identified.
"""
import numpy as np

R0, V0 = 8.277, np.array([-0.093, -2.515, -0.0859])
FRAME = {"omega": -0.26, "r0": R0, **{f"v0_{k}": float(v) for k, v in zip("xyz", V0)}}
R_SCALE, SCALE = 4.0, 0.01
TX, TY = [0.8, -1.5, 0.6], [-0.4, 0.9, 1.1]
TILT = {**FRAME, "omega_degree": 3, "omega_poly": [0.06, -0.03, 0.02], "omega_R_scale": R_SCALE, "omega_frame": "annulus",
        "tilt_degree": 2, "tilt_x": TX, "tilt_y": TY}
MLP = {"type": "MLP", "width": 16, "depth": 2, "scale": [1.0] * 3}


def _points(n=512, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-4.0, 4.0, size=(n, 3)).astype("f4"), (rng.normal(scale=0.4, size=(n, 3)) + [0, -2.0, 0]).astype("f4")


def _rot(axis, eps):
    """The rotation by eps about a unit axis (Rodrigues)."""
    import jax.numpy as jnp
    K = jnp.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return jnp.eye(3) + jnp.sin(eps) * K + (1 - jnp.cos(eps)) * K @ K


def _ln_f(qi, pi):
    """A ln f with no symmetry: a tilted, lopsided disc with a velocity ellipsoid that depends on position."""
    import jax.numpy as jnp
    X, V = qi - jnp.array([R0, 0.0, 0.0]), pi - jnp.asarray(V0, dtype=jnp.float32)
    R, phi = jnp.sqrt(X[0]**2 + X[1]**2), jnp.arctan2(X[1], X[0])
    return (-R / 3.0 + 0.3 * jnp.cos(2 * phi - 0.2 * R) - (X[2] - 0.1 * R * jnp.sin(phi))**2 - V[0]**2 * (1 + 0.1 * X[2])
            - (V[1] + 2.2)**2 / 0.5 - (V[2] - 0.2 * V[0] + 0.05 * X[1])**2)


def _turned(axis, f=_ln_f):
    """d/d(eps) of f at positions about the GC and velocities relative to v0, both rotated by eps about `axis`."""
    import jax
    import jax.numpy as jnp
    c, v0 = jnp.array([R0, 0.0, 0.0]), jnp.asarray(V0, dtype=jnp.float32)
    return jax.vmap(jax.grad(lambda eps, qi, pi: f(_rot(axis, eps) @ (qi - c) + c, _rot(axis, eps) @ (pi - v0) + v0)), in_axes=(None, 0, 0))


def _frame_terms(fs, q, p, f=_ln_f):
    """(u - v0) . df/dq + w . df/dp: minus the time derivative the frame assigns to f."""
    import jax
    import jax.numpy as jnp
    u, w = (np.asarray(x) for x in fs(jnp.asarray(q), jnp.asarray(p)))
    gq, gp = (np.asarray(x) for x in jax.vmap(jax.grad(f, argnums=(0, 1)))(jnp.asarray(q), jnp.asarray(p)))
    return np.sum((u - V0) * gq, axis=1) + np.sum(w * gp, axis=1)


def test_no_tilt_is_the_frame_it_was():
    import jax
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    q, p = _points()
    plain = {k: v for k, v in TILT.items() if not k.startswith("tilt")}
    a, b = FrameShift(**plain), FrameShift(**{**plain, "tilt_degree": 1})
    assert a.tilt_degree is None and a.tilt_x is None and b.tilt_degree == 1
    assert len(jax.tree_util.tree_leaves(b)) == len(jax.tree_util.tree_leaves(a)) + 4      # two arrays, two flags
    for x, y in zip(a(jnp.asarray(q), jnp.asarray(p)), b(jnp.asarray(q), jnp.asarray(p))):   # zero coefficients: no tilt
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert np.all(np.asarray(a(jnp.asarray(q), jnp.asarray(p))[1])[:, 2] == 0)


def test_tilt_terms_turn_positions_and_velocities_about_the_in_plane_axes():
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    fs = FrameShift(**TILT)
    q, p = _points()
    X = q - np.array([R0, 0, 0])
    R, r = np.hypot(X[:, 0], X[:, 1]), np.linalg.norm(X, axis=1)
    s = (r - R0) / R_SCALE
    tx, ty = (SCALE * sum(c * s**k for k, c in enumerate(C)) for C in (TX, TY))
    assert np.allclose(np.asarray(fs.tilt_of_r(r)), [tx, ty], atol=1e-6)
    omega = np.asarray(fs.omega_of_R(R)[0])
    d = [np.asarray(_turned(jnp.array(axis))(0.0, jnp.asarray(q), jnp.asarray(p))) for axis in np.eye(3, dtype="f4")]
    lhs = _frame_terms(fs, q, p)
    assert np.allclose(lhs, tx * d[0] + ty * d[1] + omega * d[2], atol=2e-4 * np.abs(lhs).max())
    assert np.abs(tx * d[0] + ty * d[1]).mean() > 1e-2 * np.abs(lhs).mean()                  # the tilt part is tested, not lost in the rest


def test_tilt_flow_preserves_volume():
    """div_q u = 0 and div_p w = 0: f is carried as a density, at any degree, because the rate depends on spherical r."""
    import jax
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    fs = FrameShift(**TILT)
    q, p = _points(256, seed=1)
    one = lambda k: (lambda qi, pi: fs(qi[None], pi[None])[k][0])
    div_u = jax.vmap(lambda qi, pi: jnp.trace(jax.jacfwd(one(0), argnums=0)(qi, pi)))(jnp.asarray(q), jnp.asarray(p))
    div_w = jax.vmap(lambda qi, pi: jnp.trace(jax.jacfwd(one(1), argnums=1)(qi, pi)))(jnp.asarray(q), jnp.asarray(p))
    grad_u = jax.vmap(lambda qi, pi: jnp.abs(jax.jacfwd(one(0), argnums=0)(qi, pi)).max())(jnp.asarray(q), jnp.asarray(p))
    assert np.abs(np.asarray(div_u)).max() < 1e-4 * np.asarray(grad_u).max()
    assert np.abs(np.asarray(div_w)).max() < 1e-6


def _tilted_disc(psi, phi_n=0.7):
    """ln f of a disc whose shell of spherical radius r is tilted by psi(r) about the line of nodes at phi_n."""
    import jax.numpy as jnp

    def base(X, V):                   # axisymmetric about z, not symmetric in z: a function of R, z, v_R, v_phi, v_z
        R = jnp.sqrt(X[0]**2 + X[1]**2)
        vR, vphi = (X[0] * V[0] + X[1] * V[1]) / R, (X[0] * V[1] - X[1] * V[0]) / R
        return -R / 3.0 - 4 * X[2]**2 + 0.5 * X[2] - vR**2 * (1 + 0.2 * X[2]) - (vphi + 2.2)**2 / 0.5 - (V[2] - 0.1 * vR)**2 * 3

    def ln_f(qi, pi):
        X, V = qi - jnp.array([R0, 0.0, 0.0]), pi - jnp.asarray(V0, dtype=jnp.float32)
        back = _rot(jnp.array([jnp.cos(phi_n), jnp.sin(phi_n), 0.0]), -psi(jnp.sqrt(jnp.sum(X**2))))
        return base(back @ X, back @ V)

    return ln_f, np.array([np.sin(phi_n), -np.cos(phi_n)])


def test_rigidly_tilted_precessing_disc_is_exactly_stationary():
    """All shells tilted by psi, precessing about z at Omega_w, the pattern in the disc turning at any Omega_p: the
    frame Omega_w z + (Omega_p - Omega_w) n, n the disc's normal, removes the time derivative, -Omega_w df/dphi."""
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    psi, omega_w, omega_p = 0.15, -0.03, -0.26
    ln_f, direction = _tilted_disc(lambda r: psi)
    q, p = _points(seed=2)
    c = omega_p - omega_w
    tilt = c * np.sin(psi) * direction / SCALE
    fs = FrameShift(**{**FRAME, "omega": omega_w + c * np.cos(psi), "tilt_degree": 0, "tilt_x": [tilt[0]], "tilt_y": [tilt[1]]})
    precession = omega_w * np.asarray(_turned(jnp.array([0.0, 0.0, 1.0]), ln_f)(0.0, jnp.asarray(q), jnp.asarray(p)))
    lhs = _frame_terms(fs, q, p, ln_f)
    assert np.abs(precession).mean() > 1e-3
    assert np.allclose(lhs, precession, atol=3e-4 * np.abs(lhs).max())
    untilted = _frame_terms(FrameShift(**{**FRAME, "omega": omega_p}), q, p, ln_f)
    assert np.abs(untilted - precession).mean() > 30 * np.abs(lhs - precession).mean()


def test_warped_precessing_disc_is_stationary_to_first_order_in_the_tilt():
    """psi(r) linear in r: omega_perp = (Omega_p - Omega_w) psi(r) (sin phi_n, -cos phi_n) leaves a residual of order psi^2."""
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    a, b, omega_w, omega_p = 0.02, 0.03, -0.03, -0.26                     # psi = a + b s: 0.02 at R0, up to 0.05
    ln_f, direction = _tilted_disc(lambda r: a + b * (r - R0) / R_SCALE)
    q, p = _points(seed=3)
    c = omega_p - omega_w
    frame = {**FRAME, "omega": omega_p, "omega_R_scale": R_SCALE}
    fs = FrameShift(**{**frame, "tilt_degree": 1, "tilt_x": list(c * direction[0] * np.array([a, b]) / SCALE),
                       "tilt_y": list(c * direction[1] * np.array([a, b]) / SCALE)})
    precession = omega_w * np.asarray(_turned(jnp.array([0.0, 0.0, 1.0]), ln_f)(0.0, jnp.asarray(q), jnp.asarray(p)))
    with_tilt = np.abs(_frame_terms(fs, q, p, ln_f) - precession).mean()
    without = np.abs(_frame_terms(FrameShift(**frame), q, p, ln_f) - precession).mean()
    assert with_tilt < 0.1 * without, (with_tilt, without)


def test_tilt_trains_is_logged_and_round_trips(tmp_path):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import pytest
    from deeppot import potential as P
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params=dict(TILT))
    fs = m.frameshift_model
    assert fs.tilt_degree == 2 and fs.tilt_x_trainable and fs.tilt_y_trainable
    hist = P.get_trainable_scalar_history(m)
    assert np.allclose([hist[f"tilt_x_{k}"] for k in (1, 2, 3)], TX) and np.allclose([hist[f"tilt_y_{k}"] for k in (1, 2, 3)], TY)
    spec = P.build_trainable_filter(m).frameshift_model
    assert spec.tilt_x is True and spec.tilt_y is True
    held = P.PotentialModel(jax.random.key(0), str(tmp_path / "held"), phi_params=dict(MLP),
                            frameshift_params={**TILT, "tilt_trainable": False})
    spec = P.build_trainable_filter(held).frameshift_model
    assert spec.tilt_x is False and spec.tilt_y is False and spec.omega is True
    q, p = _points(256)
    g = np.random.default_rng(1).normal(size=(256, 6)).astype("f4")
    loss = lambda fm: P.get_phi_loss(m.phi_model, fm, None, jnp.asarray(q), jnp.asarray(p), jnp.asarray(g[:, :3]), jnp.asarray(g[:, 3:]))[0]
    grads = eqx.filter_grad(loss)(fs)
    for c in (grads.tilt_x, grads.tilt_y):
        assert np.all(np.isfinite(c)) and np.all(np.asarray(c) != 0)
    m = eqx.tree_at(lambda t: t.frameshift_model.tilt_x, m, jnp.array([0.1, 0.2, -0.3]))
    m.save()
    loaded, _ = P.PotentialModel.load(tmp_path, load_history=False)
    assert np.allclose(loaded.frameshift_model.tilt_x, [0.1, 0.2, -0.3]) and np.allclose(loaded.frameshift_model.tilt_y, TY)
    with pytest.raises(ValueError):
        P.FrameShift(**{**FRAME, "tilt_x": [0.1]})
    with pytest.raises(ValueError):
        P.FrameShift(**{**FRAME, "tilt_degree": 1, "tilt_x": [0.1]})


WARP_R = (0.5, 6.0, 9.0, 12.0, 20.0)
WARP = {**{k: v for k, v in TILT.items() if not k.startswith("tilt")}, "warp_r": WARP_R, "warp_tilt_x": (0.0, 0.0, 0.01, -0.02, -0.03),
        "warp_tilt_y": (0.0, 0.0, -0.015, -0.04, -0.06), "warp_omega": -0.05}


def test_warp_term_is_its_shape_times_the_rate_and_preserves_volume():
    import jax
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    fs = FrameShift(**WARP)
    assert fs.tilt_degree is None and fs.warp_omega_trainable
    q, p = _points()
    X = q - np.array([R0, 0, 0])
    R, r = np.hypot(X[:, 0], X[:, 1]), np.linalg.norm(X, axis=1)
    rate = np.asarray(fs.omega_of_R(r)[0]) - WARP["warp_omega"]
    tx, ty = (rate * np.interp(r, WARP_R, WARP[k]) for k in ("warp_tilt_x", "warp_tilt_y"))
    assert np.allclose(np.asarray(fs.tilt_of_r(r)), [tx, ty], atol=1e-6) and np.abs(tx).max() > 1e-3
    d = [np.asarray(_turned(jnp.array(axis))(0.0, jnp.asarray(q), jnp.asarray(p))) for axis in np.eye(3, dtype="f4")]
    lhs = _frame_terms(fs, q, p)
    assert np.allclose(lhs, tx * d[0] + ty * d[1] + np.asarray(fs.omega_of_R(R)[0]) * d[2], atol=2e-4 * np.abs(lhs).max())
    both = FrameShift(**{**WARP, "tilt_degree": 2, "tilt_x": TX, "tilt_y": TY})                 # the two tilt rates add
    assert np.allclose(np.asarray(both.tilt_of_r(r)), np.asarray(fs.tilt_of_r(r)) + np.asarray(FrameShift(**TILT).tilt_of_r(r)), atol=1e-6)
    one = lambda qi, pi: fs(qi[None], pi[None])[0][0]
    jac = jax.vmap(jax.jacfwd(one, argnums=0))(jnp.asarray(q[:128]), jnp.asarray(p[:128]))
    assert np.abs(np.trace(np.asarray(jac), axis1=1, axis2=2)).max() < 1e-4 * np.abs(np.asarray(jac)).max()


def test_warp_term_makes_a_warped_precessing_disc_stationary_and_identifies_its_rate():
    """The docstring's frame: t(r) = psi(r) (sin phi_n, -cos phi_n) and warp_omega = Omega_w. The residual is smallest
    at the true rate, so the stationarity loss can find it."""
    import jax.numpy as jnp
    from deeppot.potential import FrameShift
    a, b, omega_w, omega_p = 0.02, 0.03, -0.03, -0.26
    psi = lambda r: a + b * (r - R0) / R_SCALE
    ln_f, direction = _tilted_disc(psi)
    q, p = _points(seed=4)
    knots = (0.5, 20.0)                                                   # psi is linear in r, so two radii give it exactly
    frame = lambda rate: FrameShift(**{**FRAME, "omega": omega_p, "warp_r": knots, "warp_omega": rate,
                                       "warp_tilt_x": [psi(r) * direction[0] for r in knots], "warp_tilt_y": [psi(r) * direction[1] for r in knots]})
    precession = omega_w * np.asarray(_turned(jnp.array([0.0, 0.0, 1.0]), ln_f)(0.0, jnp.asarray(q), jnp.asarray(p)))
    error = lambda fs: np.abs(_frame_terms(fs, q, p, ln_f) - precession).mean()
    assert error(frame(omega_w)) < 0.1 * error(FrameShift(**{**FRAME, "omega": omega_p}))
    rates = omega_w + np.linspace(-0.1, 0.1, 21)
    assert abs(rates[np.argmin([error(frame(x)) for x in rates])] - omega_w) < 0.011
    assert np.allclose(np.asarray(frame(omega_p).tilt_of_r(np.array([5.0, 12.0]))), 0, atol=1e-7)     # co-rotating warp: no tilt rate


def test_warp_term_trains_is_logged_and_round_trips(tmp_path):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import pytest
    from deeppot import potential as P
    plain = {k: v for k, v in WARP.items() if not k.startswith("warp")}
    assert len(jax.tree_util.tree_leaves(P.FrameShift(**WARP))) == len(jax.tree_util.tree_leaves(P.FrameShift(**plain))) + 2
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params={**WARP, "warp_r": list(WARP_R)})
    fs = m.frameshift_model
    assert np.isclose(P.get_trainable_scalar_history(m)["warp_omega"], WARP["warp_omega"])
    assert P.build_trainable_filter(m).frameshift_model.warp_omega is True
    held = P.PotentialModel(jax.random.key(0), str(tmp_path / "held"), phi_params=dict(MLP), frameshift_params={**WARP, "warp_omega_trainable": False})
    assert P.build_trainable_filter(held).frameshift_model.warp_omega is False
    q, p = _points(256)
    g = np.random.default_rng(1).normal(size=(256, 6)).astype("f4")
    grads = eqx.filter_grad(lambda fm: P.get_phi_loss(m.phi_model, fm, None, jnp.asarray(q), jnp.asarray(p), jnp.asarray(g[:, :3]), jnp.asarray(g[:, 3:]))[0])(fs)
    assert np.isfinite(grads.warp_omega) and float(grads.warp_omega) != 0
    m = eqx.tree_at(lambda t: t.frameshift_model.warp_omega, m, jnp.array(-0.11))
    m.save()
    loaded = P.PotentialModel.load(tmp_path, load_history=False)[0].frameshift_model
    assert np.isclose(loaded.warp_omega, -0.11) and loaded.warp_r == WARP_R and loaded.warp_tilt_y == WARP["warp_tilt_y"]
    for bad in ({"warp_tilt_x": [0.1, 0.2]}, {"warp_r": [8.0, 12.0]}, {"warp_r": [12.0, 8.0], "warp_tilt_x": [0, 0], "warp_tilt_y": [0, 0]}):
        with pytest.raises(ValueError):
            P.FrameShift(**{**FRAME, **bad})


def test_warp_rate_can_depend_on_the_shell(tmp_path):
    """`warp_omega_degree`: Omega_w(r) = warp_omega + c s, s = (r - warp_omega_r_ref) / omega_R_scale. Degree 0 is the
    frame it was; a disc whose shells precess each at its own rate is stationary to first order with that Omega_w(r),
    which the residual identifies; the coefficient trains, is logged and round-trips."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import pytest
    from deeppot import potential as P
    q, p = _points(seed=5)
    r = np.linalg.norm(q - np.array([R0, 0, 0]), axis=1)
    one, flat = P.FrameShift(**WARP), P.FrameShift(**{**WARP, "warp_omega_degree": 1})
    assert one.warp_omega_poly is None and len(jax.tree_util.tree_leaves(flat)) == len(jax.tree_util.tree_leaves(one)) + 2
    for x, y in zip(one(jnp.asarray(q), jnp.asarray(p)), flat(jnp.asarray(q), jnp.asarray(p))):      # zero slope: one rate
        assert np.array_equal(np.asarray(x), np.asarray(y))
    fs = P.FrameShift(**{**WARP, "warp_omega_degree": 1, "warp_omega_poly": [0.04], "warp_omega_r_ref": 12.0})
    rate_w = WARP["warp_omega"] + 0.04 * (r - 12.0) / R_SCALE
    assert np.allclose(np.asarray(fs.warp_omega_of_r(r)), rate_w, atol=1e-6)
    assert np.allclose(np.asarray(fs.tilt_of_r(r)), [(np.asarray(fs.omega_of_R(r)[0]) - rate_w) * np.interp(r, WARP_R, WARP[k])
                                                     for k in ("warp_tilt_x", "warp_tilt_y")], atol=1e-6)
    at_r0 = P.FrameShift(**{**WARP, "warp_omega_degree": 1, "warp_omega_poly": [0.04]})              # Omega's reference radius
    assert np.allclose(np.asarray(at_r0.warp_omega_of_r(np.array([R0, R0 + R_SCALE]))), WARP["warp_omega"] + np.array([0, 0.04]), atol=1e-6)

    a, b, omega_w, slope, omega_p = 0.02, 0.03, -0.03, 0.08, -0.26
    psi = lambda x: a + b * (x - R0) / R_SCALE
    ln_f, direction = _tilted_disc(psi)
    knots = (0.5, 20.0)
    frame = lambda c: P.FrameShift(**{**FRAME, "omega": omega_p, "omega_R_scale": R_SCALE, "warp_r": knots, "warp_omega": omega_w,
                                      "warp_omega_degree": 1, "warp_omega_poly": [c],
                                      "warp_tilt_x": [psi(x) * direction[0] for x in knots], "warp_tilt_y": [psi(x) * direction[1] for x in knots]})
    turned = np.asarray(_turned(jnp.array([0.0, 0.0, 1.0]), ln_f)(0.0, jnp.asarray(q), jnp.asarray(p)))
    precession = (omega_w + slope * (r - R0) / R_SCALE) * turned                        # each shell turns about z at its own rate
    error = lambda f: np.abs(_frame_terms(f, q, p, ln_f) - precession).mean()
    assert error(frame(slope)) < 0.5 * error(frame(0.0))
    slopes = slope + np.linspace(-0.1, 0.1, 21)
    assert abs(slopes[np.argmin([error(frame(c)) for c in slopes])] - slope) < 0.021

    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP),
                         frameshift_params={**WARP, "warp_r": list(WARP_R), "warp_omega_degree": 1, "warp_omega_r_ref": 12.0})
    assert P.get_trainable_scalar_history(m)["warp_omega_poly_1"] == 0
    assert P.build_trainable_filter(m).frameshift_model.warp_omega_poly is True
    g = np.random.default_rng(1).normal(size=(len(q), 6)).astype("f4")
    grads = eqx.filter_grad(lambda fm: P.get_phi_loss(m.phi_model, fm, None, jnp.asarray(q), jnp.asarray(p), jnp.asarray(g[:, :3]), jnp.asarray(g[:, 3:]))[0])(m.frameshift_model)
    assert np.isfinite(grads.warp_omega_poly).all() and float(grads.warp_omega_poly[0]) != 0
    m = eqx.tree_at(lambda t: t.frameshift_model.warp_omega_poly, m, jnp.array([0.07]))
    m.save()
    loaded = P.PotentialModel.load(tmp_path, load_history=False)[0].frameshift_model
    assert np.allclose(loaded.warp_omega_poly, [0.07]) and loaded.warp_omega_r_ref == 12.0
    for bad in ({**FRAME, "warp_omega_degree": 1}, {**WARP, "warp_omega_poly": [0.1]}, {**WARP, "warp_omega_degree": 1, "warp_omega_poly": [0.1, 0.2]}):
        with pytest.raises(ValueError):
            P.FrameShift(**bad)


# ---- the tilt rate as a B-spline (`tilt_knots`) ----
TILT_KNOTS = (4.0, 7.0, 10.0, 14.0)              # the points of _points() lie between 4.2 and 13.6 kpc from the GC
N_BASIS = len(TILT_KNOTS) - 1 + 3
SPLINE_TILT = {**{k: v for k, v in TILT.items() if not k.startswith("tilt")}, "tilt_knots": TILT_KNOTS}


def test_spline_tilt_is_its_basis_and_holds_the_polynomial_one(tmp_path):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import pytest
    from scipy.interpolate import BSpline
    from deeppot import potential as P
    FrameShift = P.FrameShift
    q, p = _points()
    jq, jp = jnp.asarray(q), jnp.asarray(p)
    r = np.linalg.norm(q - np.array([R0, 0, 0]), axis=1)
    assert TILT_KNOTS[0] < r.min() and r.max() < TILT_KNOTS[-1]
    plain = {k: v for k, v in SPLINE_TILT.items() if k != "tilt_knots"}
    # zero coefficients: the frame without a tilt, with two more arrays and two more flags
    a, b = FrameShift(**plain), FrameShift(**SPLINE_TILT)
    assert b.tilt_x.shape == (N_BASIS,) and b.tilt_degree is None and b.tilt_knots == TILT_KNOTS
    assert len(jax.tree_util.tree_leaves(b)) == len(jax.tree_util.tree_leaves(a)) + 4
    for x, y in zip(a(jq, jp), b(jq, jp)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    # the values are scipy's spline on the clamped knots, constant outside them
    rng = np.random.default_rng(3)
    cx, cy = rng.normal(size=(2, N_BASIS))
    fs = FrameShift(**{**SPLINE_TILT, "tilt_x": cx.tolist(), "tilt_y": cy.tolist()})
    t = np.r_[[TILT_KNOTS[0]] * 3, TILT_KNOTS, [TILT_KNOTS[-1]] * 3]
    for c, got in zip((cx, cy), fs.tilt_of_r(r)):
        assert np.allclose(got, SCALE * BSpline(t, c, 3)(r), atol=2e-6)
    assert np.allclose(np.asarray(fs.tilt_of_r(np.array([1.0, 20.0]))), SCALE * np.array([[cx[0], cx[-1]], [cy[0], cy[-1]]]), atol=1e-6)
    # a quadratic is in a cubic spline's span: with its coefficients the spline frame is the polynomial one
    B = np.asarray(P.bspline_basis(np.linspace(TILT_KNOTS[0], TILT_KNOTS[-1], 400), TILT_KNOTS, 3)[0], dtype=np.float64)
    s = (np.linspace(TILT_KNOTS[0], TILT_KNOTS[-1], 400) - R0) / R_SCALE
    fit = [np.linalg.lstsq(B, sum(c * s**k for k, c in enumerate(C)), rcond=None)[0] for C in (TX, TY)]
    spline, poly = FrameShift(**{**SPLINE_TILT, "tilt_x": fit[0].tolist(), "tilt_y": fit[1].tolist()}), FrameShift(**TILT)
    for x, y in zip(spline(jq, jp), poly(jq, jp)):
        assert np.allclose(np.asarray(x), np.asarray(y), atol=2e-5)
    # equal coefficients are a rigid rotation about a tilted axis, the polynomial of degree 0
    rigid = FrameShift(**{**SPLINE_TILT, "tilt_x": [0.7] * N_BASIS, "tilt_y": [-1.3] * N_BASIS})
    for x, y in zip(rigid(jq, jp), FrameShift(**{**plain, "tilt_degree": 0, "tilt_x": [0.7], "tilt_y": [-1.3]})(jq, jp)):
        assert np.allclose(np.asarray(x), np.asarray(y), atol=1e-6)
    # the flow preserves volume, as the polynomial's does
    one = lambda k: (lambda qi, pi: fs(qi[None], pi[None])[k][0])
    div_u = jax.vmap(lambda qi, pi: jnp.trace(jax.jacfwd(one(0), argnums=0)(qi, pi)))(jq[:128], jp[:128])
    grad_u = jax.vmap(lambda qi, pi: jnp.abs(jax.jacfwd(one(0), argnums=0)(qi, pi)).max())(jq[:128], jp[:128])
    assert np.abs(np.asarray(div_u)).max() < 1e-4 * np.asarray(grad_u).max()
    # a coefficient acts only near its knots
    outer = cx.copy(); outer[-1] += 5.0
    inner = r < TILT_KNOTS[-2]
    moved = np.asarray(FrameShift(**{**SPLINE_TILT, "tilt_x": outer.tolist(), "tilt_y": cy.tolist()}).tilt_of_r(r)[0]) - np.asarray(fs.tilt_of_r(r)[0])
    assert np.all(moved[inner] == 0) and np.abs(moved[~inner]).max() > 1e-3
    # it trains, is logged and round-trips
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP),
                         frameshift_params={**SPLINE_TILT, "tilt_x": cx.tolist(), "tilt_y": cy.tolist()})
    hist = P.get_trainable_scalar_history(m)
    assert np.allclose([hist[f"tilt_x_{k + 1}"] for k in range(N_BASIS)], cx) and np.allclose([hist[f"tilt_y_{k + 1}"] for k in range(N_BASIS)], cy)
    spec = P.build_trainable_filter(m).frameshift_model
    assert spec.tilt_x is True and spec.tilt_y is True
    g = rng.normal(size=(len(q), 6)).astype("f4")
    loss = lambda fm: P.get_phi_loss(m.phi_model, fm, None, jq, jp, jnp.asarray(g[:, :3]), jnp.asarray(g[:, 3:]))[0]
    grads = eqx.filter_grad(loss)(m.frameshift_model)
    for c in (grads.tilt_x, grads.tilt_y):
        assert np.all(np.isfinite(c)) and np.all(np.asarray(c) != 0)
    m.save()
    loaded = P.PotentialModel.load(tmp_path, load_history=False)[0].frameshift_model
    assert loaded.tilt_knots == TILT_KNOTS and np.allclose(loaded.tilt_x, cx) and np.allclose(loaded.tilt_y, cy)
    for x, y in zip(loaded(jq, jp), fs(jq, jp)):
        assert np.allclose(np.asarray(x), np.asarray(y), atol=1e-6)
    for bad in ({"tilt_degree": 1}, {"tilt_x": [0.1]}, {"tilt_knots": (4.0,)}, {"tilt_knots": (7.0, 4.0)}, {"tilt_spline_degree": 0}):
        with pytest.raises(ValueError):
            FrameShift(**{**SPLINE_TILT, **bad})
