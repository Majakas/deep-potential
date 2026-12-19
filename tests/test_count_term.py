"""The count term on ln n: the likelihood of star positions in a mask of constant completeness. CPU, seconds."""
import numpy as np
import pytest

MLP = {"type": "MLP", "width": 32, "depth": 2}
FRAME = {"omega": -0.4, "omega_trainable": True, "r0": 8.277, "v0_x": -0.1, "v0_y": -2.5, "v0_z": -0.1}
LR = {"type": "CosineAnnealing", "init": 0.01, "lr_factor": 1e-3, "num_cycles": 1, "decay_factor": 0.5,
      "warmup_epochs": 2}
LOSS = {"alpha": 1.0, "lambda_": 1.0, "lambda_selection_function": 0.0, "l2_potential": 0.1,
        "l2_selection_function": 0.0}
R_MASK = 2.0


def _stars(n, rng, r_max=R_MASK):
    """Draws of N(0, I) inside the ball r < r_max: ln n = -|q|^2 / 2 there, d ln n/dq = -q."""
    out = np.empty((0, 3))
    while len(out) < n:
        x = rng.normal(size=(2 * n, 3))
        out = np.concatenate([out, x[np.linalg.norm(x, axis=1) < r_max]])
    return out[:n].astype("f4")


def _uniform(n, rng, r_max=R_MASK):
    x = rng.uniform(-r_max, r_max, size=(3 * n, 3))
    return x[np.linalg.norm(x, axis=1) < r_max][:n].astype("f4")


def _arrays(xq, xu, w=None, tq=None, tu=None, sq=None, su=None, m=1, mu=1):
    """count_nll's arrays for one batch: the points regrouped into rows of m and mu slots."""
    import jax.numpy as jnp
    rows = lambda a, k: None if a is None else jnp.asarray(a.reshape(-1, k, a.shape[-1]))
    w = np.ones(len(xq), "f4") if w is None else w
    return (rows(xq, m), jnp.asarray(w.reshape(-1, m)), rows(tq, m), rows(sq, m),
            rows(xu, mu), rows(tu, mu), rows(su, mu))


def _nll(fn, arrays, k=0, seed=0):
    import jax
    from deeppot import potential as P
    return float(P.count_nll(fn, arrays, jax.random.key(seed), kernel_samples=k))


def _gauss(s, c=0.0):
    """ln selfn = -ln n for n = exp(c - |q|^2 / (2 s^2))."""
    import jax.numpy as jnp
    return lambda q: -(c - jnp.sum(q**2) / (2 * s**2))


def test_unbinned_is_the_formula_and_blind_to_the_normalisation():
    rng = np.random.default_rng(0)
    xq, xu = _stars(512, rng), _uniform(1024, rng)
    w = rng.choice([0.0, 1.0], size=512).astype("f4")
    lnn = lambda x: -0.5 * np.sum(x.astype("f8")**2, axis=1)
    want = -np.sum(w * lnn(xq)) / w.sum() + np.log(np.mean(np.exp(lnn(xu))))
    a = _arrays(xq, xu, w, m=4, mu=8)
    assert _nll(_gauss(1.0), a) == pytest.approx(want, rel=1e-5)
    assert _nll(_gauss(1.0, c=5.0), a) == pytest.approx(want, rel=1e-5)
    # A uniform n scores 0: the term is relative to a uniform density in the mask.
    import jax.numpy as jnp
    assert _nll(lambda q: jnp.zeros(()), a) == pytest.approx(0.0, abs=1e-6)


def test_unbinned_is_least_at_the_true_density():
    rng = np.random.default_rng(1)
    a = _arrays(_stars(40000, rng), _uniform(80000, rng))
    scales = np.array([0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25])
    nll = [_nll(_gauss(s), a) for s in scales]
    assert scales[int(np.argmin(nll))] == pytest.approx(1.0, abs=0.06), nll
    assert _nll(_gauss(1.0), a) < -0.05      # the stars are more concentrated than uniform


def test_kernel_sees_only_the_smoothed_density():
    """For ln n linear in q, a Gaussian kernel of constant width multiplies n by a constant, which
    the term cannot see; and a kernel of vanishing width is the unbinned term."""
    import jax.numpy as jnp
    rng = np.random.default_rng(2)
    xq, xu = _stars(256, rng), _uniform(512, rng)
    g = jnp.array([0.7, -0.3, 1.2])
    linear = lambda q: -jnp.dot(g, q)
    for sigma, k in ((0.3, 4096), (1e-4, 16)):
        sq, su = np.full_like(xq, sigma), np.full_like(xu, sigma)
        a = _arrays(xq, xu, sq=sq, su=su)
        assert _nll(linear, a, k=k) == pytest.approx(_nll(linear, a), abs=5e-3)
    # Structure much finer than the kernel is invisible to it, not to the unbinned term.
    wiggle = lambda q: -(-0.5 * jnp.sum(q**2) + 0.5 * jnp.sin(40.0 * q[2]))
    a = _arrays(xq, xu, sq=np.full_like(xq, 0.5), su=np.full_like(xu, 0.5))
    assert abs(_nll(wiggle, a, k=512) - _nll(_gauss(1.0), a, k=512)) < 0.02
    assert abs(_nll(wiggle, a) - _nll(_gauss(1.0), a)) > 0.02


def test_theta_is_passed_point_by_point():
    import jax.numpy as jnp
    rng = np.random.default_rng(3)
    xq, xu = _stars(256, rng), _uniform(512, rng)
    tq, tu = rng.normal(size=(256, 1)).astype("f4"), rng.normal(size=(512, 1)).astype("f4")
    fn = lambda q, t: -(t[0] * q[2] - 0.5 * jnp.sum(q**2))
    lnn = lambda x, t: t[:, 0] * x[:, 2] - 0.5 * np.sum(x**2, axis=1)
    want = -np.mean(lnn(xq, tq)) + np.log(np.mean(np.exp(lnn(xu, tu))))
    assert _nll(fn, _arrays(xq, xu, tq=tq, tu=tu, m=2, mu=4)) == pytest.approx(want, rel=1e-4)


def _toy(n_rows, rng, m=2, mu=2):
    """Random CBE gradients and count columns: m star slots (stars from N(0, I) in r < 2) and
    mu uniform points per row."""
    q, p = rng.normal(size=(n_rows, 3)), rng.normal(size=(n_rows, 3)) + np.array([0.0, -2.0, 0.0])
    f32 = lambda x: np.asarray(x, dtype="f4")
    return {"eta": f32(np.concatenate([q, p], axis=1)), "dlnp_deta": f32(rng.normal(size=(n_rows, 6))),
            "count_q": _stars(n_rows * m, rng).reshape(n_rows, m, 3),
            "count_u": _uniform(n_rows * mu, rng).reshape(n_rows, mu, 3)}


def test_zero_lambda_is_the_old_loss(tmp_path):
    import jax
    import jax.numpy as jnp
    from deeppot import potential as P
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params={**MLP, "scale": [1.0] * 3},
                         frameshift_params=FRAME, selection_function_params={**MLP, "scale": [1.0] * 3})
    d = _toy(256, np.random.default_rng(4))
    q, p, g = (jnp.asarray(d["eta"][:, :3]), jnp.asarray(d["eta"][:, 3:]), jnp.asarray(d["dlnp_deta"]))
    counts = (P._count_columns(d), jax.random.key(1))
    args = (m.phi_model, m.frameshift_model, m.log_selection_function_model, q, p, g[:, :3], g[:, 3:])
    base = P.get_phi_loss(*args, **LOSS)
    assert P.get_phi_loss(*args, **LOSS, counts=counts) == base
    loss, noreg = P.get_phi_loss(*args, **LOSS, lambda_counts=0.5, counts=counts)
    assert float(noreg) == float(base[1])     # the count term is not in loss_noreg
    want = float(base[0]) + 0.5 * float(P.count_nll(m.log_selection_function_model, *counts))
    assert float(loss) == pytest.approx(want, rel=1e-5)


def test_counts_alone_fit_ln_n_to_the_stars(tmp_path):
    from deeppot import fit_all
    rng = np.random.default_rng(5)
    d = _toy(8192, rng)
    model, history = fit_all.train_potential(
        d, str(tmp_path / "fit"), seed=0, loss_opts={**LOSS, "cbe_weight": 0.0, "lambda_counts": 1.0},
        potential_nn_opts=dict(MLP), selection_function_opts=dict(MLP), lr_opts=dict(LR),
        n_epochs_noselfn=0, n_epochs_selfn=60, batch_size=512, validation_frac=0.25,
        frameshift_opts=dict(FRAME), ignore_nobs=True)
    assert len(history["train_counts"]) == len(history["val_counts"]) == 60
    assert history["val_counts"][-1] < history["val_counts"][0] - 0.1
    import jax
    from deeppot import potential as P
    q = _stars(2048, rng, r_max=1.5)
    _, dlnselfn = jax.vmap(P.calc_selfn_derivatives, in_axes=(None, 0))(model.log_selection_function_model, q)
    err = np.linalg.norm(-np.asarray(dlnselfn) + q, axis=1)
    assert np.median(err) < 0.25 * np.median(np.linalg.norm(q, axis=1)), np.median(err)


def test_count_term_needs_its_columns_theta_and_a_conditional_fit(tmp_path):
    from deeppot import fit_all
    rng = np.random.default_rng(6)
    d = _toy(1024, rng)
    opts = dict(loss_opts={**LOSS, "lambda_counts": 1.0}, potential_nn_opts=dict(MLP),
                selection_function_opts=dict(MLP), lr_opts=dict(LR), n_epochs_noselfn=0, n_epochs_selfn=1,
                batch_size=256, frameshift_opts=dict(FRAME))
    with pytest.raises(ValueError, match="count_q"):
        fit_all.train_potential({k: v for k, v in d.items() if k != "count_q"}, str(tmp_path / "a"), **opts,
                                ignore_nobs=True)
    with pytest.raises(ValueError, match="conditional"):
        fit_all.train_potential(dict(d), str(tmp_path / "b"), **opts, ignore_nobs=False)
    # An ln n(x, θ) network needs the stars' and uniform points' θ.
    th = dict(d, theta=rng.normal(size=(1024, 1)).astype("f4"))
    with pytest.raises(ValueError, match="count_q_theta"):
        fit_all.train_potential(th, str(tmp_path / "c"), **opts, ignore_nobs=True, theta_names=["feh"])
