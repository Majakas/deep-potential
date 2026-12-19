"""The n_obs prior on ln n in the conditional fit, and its phase 0. CPU, seconds."""
import numpy as np
import pytest

MLP = {"type": "MLP", "width": 16, "depth": 2}
FRAME = {"omega": -0.4, "omega_trainable": True, "r0": 8.277, "v0_x": -0.1, "v0_y": -2.5, "v0_z": -0.1}
LR = {"type": "CosineAnnealing", "init": 0.01, "lr_factor": 1e-3, "num_cycles": 1, "decay_factor": 0.5,
      "warmup_epochs": 2}
LOSS = {"alpha": 1.0, "lambda_": 1.0, "lambda_selection_function": 0.0, "l2_potential": 0.1,
        "l2_selection_function": 0.0}


def _model(tmp_path, seed=0):
    import jax
    from deeppot import potential as P
    return P.PotentialModel(jax.random.key(seed), str(tmp_path), phi_params={**MLP, "scale": [1.0] * 3},
                            frameshift_params=FRAME, selection_function_params={**MLP, "scale": [1.0] * 3})


def _toy(n=4096, seed=0):
    """Random CBE gradients, and n_obs = exp(-|q|^2 / 2) with its gradient -q."""
    rng = np.random.default_rng(seed)
    q, p = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)) + np.array([0.0, -2.0, 0.0])
    f32 = lambda x: x.astype(np.float32)
    return {"eta": f32(np.concatenate([q, p], axis=1)), "dlnp_deta": f32(rng.normal(size=(n, 6))),
            "dlnn_obs_dq": f32(-q), "lnn_obs": f32(-0.5 * np.sum(q**2, axis=1)),
            "S_lo": f32(rng.choice([0.0, 0.5, 0.8, 0.95], size=n))}


def _loss(m, d, w=None, **kw):
    import jax.numpy as jnp
    from deeppot import potential as P
    q, p = jnp.asarray(d["eta"][:, :3]), jnp.asarray(d["eta"][:, 3:])
    nobs = None if w is None else (jnp.asarray(d["dlnn_obs_dq"]), jnp.asarray(d["lnn_obs"]), jnp.asarray(w))
    loss, _ = P.get_phi_loss(m.phi_model, m.frameshift_model, m.log_selection_function_model, q, p,
                             jnp.asarray(d["dlnp_deta"][:, :3]), jnp.asarray(d["dlnp_deta"][:, 3:]),
                             **{**LOSS, **kw}, nobs=nobs)
    return float(loss)


def _dlnn_model(m, q):
    import jax
    from deeppot import potential as P
    _, dlnselfn = jax.vmap(P.calc_selfn_derivatives, in_axes=(None, 0))(m.log_selection_function_model, q)
    return -np.asarray(dlnselfn)


def test_zero_lambda_is_the_old_loss(tmp_path):
    m, d = _model(tmp_path), _toy(256)
    w = np.ones(256, dtype=np.float32)
    assert _loss(m, d, w) == _loss(m, d)
    assert _loss(m, d, w, lambda_nobs_grad=0.0, lambda_nobs_value=0.0, cbe_weight=1.0) == _loss(m, d)


@pytest.mark.parametrize("directions", ["all", "z", "helio_r", "helio_tan"])
def test_gradient_prior_is_lambda_w_projected_square(tmp_path, directions):
    m, d = _model(tmp_path), _toy(256)
    rng = np.random.default_rng(1)
    d["dlnn_obs_dq"] = rng.normal(size=(256, 3)).astype(np.float32)     # every direction O(1)
    q = d["eta"][:, :3]
    w = rng.uniform(size=256).astype(np.float32)
    g = _dlnn_model(m, q) - d["dlnn_obs_dq"]
    qhat = q / np.linalg.norm(q, axis=1, keepdims=True)
    r2 = np.sum(g * qhat, axis=1)**2
    proj = {"all": np.sum(g**2, axis=1), "z": g[:, 2]**2, "helio_r": r2, "helio_tan": np.sum(g**2, axis=1) - r2}
    lam = 0.3
    got = _loss(m, d, w, lambda_nobs_grad=lam, nobs_prior_directions=directions) - _loss(m, d, w)
    assert got == pytest.approx(lam * np.mean(w * proj[directions]), rel=1e-4)
    # Without the weights every sample counts once.
    got = _loss(m, d, w, lambda_nobs_grad=lam, nobs_prior_directions=directions, nobs_use_weights=False) - _loss(m, d)
    assert got == pytest.approx(lam * np.mean(proj[directions]), rel=1e-4)


def test_value_prior_ignores_the_normalisation_of_n_obs(tmp_path):
    m, d = _model(tmp_path), _toy(256)
    w = np.random.default_rng(1).uniform(size=256).astype(np.float32)
    base = _loss(m, d, w, lambda_nobs_value=2.0)
    shifted = dict(d, lnn_obs=d["lnn_obs"] + np.float32(3.0))
    assert _loss(m, shifted, w, lambda_nobs_value=2.0) == pytest.approx(base, rel=1e-5)
    noisy = dict(d, lnn_obs=d["lnn_obs"] + np.random.default_rng(2).normal(size=256).astype(np.float32))
    assert _loss(m, noisy, w, lambda_nobs_value=2.0) > base + 0.5


def test_weight_from_the_completeness_bound():
    from deeppot import fit_all
    d = {"S_lo": np.array([0.0, 0.1, 0.5, 0.8, 0.95, 1.0], dtype=np.float32),
         "dlnn_obs_scatter": np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)}
    assert np.allclose(fit_all.nobs_weight(d), [0, 0, 0, 2 / 3, 1, 1])
    assert np.allclose(fit_all.nobs_weight(d, scatter=1.0), [0, 0, 0, 1 / 3, 0.5, 1])


def test_phase0_fits_ln_n_alone_to_the_n_obs_gradients(tmp_path):
    import equinox as eqx
    import jax
    from deeppot import fit_all, potential as P
    d = _toy()
    phi_opts = dict(MLP)
    model, history = fit_all.train_potential(
        dict(d), str(tmp_path / "fit"), seed=3, loss_opts=dict(LOSS), potential_nn_opts=phi_opts,
        selection_function_opts=dict(MLP), lr_opts=dict(LR), n_epochs_noselfn=0, n_epochs_selfn=0,
        n_epochs_nobs_init=200, batch_size=512, validation_frac=0.25, frameshift_opts=dict(FRAME),
        ignore_nobs=True)
    assert len(history["val"]) == 200 and model.metadata["n_epochs_nobs_init"] == 200
    # Phi and the frame, although trainable, are as they were built.
    _, sub = jax.random.split(jax.random.key(3))
    ref = P.PotentialModel(sub, "unused", phi_params=phi_opts, frameshift_params=FRAME,
                           selection_function_params={**MLP, "scale": phi_opts["scale"]})
    for a, b in zip(jax.tree_util.tree_leaves(eqx.filter(model.phi_model, eqx.is_array)),
                    jax.tree_util.tree_leaves(eqx.filter(ref.phi_model, eqx.is_array))):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert float(model.frameshift_model.omega) == pytest.approx(-0.4)
    # ln n has the gradient of ln n_obs where the samples are.
    q = d["eta"][:1024, :3]
    err = np.linalg.norm(_dlnn_model(model, q) + q, axis=1)
    assert np.median(err) < 0.1 * np.median(np.linalg.norm(q, axis=1)), np.median(err)


def test_prior_needs_the_columns_and_a_conditional_fit(tmp_path):
    from deeppot import fit_all
    d = _toy(1024)
    opts = dict(loss_opts={**LOSS, "lambda_nobs_grad": 1.0}, potential_nn_opts=dict(MLP),
                selection_function_opts=dict(MLP), lr_opts=dict(LR), n_epochs_noselfn=1, n_epochs_selfn=1,
                batch_size=512, frameshift_opts=dict(FRAME))
    no_cols = {k: v for k, v in d.items() if k not in ("dlnn_obs_dq", "lnn_obs")}
    with pytest.raises(ValueError, match="dlnn_obs_dq"):
        fit_all.train_potential(no_cols, str(tmp_path / "a"), **opts, ignore_nobs=True)
    with pytest.raises(ValueError, match="conditional"):
        fit_all.train_potential(dict(d), str(tmp_path / "b"), **opts, ignore_nobs=False)
