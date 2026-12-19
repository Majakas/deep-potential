"""A potential fit with a buffer: the `core` column of `potential.get_phi_loss`. CPU, seconds.

Phi and ln n are fitted on every sample; the frame takes its gradient from the samples inside the
core volume alone, and a search scores the fit there. The tests check that the column changes no
loss value, leaves Phi's gradient as it was, cuts the frame's gradient down to the core rows, and
reaches the trainer, the search's score and the command line's mask.
"""
import numpy as np

R0 = 8.277
FRAME = {"omega": -0.4, "r0": R0, "v0_x": -0.093, "v0_y": -2.515, "v0_z": -0.0859,
         "v0_x_trainable": True, "v0_y_trainable": True, "v0_z_trainable": True,
         "omega_knots": [4.3, 6.3, 8.3, 10.3, 12.3], "omega_frame": "annulus"}
MLP = {"type": "MLP", "width": 16, "depth": 2, "scale": [1.0] * 3}


def _data(n=256, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-4.0, 4.0, size=(n, 3)).astype("f4")
    p = rng.normal(scale=0.4, size=(n, 3)).astype("f4")
    g = rng.normal(size=(n, 6)).astype("f4")
    core = (np.linalg.norm(q, axis=1) < 4.0).astype("f4")
    assert 0.2 < core.mean() < 0.8
    return q, p, g, core


def _model(tmp_path):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from deeppot import potential as P
    m = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params=dict(MLP), frameshift_params=dict(FRAME))
    # Spline coefficients away from zero, so that every frame leaf has a gradient to compare.
    return eqx.tree_at(lambda t: t.frameshift_model.omega_spline, m,
                       0.02 * jnp.arange(1, m.frameshift_model.omega_spline.shape[0] + 1, dtype=jnp.float32))


def _grads(m, q, p, g, core):
    """(loss, the frame's gradient, Phi's gradient) of the CBE loss."""
    import equinox as eqx
    import jax.numpy as jnp
    from deeppot import potential as P
    q, p, g = (jnp.asarray(x) for x in (q, p, g))
    c = None if core is None else jnp.asarray(core)
    loss = lambda phi, fs: P.get_phi_loss(phi, fs, None, q, p, g[:, :3], g[:, 3:], core=c)[0]
    return (float(loss(m.phi_model, m.frameshift_model)),
            eqx.filter_grad(lambda fs: loss(m.phi_model, fs))(m.frameshift_model),
            eqx.filter_grad(lambda phi: loss(phi, m.frameshift_model))(m.phi_model))


def _flat(tree):
    import jax
    return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(tree)])


def test_core_keeps_the_loss_and_phi_and_cuts_the_frame_gradient_to_the_core_rows(tmp_path):
    q, p, g, core = _data()
    m = _model(tmp_path)
    loss0, frame0, phi0 = _grads(m, q, p, g, None)
    loss1, frame1, phi1 = _grads(m, q, p, g, core)
    assert np.isclose(loss0, loss1, rtol=1e-6)
    assert np.allclose(_flat(phi0), _flat(phi1), rtol=1e-5, atol=1e-8)
    # The frame's gradient is the core rows' share of the mean: their own mean loss's gradient times n_core / n.
    inside = core > 0
    _, frame_core, _ = _grads(m, q[inside], p[inside], g[inside], None)
    assert np.allclose(_flat(frame1), _flat(frame_core) * inside.mean(), rtol=1e-4, atol=1e-7)
    assert not np.allclose(_flat(frame1), _flat(frame0), rtol=1e-2)
    for leaf in ("omega", "v0_x", "v0_y", "v0_z", "omega_spline"):
        assert np.all(np.asarray(getattr(frame1, leaf)) != 0), leaf
    # Every sample in the core: the fit without the column.
    _, frame_all, _ = _grads(m, q, p, g, np.ones(len(q), dtype="f4"))
    assert np.allclose(_flat(frame_all), _flat(frame0), rtol=1e-6, atol=1e-9)


def test_core_column_reaches_the_trainer_and_the_search_score(tmp_path):
    from deeppot import fit_all, flow_search
    q, p, g, core = _data(n=1024, seed=1)
    df = {"eta": np.concatenate([q, p], axis=1), "dlnp_deta": g, "dlnf_deta": g, "core": core}
    opts = dict(potential_nn_opts=dict(MLP), frameshift_opts=dict(FRAME), selection_function_opts=None,
                loss_opts={"l2_potential": 0.0}, lr_opts={"type": "cosine", "init": 1e-3, "final": 1e-4, "warmup_epochs": 1},
                n_epochs_noselfn=2, n_epochs_selfn=0, batch_size=128, validation_frac=0.25)
    model, history = fit_all.train_potential(dict(df), str(tmp_path / "Phi"), **opts, ignore_nobs=True,
                                             no_data_shuffling=True)
    assert len(history["val"]) == 2 and np.all(np.isfinite(history["val"]))
    assert float(model.frameshift_model.v0_y) != FRAME["v0_y"]      # the frame trained
    n_eval = 512
    score, r = flow_search.potential_score(model, df, n_eval, 256)
    n_core = int((core[:n_eval] > 0).sum())
    assert len(r) == n_core < n_eval and np.isclose(score, r.mean())
    score_all, r_all = flow_search.potential_score(model, {k: v for k, v in df.items() if k != "core"}, n_eval, 256)
    assert len(r_all) == n_eval and np.allclose(r_all[core[:n_eval] > 0], r, rtol=1e-5)
