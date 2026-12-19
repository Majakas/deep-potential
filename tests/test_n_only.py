"""The n-only fit: the force given per sample in place of Phi, only ln n trained. CPU, seconds."""
import h5py
import numpy as np
import pytest

MLP = {"type": "MLP", "width": 16, "depth": 2}
FRAME = {"omega": -0.4, "omega_trainable": False, "r0": 8.277, "v0_x": -0.1, "v0_y": -2.5, "v0_z": -0.1}


def _model(tmp_path, seed=0):
    import jax
    from deeppot import potential as P
    return P.PotentialModel(jax.random.key(seed), str(tmp_path), phi_params={**MLP, "scale": [1.0] * 3},
                            frameshift_params=FRAME, selection_function_params={**MLP, "scale": [1.0] * 3})


def _toy(n=4096, seed=0):
    """Gradients that a known ln n = -|q|^2 / 2, a given force and the frame satisfy exactly."""
    import jax.numpy as jnp
    from deeppot import potential as P
    rng = np.random.default_rng(seed)
    q, p = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)) + np.array([0.0, -2.0, 0.0])
    a, gp = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    u, w = (np.asarray(x) for x in P.FrameShift(**FRAME)(jnp.asarray(q, dtype=jnp.float32), jnp.asarray(p, dtype=jnp.float32)))
    c = p - u
    # R = c . (gq + dln n/dq) + (a - w) . gp = 0 with dln n/dq = -q.
    gq = q - c * (np.sum((a - w) * gp, axis=1) / np.sum(c * c, axis=1))[:, None]
    f32 = lambda x: x.astype(np.float32)
    return {"eta": f32(np.concatenate([q, p], axis=1)), "dlnp_deta": f32(np.concatenate([gq, gp], axis=1)),
            "force": f32(a)}


def test_cbe_residual_with_the_force_ignores_phi(tmp_path):
    import equinox as eqx
    import jax
    from deeppot import potential as P
    m0 = _model(tmp_path, 0)
    d = _toy(256)
    q, p, gq, gp = d["eta"][:, :3], d["eta"][:, 3:], d["dlnp_deta"][:, :3], d["dlnp_deta"][:, 3:]
    # The force of m0's own Phi gives m0's ordinary residual.
    dphi, _ = jax.vmap(P.calc_phi_derivatives, in_axes=(None, 0))(m0.phi_model, q)
    assert np.allclose(P.cbe_residual(m0, q, p, gq, gp, 100, force=-np.asarray(dphi)),
                       P.cbe_residual(m0, q, p, gq, gp, 100), atol=1e-5)
    # A given force makes Phi irrelevant: two models that differ only there agree.
    m1 = eqx.tree_at(lambda m: m.phi_model, m0, _model(tmp_path, 1).phi_model)
    assert np.allclose(P.cbe_residual(m0, q, p, gq, gp, 100, force=d["force"]),
                       P.cbe_residual(m1, q, p, gq, gp, 100, force=d["force"]), atol=1e-6)


def test_n_only_fit_trains_ln_n_alone_and_removes_the_residual(tmp_path):
    import equinox as eqx
    import jax
    from deeppot import fit_all, potential as P
    d = _toy()
    phi_opts = dict(MLP)
    opts = dict(seed=3, loss_opts={"alpha": 1.0, "lambda_": 1.0, "lambda_selection_function": 0.0,
                                   "l2_potential": 0.1, "l2_selection_function": 0.0},
                potential_nn_opts=phi_opts, selection_function_opts=dict(MLP),
                lr_opts={"type": "CosineAnnealing", "init": 0.01, "lr_factor": 1e-3, "num_cycles": 1,
                         "decay_factor": 0.5, "warmup_epochs": 2},
                n_epochs_noselfn=50, n_epochs_selfn=200, batch_size=512, validation_frac=0.25,
                frameshift_opts=dict(FRAME))
    before = float(np.mean(np.abs(P.cbe_residual(_model(tmp_path), d["eta"][:, :3], d["eta"][:, 3:],
                                                 d["dlnp_deta"][:, :3], d["dlnp_deta"][:, 3:], force=d["force"]))))
    model, history = fit_all.train_potential(dict(d), str(tmp_path / "fit"), **opts, ignore_nobs=True)
    # Only the n_epochs_selfn phase ran, and Phi is the network it was built as.
    assert len(history["val"]) == 200 and model.metadata["force_given"]
    key, sub = jax.random.split(jax.random.key(3))
    ref = P.PotentialModel(sub, "unused", phi_params=phi_opts, frameshift_params=FRAME,
                           selection_function_params={**MLP, "scale": phi_opts["scale"]})
    for a, b in zip(jax.tree_util.tree_leaves(eqx.filter(model.phi_model, eqx.is_array)),
                    jax.tree_util.tree_leaves(eqx.filter(ref.phi_model, eqx.is_array))):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert float(model.frameshift_model.omega) == pytest.approx(-0.4)
    after = float(np.mean(np.abs(P.cbe_residual(model, d["eta"][:, :3], d["eta"][:, 3:], d["dlnp_deta"][:, :3],
                                                d["dlnp_deta"][:, 3:], force=d["force"]))))
    assert after < 0.1 * before, (before, after)


def test_potential_timeout_projects_from_the_epochs_after_the_compile(tmp_path, capsys):
    # A tiny limit stops the fit once two epochs after the compile give a rate; an ample one
    # lets it finish. The compile-inclusive rate stopped 9 of 72 ResNet trials at 64k.
    from deeppot import fit_all
    opts = dict(seed=0, loss_opts={"alpha": 1.0, "lambda_": 1.0, "lambda_selection_function": 0.0,
                                   "l2_potential": 0.1, "l2_selection_function": 0.0},
                potential_nn_opts=dict(MLP), selection_function_opts=dict(MLP),
                lr_opts={"type": "CosineAnnealing", "init": 0.01, "lr_factor": 1e-3, "num_cycles": 1,
                         "decay_factor": 0.5, "warmup_epochs": 1},
                n_epochs_noselfn=0, n_epochs_selfn=20, batch_size=512, validation_frac=0.25,
                frameshift_opts=dict(FRAME), ignore_nobs=True)
    _, history = fit_all.train_potential(_toy(1024), str(tmp_path / "short"), **opts, timeout_hours=1e-9)
    assert history is None and "projected" in capsys.readouterr().out
    _, history = fit_all.train_potential(_toy(1024), str(tmp_path / "ample"), **opts, timeout_hours=1.0)
    assert len(history["val"]) == 20


def test_a_phase_stopped_by_the_timeout_ends_the_fit_and_the_budget_is_shared(tmp_path, monkeypatch):
    # A timed-out first phase used to be followed by the second, whose history replaced the stop,
    # so a shortened fit could be scored. Now the fit returns no history, and each phase gets
    # only what the earlier ones left of the one budget.
    from deeppot import fit_all
    calls = []

    def phase(*a, timeout_hours=None, **kw):
        calls.append(timeout_hours)
        return a[1], (None if len(calls) == 1 else {"val": [0.0]})

    monkeypatch.setattr(fit_all.potential, "train_potential", phase)
    opts = dict(seed=0, loss_opts={"alpha": 1.0, "lambda_": 1.0, "lambda_selection_function": 0.0,
                                   "l2_potential": 0.1, "l2_selection_function": 0.0},
                potential_nn_opts=dict(MLP), selection_function_opts=dict(MLP),
                lr_opts={"type": "CosineAnnealing", "init": 0.01, "lr_factor": 1e-3, "num_cycles": 1,
                         "decay_factor": 0.5, "warmup_epochs": 1},
                n_epochs_noselfn=10, n_epochs_selfn=10, batch_size=512, validation_frac=0.25,
                frameshift_opts=dict(FRAME), ignore_nobs=True)
    d = _toy(1024)
    d.pop("force")
    _, history = fit_all.train_potential(dict(d), str(tmp_path / "a"), **opts, timeout_hours=1.5)
    assert history is None and len(calls) == 1 and calls[0] == pytest.approx(1.5, abs=1e-3)
    calls.append("second fit")          # both phases finish: the second gets what the first left
    _, history = fit_all.train_potential(dict(d), str(tmp_path / "b"), **opts, timeout_hours=1.5)
    assert history is not None and len(calls) == 4 and 0 < calls[3] <= calls[2] <= 1.5


def test_read_force_checks_the_rows(tmp_path):
    from deeppot import fit_all
    d = _toy(100)
    with h5py.File(tmp_path / "f.h5", "w") as f:
        f["q"], f["acc"] = d["eta"][:, :3], d["force"].astype(np.float64)
    assert np.array_equal(fit_all.read_force(tmp_path / "f.h5", d["eta"]), d["force"])
    with pytest.raises(ValueError, match="row for row"):
        fit_all.read_force(tmp_path / "f.h5", d["eta"][::-1])
