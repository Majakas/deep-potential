"""The velocity frame of the conditional flow (`df.velocity_frame`). Tiny models, CPU, seconds.

With a frame the velocity flow models p_u(u | x) for u = (v_R, L, v_z), and the model turns it
back into p(v | x) = p_u(u(x, v) | x) |det du/dv|. Everything downstream (gradients, sampling,
the fits) sees only (x, v), so these tests check that the change of variables is exact and
that training, saving, loading and stitching carry the frame.
"""
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from deeppot import fit_all
from deeppot import flow_matching_conditional
from deeppot import flow_ot_flow_matching_conditional as foc

FRAME = {"type": "galactocentric_L", "r0": 8.277, "v0": [-0.093, -2.515, -0.0859]}
SPATIAL = {"type": "FourierTimeResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4}
VELOCITY = {"type": "FourierTimeResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4}


def stars(n, seed=0):
    """Heliocentric positions within ~2 kpc and velocities of a rotating disk, in data units."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 3)) * [1, 1, 0.3]
    P = x[:, :2] - [FRAME["r0"], 0]
    R = np.hypot(P[:, 0], P[:, 1])
    e_phi = np.stack([P[:, 1], -P[:, 0]], 1) / R[:, None]
    V = 2.2 * e_phi + rng.normal(0, 0.3, (n, 2))
    v = np.concatenate([V, rng.normal(0, 0.2, (n, 1))], 1) + FRAME["v0"]
    return np.concatenate([x, v], 1)


def model(frame=FRAME, model_dir="", seed=0):
    eta = foc.to_velocity_frame(frame, stars(2000))
    return foc.ConditionalPhaseSpaceFlow(jax.random.key(seed), jnp.asarray(eta.mean(0)), jnp.asarray(eta.std(0)),
                                         dict(SPATIAL), dict(VELOCITY), model_dir=str(model_dir),
                                         velocity_frame=frame)


def test_frame_round_trip_and_angular_momentum():
    eta = stars(500)
    x, v = eta[:, :3], eta[:, 3:]
    u, log_det = foc.frame_velocity(FRAME, x, v)
    assert np.allclose(foc.frame_velocity_inverse(FRAME, x, u), v, atol=1e-12)
    # L = R v_phi > 0 for the disk's rotation, ~ 8.3 kpc x 2.2.
    assert np.all(u[:, 1] > 0) and 15 < np.median(u[:, 1]) < 21
    R = np.hypot(x[:, 0] - FRAME["r0"], x[:, 1])
    assert np.allclose(log_det, np.log(R))
    # The same in jax, as the model evaluates it.
    uj, _ = foc.frame_velocity(FRAME, jnp.asarray(x, jnp.float32), jnp.asarray(v, jnp.float32))
    assert isinstance(uj, jax.Array) and np.allclose(uj, u, rtol=1e-5, atol=1e-5)


def test_log_det_is_the_jacobian_of_the_map():
    eta = jnp.asarray(stars(20), jnp.float32)
    x, v = eta[:, :3], eta[:, 3:]
    J = jax.vmap(lambda xi, vi: jax.jacfwd(lambda vv: foc.frame_velocity(FRAME, xi, vv)[0])(vi))(x, v)
    assert np.allclose(jnp.log(jnp.abs(jnp.linalg.det(J))), foc.frame_velocity(FRAME, x, v)[1], atol=1e-4)


def test_log_prob_is_the_change_of_variables():
    m = model()
    eta = jnp.asarray(stars(64, seed=1), jnp.float32)
    x, v = eta[:, :3], eta[:, 3:]
    u, _ = foc.frame_velocity(FRAME, x, v)
    J = jax.vmap(lambda xi, vi: jax.jacfwd(lambda vv: foc.frame_velocity(FRAME, xi, vv)[0])(vi))(x, v)
    log_det = jnp.log(jnp.abs(jnp.linalg.det(J)))
    want = m.conditional_velocity_flow.log_prob(u, condition=x) + log_det
    assert np.allclose(m.log_prob_velocity_given_position(eta), want, rtol=1e-5, atol=1e-4)
    assert np.allclose(m.log_prob(eta), m.log_prob_position(x) + want, rtol=1e-5, atol=1e-4)
    # The gradients the potential fit reads come through the frame by autodiff and are finite.
    g = jax.vmap(jax.grad(lambda e: m.log_prob_velocity_given_position(e)))(eta)
    assert g.shape == eta.shape and np.all(np.isfinite(g))


def test_samples_are_the_flows_u_mapped_back():
    m = model()
    x = jnp.asarray(stars(128, seed=2)[:, :3], jnp.float32)
    key = jax.random.key(5)
    v = m.sample_velocity_given_position(key, x)
    u = m.conditional_velocity_flow.sample(key, x.shape[0], condition=x)
    assert np.allclose(foc.frame_velocity(FRAME, x, v)[0], u, rtol=1e-4, atol=1e-4)
    eta = m.sample(jax.random.key(6), 32)
    assert eta.shape == (32, 6) and np.all(np.isfinite(eta))


def test_save_load_and_stitch_keep_the_frame(tmp_path):
    m = model(model_dir=tmp_path / "a", seed=1)
    m.save()
    assert json.loads((tmp_path / "a" / "metadata.json").read_text())["velocity_frame"] == FRAME
    loaded, _ = foc.ConditionalPhaseSpaceFlow.load(str(tmp_path / "a"))
    eta = jnp.asarray(stars(32, seed=3), jnp.float32)
    assert loaded.velocity_frame == FRAME
    assert np.allclose(loaded.log_prob(eta), m.log_prob(eta))
    # The frame belongs to the velocity flow: a stitch takes it from the velocity instance.
    plain = model(frame=None, seed=2)
    assert plain.velocity_frame is None and "velocity_frame" not in plain.metadata
    assert foc.ConditionalPhaseSpaceFlow.from_components(plain, m, str(tmp_path / "b")).velocity_frame == FRAME
    assert foc.ConditionalPhaseSpaceFlow.from_components(m, plain, str(tmp_path / "c")).velocity_frame is None


def test_unknown_frames_are_refused():
    with pytest.raises(ValueError, match="Unknown velocity_frame"):
        foc.check_velocity_frame({"type": "cylindrical", "r0": 8.0, "v0": [0, 0, 0]})
    with pytest.raises(ValueError, match="takes exactly"):
        foc.check_velocity_frame({"type": "galactocentric_L", "r0": 8.0})


def test_training_sees_u_and_the_model_keeps_the_frame(tmp_path, monkeypatch):
    eta = stars(1200, seed=4)
    data = {"eta": eta, "weights": np.ones(len(eta))}
    lr = {"type": "CosineAnnealing", "init": 1e-3, "lr_factor": 1e-5, "num_cycles": 1, "decay_factor": 0.5,
          "warmup_epochs": 1}
    loss = {"kinetic_reg": 0.0, "jacobian_reg": 0.0, "sb_constant": 0.0}
    block = lambda vf: {"loss_opts": loss, "lr_opts": lr, "n_epochs": 1, "batch_size": 256,
                        "vector_field_opts": dict(vf)}
    seen = {}
    real = flow_matching_conditional.train_flow_matching_model

    def spy(**kw):
        seen[kw["which_flow"]] = (kw["train_data"]["eta"], kw["norm_mean"])
        return real(**kw)

    monkeypatch.setattr(flow_matching_conditional, "train_flow_matching_model", spy)
    flow, hist = fit_all.train_flow_conditional(
        data, str(tmp_path / "flow"), training_method="FlowMatching", time_scheduler_type="power_law",
        time_scheduler_param=2.0, seed=0, validation_frac=0.25, checkpoint_frequency_epochs=-1,
        spatial_flow_opts=block(SPATIAL), conditional_velocity_flow_opts=block(VELOCITY),
        velocity_frame=dict(FRAME), no_data_shuffling=True)
    assert hist is not None and flow.velocity_frame == FRAME
    train_eta, norm_mean = seen["conditional_velocity"]
    u, _ = foc.frame_velocity(FRAME, eta[:, :3], eta[:, 3:])
    n_train = len(train_eta)
    assert np.allclose(train_eta[:, 3:], u[-n_train:]) or np.allclose(train_eta[:, 3:], u[:n_train])
    assert np.allclose(norm_mean[3:], train_eta[:, 3:].mean(0))
    assert np.all(np.isfinite(flow.log_prob_velocity_given_position(jnp.asarray(eta[:64], jnp.float32))))
