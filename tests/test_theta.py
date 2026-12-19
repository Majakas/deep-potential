"""Extra conditioning labels θ (Fe/H, M_G, ...) through the library. Tiny models, CPU, seconds.

A file or a model without θ must behave exactly as before θ existed; those checks come
first. The model with θ is f(x, v, θ) = g(θ) n(x | θ) p(v | x, θ).
"""
import hashlib
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

jax = pytest.importorskip("jax")
# conftest.py puts the in-process tests on the CPU.
import jax.numpy as jnp
import equinox as eqx

from deeppot import utils
from deeppot import flow_ot_flow_matching_conditional as foc

RNG = np.random.default_rng(0)
ETA = RNG.normal(size=(400, 6)).astype("f4")
THETA = np.stack([RNG.normal(size=400), RNG.uniform(-1, 1, 400)], axis=1).astype("f4")


def write(path, theta=True):
    with h5py.File(path, "w") as f:
        f.create_dataset("eta", data=ETA)
        f.create_dataset("weights", data=np.ones(len(ETA), "f4"))
        if theta:
            utils.save_theta(f, THETA, ["feh", "M_abs"])
    return path


# ---------------------------------------------------------------- data files
def test_a_file_without_theta_loads_as_before(tmp_path):
    data, attrs = utils.load_training_data(write(tmp_path / "a.h5", theta=False))
    assert set(data) == {"eta", "weights"} and "theta_names" not in attrs
    # A file with θ, read without asking for it, is the same.
    data2, attrs2 = utils.load_training_data(write(tmp_path / "b.h5"))
    assert set(data2) == {"eta", "weights"} and attrs2 == attrs


def test_theta_columns_load_by_name_in_the_order_asked(tmp_path):
    data, attrs = utils.load_training_data(write(tmp_path / "a.h5"), theta_names=["M_abs", "feh"])
    assert np.array_equal(data["theta"], THETA[:, ::-1]) and attrs["theta_names"] == ["M_abs", "feh"]
    with pytest.raises(KeyError, match="age"):
        utils.load_training_data(tmp_path / "a.h5", theta_names=["age"])
    with h5py.File(tmp_path / "a.h5") as f:
        assert utils.theta_names_in(f) == ["feh", "M_abs"]


def test_saved_samples_can_be_read_in_model_label_order(tmp_path):
    saved = write(tmp_path / "samples.h5")
    samples = utils.load_flow_samples(saved, theta_names=["M_abs", "feh"])
    np.testing.assert_array_equal(samples["theta"], THETA[:, ::-1])
    assert "theta" not in utils.load_flow_samples(saved, theta_names=[])
    with pytest.raises(KeyError, match="age"):
        utils.load_flow_samples(saved, theta_names=["age"])


@pytest.mark.parametrize("mismatch", ["eta", "theta", "theta_names"])
def test_gradient_combination_requires_aligned_rows_and_labels(tmp_path, mismatch):
    from deeppot import fit_all, flow_sampling

    paths = [tmp_path / "a.h5", tmp_path / "b.h5"]
    data = dict(eta=ETA, theta=THETA, lnf=np.zeros(len(ETA)), dlnf_deta=ETA,
                lnp=np.zeros(len(ETA)), dlnp_deta=ETA)
    names = ["feh", "M_abs"]
    for path in paths:
        fit_all.save_df_data(data, path, theta_names=names)
    combined, combined_names, _ = flow_sampling.combine_gradient_files(paths)
    assert combined_names == names
    np.testing.assert_array_equal(combined["theta"], THETA)
    with h5py.File(paths[1], "r+") as f:
        if mismatch == "theta_names":
            f["theta"].attrs["names"] = names[::-1]
        else:
            f[mismatch][20, 0] += 1
    with pytest.raises(ValueError, match="theta columns" if mismatch == "theta_names" else f"Unaligned {mismatch}"):
        flow_sampling.combine_gradient_files(paths)


def test_uniform_sampling_repeats_exact_count_and_aligned_theta():
    from deeppot import flow_sampling

    class MockFlow:
        theta_names = ["feh", "M_abs"]

        def sample_velocity_given_position(self, key, q, theta):
            return np.column_stack([theta, q[:, 0]])

    def draw(seed, n):
        return flow_sampling.draw_samples(
            jax.random.key(seed), [MockFlow()] * 3, [{"r_out": 4.0}] * 3,
            n, sample_batch_size=8, fraction_sampled_spatially_uniformly=1,
            theta_reference=(ETA[:, :3], THETA))

    eta, theta = draw(42, 17)
    eta_again, theta_again = draw(42, 17)
    assert eta.shape == (17, 6) and theta.shape == (17, 2)
    np.testing.assert_array_equal(eta, eta_again)
    np.testing.assert_array_equal(theta, theta_again)
    np.testing.assert_array_equal(eta[:, 3:5], theta)
    assert not np.array_equal(eta, draw(43, 17)[0])
    assert len(draw(42, 2)[0]) == 2


def test_split_keeps_theta_aligned_with_eta():
    data = {"eta": ETA, "weights": np.ones(len(ETA)), "theta": THETA}
    train, val = utils.split_data(data, 0.25)
    assert np.array_equal(train["theta"], THETA[100:]) and np.array_equal(val["eta"], ETA[:100])
    plain_train, _ = utils.split_data({"eta": ETA, "weights": np.ones(len(ETA))}, 0.25)
    assert set(plain_train) == {"eta", "weights"}


def test_fingerprint_is_unchanged_without_theta_and_sees_it_with(tmp_path):
    plain = write(tmp_path / "a.h5", theta=False)
    stride = max(1, len(ETA) // 1000)
    expected = f"n={len(ETA)}:{hashlib.md5(np.ascontiguousarray(ETA[::stride])).hexdigest()[:12]}"
    assert utils.data_fingerprint(plain) == expected
    assert utils.data_fingerprint(write(tmp_path / "b.h5")) != expected


# ---------------------------------------------------------------- the flow model
SPATIAL = {"type": "SHPosTimeResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4, "sh_max_l": 2,
           "normalize_SH": True, "include_SH": True, "include_r2": False,
           "pos_mean": [0.0, 0.0, 0.0], "pos_std": [1.0, 1.0, 1.0]}
VELOCITY = {"type": "FilmFourierResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4,
            "pos_embedding_dim": 4, "pos_max_freq": 4.0, "film_width": 8, "film_depth": 1}
THETA_VF = {"type": "FourierTimeResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4}


@eqx.filter_jit
def ev(m, part, *args):
    """`m.<part>` over a batch, compiled once per model structure: an eager ODE solve is slow."""
    return jax.vmap(getattr(m, part))(*args)


def flow(model_dir="", names=("feh", "M_abs"), seed=0):
    th = THETA[:, :len(names)]
    return foc.ConditionalPhaseSpaceFlow(
        jax.random.key(seed), jnp.asarray(ETA.mean(0)), jnp.asarray(ETA.std(0)), dict(SPATIAL), dict(VELOCITY),
        model_dir=str(model_dir), theta_mean=th.mean(0), theta_std=th.std(0), theta_vf_params=dict(THETA_VF),
        theta_names=list(names))


def test_log_prob_is_the_sum_of_its_three_parts():
    m = flow()
    eta, th = jnp.asarray(ETA[:5]), jnp.asarray(THETA[:5])
    total = ev(m, "log_prob", eta, th)
    parts = (ev(m, "log_prob_theta", th) + ev(m, "log_prob_position", eta[:, :3], th)
             + ev(m, "log_prob_velocity_given_position", eta, th))
    assert np.allclose(total, parts, rtol=1e-5, atol=1e-5)
    assert m.theta_dim == 2 and m.theta_names == ["feh", "M_abs"]
    # θ is wired into both conditional flows.
    th2 = th.at[:, 0].add(1.5)
    assert not np.allclose(ev(m, "log_prob_position", eta[:, :3], th), ev(m, "log_prob_position", eta[:, :3], th2))
    assert not np.allclose(ev(m, "log_prob_velocity_given_position", eta, th),
                           ev(m, "log_prob_velocity_given_position", eta, th2))


def test_theta_is_required_by_a_conditioned_model_and_refused_by_a_plain_one():
    m = flow()
    with pytest.raises(ValueError, match="pass theta"):
        m.log_prob(jnp.asarray(ETA[0]))
    with pytest.raises(ValueError, match="pass theta"):
        m.sample(jax.random.key(1), 3)
    plain = foc.ConditionalPhaseSpaceFlow(jax.random.key(0), jnp.zeros(6), jnp.ones(6), dict(SPATIAL), dict(VELOCITY))
    assert plain.theta_dim == 0 and plain.theta_flow is None
    with pytest.raises(ValueError, match="not conditioned"):
        plain.log_prob(jnp.asarray(ETA[0]), jnp.asarray(THETA[0]))


def test_sampling_with_theta_gives_aligned_shapes():
    m = flow()
    eta, th = m.sample_with_theta(jax.random.key(2), 7)
    assert eta.shape == (7, 6) and th.shape == (7, 2)
    v = m.sample_velocity_given_position(jax.random.key(3), eta[:, :3], th)
    assert v.shape == (7, 3)


def test_save_and_load_keep_theta(tmp_path):
    m = flow(tmp_path)
    m.save()
    loaded, _ = foc.ConditionalPhaseSpaceFlow.load(tmp_path)
    assert loaded.theta_dim == 2 and loaded.theta_names == ["feh", "M_abs"]
    eta, th = jnp.asarray(ETA[:4]), jnp.asarray(THETA[:4])
    assert np.allclose(ev(m, "log_prob", eta, th), ev(loaded, "log_prob", eta, th), rtol=1e-6, atol=1e-6)


def test_stitching_needs_the_same_theta():
    with pytest.raises(ValueError, match="different θ"):
        foc.ConditionalPhaseSpaceFlow.from_components(flow(), flow(names=("feh",)), "")
    both = foc.ConditionalPhaseSpaceFlow.from_components(flow(), flow(seed=1), "", theta_instance=flow(seed=2))
    eta, th = jnp.asarray(ETA[:3]), jnp.asarray(THETA[:3])
    assert np.allclose(ev(both, "log_prob_theta", th), ev(flow(seed=2), "log_prob_theta", th))


def test_theta_needs_arch_version_2():
    with pytest.raises(ValueError, match="arch_version 2"):
        foc.ConditionalPhaseSpaceFlow(jax.random.key(0), jnp.zeros(6), jnp.ones(6), dict(SPATIAL), dict(VELOCITY),
                                      arch_version=1, theta_mean=np.zeros(1), theta_std=np.ones(1),
                                      theta_vf_params=dict(THETA_VF), theta_names=["feh"])


# ---------------------------------------------------------------- the potential
PHI = {"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]}
FRAME = {"omega": -0.4, "r0": 8.277}


def potential(model_dir, theta_dim=0):
    from deeppot import potential as P
    sf = {"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]}
    if theta_dim:
        sf.update(theta_dim=theta_dim, theta_mean=[0.1] * theta_dim, theta_std=[2.0] * theta_dim,
                  theta_names=["feh", "M_abs"][:theta_dim])
    return P.PotentialModel(jax.random.key(0), str(model_dir), phi_params=dict(PHI), frameshift_params=dict(FRAME),
                            selection_function_params=sf)


def test_a_selection_network_without_theta_is_as_before(tmp_path):
    m = potential(tmp_path).log_selection_function_model
    assert m.theta_dim == 0 and m.theta_mean is None
    q = jnp.asarray(ETA[:4, :3])
    assert np.array_equal(jax.vmap(m)(q), jax.vmap(lambda x: m.net(m.scale * x).squeeze())(q))
    # The same leaves as a checkpoint saved before θ existed: the network and the scale.
    assert len(jax.tree_util.tree_leaves(m)) == len(jax.tree_util.tree_leaves((m.net, m.scale)))
    with pytest.raises(ValueError, match="not conditioned"):
        m(q[0], jnp.zeros(1))


def test_the_cbe_residual_takes_ln_n_at_fixed_theta(tmp_path):
    import equinox as eqx
    from deeppot import potential as P
    model = potential(tmp_path, theta_dim=2)
    sf = model.log_selection_function_model
    q, p, th = ETA[:64, :3], ETA[:64, 3:], THETA[:64]
    gq, gp = ETA[64:128, :3], ETA[64:128, 3:]
    r = P.cbe_residual(model, q, p, gq, gp, batch_size=20, theta=th)
    # Without the ln n network, the residual loses exactly -(p - u) . d ln n(q, θ)/dq.
    bare = eqx.tree_at(lambda m: m.log_selection_function_model, model, None)
    r_bare = P.cbe_residual(bare, q, p, gq, gp, batch_size=20)
    u, _ = model.frameshift_model(jnp.asarray(q), jnp.asarray(p))
    dln = jax.vmap(jax.grad(lambda q_, t: sf(q_, t)))(jnp.asarray(q), jnp.asarray(th))
    assert np.allclose(r, r_bare - np.sum((p - np.asarray(u)) * np.asarray(dln), axis=1), rtol=1e-4, atol=1e-5)
    # θ moves ln n, so the gradient sees it.
    assert not np.allclose(r, P.cbe_residual(model, q, p, gq, gp, theta=th + 1.0))
    # The loss is the same residual.
    _, loss_noreg = P.get_phi_loss(model.phi_model, model.frameshift_model, sf, q, p, gq, gp, alpha=1e-4,
                                   lambda_=0.0, lambda_selection_function=0.0, l2_potential=0.0,
                                   l2_selection_function=0.0, theta=jnp.asarray(th))
    assert float(loss_noreg) == pytest.approx(float(np.mean(np.abs(r))), rel=1e-4)
    with pytest.raises(ValueError, match="pass the samples' theta"):
        P.cbe_residual(model, q, p, gq, gp)
    with pytest.raises(ValueError, match="takes x alone"):
        P.cbe_residual(potential(tmp_path / "plain"), q, p, gq, gp, theta=th)


def test_a_potential_with_theta_saves_and_loads(tmp_path):
    from deeppot import potential as P
    model = potential(tmp_path, theta_dim=2)
    model.save()
    loaded, _ = P.PotentialModel.load(tmp_path, load_history=False)
    assert loaded.theta_dim == 2 and loaded.theta_names == ["feh", "M_abs"]
    q, th = jnp.asarray(ETA[:5, :3]), jnp.asarray(THETA[:5])
    f, g = model.log_selection_function_model, loaded.log_selection_function_model
    assert np.allclose(jax.vmap(f)(q, th), jax.vmap(g)(q, th), rtol=1e-6, atol=1e-6)
    _, n_grad = utils.get_n_values(loaded, np.asarray(q), theta=np.asarray(th), disable_tqdm=True)[:2]
    assert n_grad.shape == (5, 3)


@pytest.mark.slow       # ~10 s on the CPU: trains two tiny potentials
def test_fitting_a_potential_to_samples_with_theta_conditions_ln_n(tmp_path):
    from deeppot import fit_all
    n = 512
    df = {"eta": np.tile(ETA, (2, 1))[:n], "theta": np.tile(THETA, (2, 1))[:n]}
    df["dlnp_deta"] = df["dlnf_deta"] = np.tile(ETA[::-1], (2, 1))[:n]
    lr = {"type": "CosineAnnealing", "init": 1e-3, "lr_factor": 1e-5, "num_cycles": 1, "decay_factor": 0.5,
          "warmup_epochs": 0}
    sf = {"type": "MLP", "width": 8, "depth": 2}
    model, _ = fit_all.train_potential(dict(df), str(tmp_path / "phi"), potential_nn_opts=dict(PHI), lr_opts=lr,
                                       n_epochs_noselfn=1, n_epochs_selfn=1, batch_size=128,
                                       frameshift_opts=dict(FRAME), selection_function_opts=sf,
                                       ignore_nobs=True, theta_names=["feh", "M_abs"])
    assert model.theta_dim == 2 and model.theta_names == ["feh", "M_abs"]
    assert np.isfinite(float(model.frameshift_model.omega))
    training_rows = np.random.default_rng(0).permutation(n)[n // 4:]
    training_theta = df["theta"][training_rows].astype("f8")
    np.testing.assert_allclose(model.log_selection_function_model.theta_mean, training_theta.mean(axis=0))
    np.testing.assert_allclose(model.log_selection_function_model.theta_std, training_theta.std(axis=0))
    np.testing.assert_allclose(model.phi_model.scale, 1 / df["eta"][training_rows, :3].std(axis=0))
    # Without θ in the samples the same options give a network of x alone.
    df.pop("theta")
    plain, _ = fit_all.train_potential(dict(df), str(tmp_path / "plain"), potential_nn_opts=dict(PHI), lr_opts=lr,
                                       n_epochs_noselfn=1, n_epochs_selfn=0, batch_size=128,
                                       frameshift_opts=dict(FRAME), selection_function_opts={"type": "MLP", "width": 8, "depth": 2},
                                       ignore_nobs=True)
    assert plain.theta_dim == 0 and "theta_dim" not in plain.metadata


# ---------------------------------------------------------------- denoising
def test_only_a_parallax_derived_label_moves_with_the_drawn_parallax():
    from deeppot import astrometry
    plx_obs = np.array([0.5, 0.25])
    plx_draws = np.array([[0.5, 1.0], [0.25, 0.025]])
    th = astrometry.theta_for_draws(np.array([[-0.2, 1.0], [0.3, 0.5]]), ["feh", "M_G"], plx_obs, plx_draws)
    assert th.shape == (2, 2, 2)
    assert np.array_equal(th[..., 0], [[-0.2, -0.2], [0.3, 0.3]])
    assert np.allclose(th[..., 1], [[1.0, 1.0 + 5 * np.log10(2)], [0.5, 0.5 - 5.0]])
    # `absmag`, the name of the absolute magnitude in datasets and options, moves the same way.
    renamed = astrometry.theta_for_draws(np.array([[-0.2, 1.0], [0.3, 0.5]]), ["feh", "absmag"], plx_obs, plx_draws)
    assert np.array_equal(renamed, th)
    with pytest.raises(ValueError, match="not positive"):
        astrometry.theta_for_draws(np.zeros((1, 1)), ["M_G"], np.array([-0.1]), np.ones((1, 2)))
    # A label that is not computed from the parallax does not care about its sign.
    astrometry.theta_for_draws(np.zeros((1, 1)), ["feh"], np.array([-0.1]), np.ones((1, 2)))


def _estep_case():
    rng = np.random.default_rng(0)
    n = 120
    a = np.stack([rng.uniform(0, 360, n), rng.uniform(-60, 60, n), rng.uniform(0.25, 0.7, n),
                  rng.normal(0, 2, n), rng.normal(0, 2, n), rng.normal(0, 40, n)], axis=1)
    e = np.stack([np.zeros(n), np.zeros(n), a[:, 2] / 25.0,
                  np.full(n, 0.02), np.full(n, 0.02), np.full(n, 1.5)], axis=1)
    return a, e, rng.normal(size=(n, 1)).astype("f4")


def test_estep_draws_carry_their_star_s_theta_and_a_noiseless_label_cancels(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from deeppot.denoising import driver, estep
    a, e, feh = _estep_case()
    cfg = dict(driver.DEFAULTS["estep"], star_chunk=50)

    def fake_log_prob(model, eta, batch_size=None, which=None, progress=None, theta=None):
        lnf = -np.sum(eta[:, :3] ** 2, axis=1)
        return (lnf if theta is None else lnf + 3.0 * theta[:, 0]), None   # a ln g(θ) term

    monkeypatch.setattr(estep.flow_sampling, "batched_log_prob", fake_log_prob)
    model = SimpleNamespace(theta_dim=1, theta_names=["feh"])
    imp = estep.impute(model, a, e, cfg, seed=0, out_dir=tmp_path, progress=False, theta_obs=feh,
                       theta_names=["feh"])
    assert imp.theta.shape == (len(imp.eta), 1)
    assert np.array_equal(imp.theta[:, 0], feh[imp.star_id, 0])
    # The same draws without θ: a label the star carries exactly changes no weight.
    plain = estep.impute(object(), a, e, cfg, seed=0, progress=False)
    assert np.allclose(imp.w, plain.w) and np.array_equal(imp.eta, plain.eta)
    # Resume reads the labels back from the chunk files.
    again = estep.impute(model, a, e, cfg, seed=0, out_dir=tmp_path, progress=False, theta_obs=feh,
                         theta_names=["feh"])
    assert np.array_equal(again.theta, imp.theta)
    with pytest.raises(ValueError, match="missing"):
        estep.impute(model, a, e, cfg, seed=0, progress=False)


def test_the_mstep_split_keeps_theta_with_its_rows():
    from deeppot.denoising import driver, mstep
    eta = ETA[:50].copy()
    eta[:, 0] = np.arange(50)
    imp = driver.observed_imputation(eta, THETA[:50])
    tr, va, _ = mstep.split_by_star(imp, 0.2, seed=0)
    for part in (tr, va):
        assert np.array_equal(part["theta"], THETA[part["eta"][:, 0].astype(int)])
    budget = mstep.Budget(10, 20, 4)
    assert budget.scaled(0.5).steps() == (5, 10, 2) and mstep.Budget(10, 20).scaled(0.5).steps() == (5, 10, 0)


# ---------------------------------------------------------------- training
@pytest.mark.slow       # ~30 s on the CPU: three JIT compiles
def test_training_with_theta_saves_all_three_flows(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="4")
    out = subprocess.run([sys.executable, __file__, str(tmp_path)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r["theta_dim"] == 1 and r["theta_names"] == ["feh"]
    assert r["components"] == ["train_pos", "train_theta", "train_vel"]
    # `load` reads the velocity flow's checkpoint, which holds the trained θ flow.
    assert r["loaded_equals_trained"]


@pytest.mark.slow       # ~30 s on the CPU: three JIT compiles
def test_an_mstep_with_theta_trains_the_theta_flow_too():
    from deeppot.denoising import driver, mstep
    lr = {"type": "CosineAnnealing", "init": 1e-3, "lr_factor": 1e-5, "num_cycles": 1, "decay_factor": 0.5,
          "warmup_epochs": 0}
    loss = {"kinetic_reg": 0.0, "jacobian_reg": 0.0, "sb_constant": 0.0}
    block = {"loss_opts": loss, "lr_opts": lr, "n_epochs": 1, "batch_size": 100}
    options = {"df": {"theta_names": ["feh", "M_abs"], "spatial_flow_opts": block,
                      "conditional_velocity_flow_opts": block, "theta_flow_opts": block}}
    model = flow()
    before = ev(model, "log_prob_theta", jnp.asarray(THETA[:5]))
    imp = driver.observed_imputation(ETA, THETA)
    model, report, hist = mstep.fit(model, imp, options, mstep.Budget(3, 3, 3), ETA.mean(0), ETA.std(0),
                                    jax.random.key(0))
    assert set(report.steps_run) == {"spatial", "conditional_velocity", "theta"}
    assert "train_theta" in hist
    assert not np.allclose(before, ev(model, "log_prob_theta", jnp.asarray(THETA[:5])))
    assert mstep.reference_budget(options, 400).steps() == (4, 4, 4)


def _train(tmp):
    from pathlib import Path
    from deeppot import fit_all
    path = write(Path(tmp) / "data.h5")
    data, _ = utils.load_training_data(path, theta_names=["feh"])
    lr = {"type": "CosineAnnealing", "init": 1e-3, "lr_factor": 1e-5, "num_cycles": 1, "decay_factor": 0.5,
          "warmup_epochs": 0}
    loss = {"kinetic_reg": 0.0, "jacobian_reg": 0.0, "sb_constant": 0.0}
    block = lambda vf: {"loss_opts": loss, "lr_opts": lr, "n_epochs": 1, "batch_size": 100, "vector_field_opts": vf}
    flow_dir = str(Path(tmp) / "flow")
    options = dict(training_method="FlowMatching", seed=0, validation_frac=0.25, resume=True,
                   spatial_flow_opts=block(dict(SPATIAL)), conditional_velocity_flow_opts=block(dict(VELOCITY)),
                   theta_flow_opts=block(dict(THETA_VF)))
    trained, hist = fit_all.train_flow_conditional(data, flow_dir, theta_names=["feh"], **options)
    resumed, _ = fit_all.train_flow_conditional(data, flow_dir, theta_names=["feh"], **options)
    assert resumed.theta_names == ["feh"]
    with pytest.raises(ValueError, match="different run"):
        fit_all.train_flow_conditional(data, flow_dir, theta_names=["M_abs"], **options)
    changed = dict(data, theta=data["theta"].copy())
    changed["theta"][0, 0] += 1
    with pytest.raises(ValueError, match="different run"):
        fit_all.train_flow_conditional(changed, flow_dir, theta_names=["feh"], **options)
    loaded = fit_all.load_flow(flow_dir)
    eta, th = jnp.asarray(ETA[:5]), jnp.asarray(THETA[:5, :1])
    same = np.allclose(ev(trained, "log_prob", eta, th), ev(loaded, "log_prob", eta, th), rtol=1e-6, atol=1e-6)
    print(json.dumps({"theta_dim": loaded.theta_dim, "theta_names": loaded.theta_names,
                      "components": sorted(k for k in hist if k.startswith("train_")),
                      "loaded_equals_trained": bool(same)}))


if __name__ == "__main__":
    _train(sys.argv[1])
