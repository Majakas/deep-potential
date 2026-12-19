"""The locally whitened velocity base (`velocity_base["whiten"]`) and the base fit in the trainer.

The whitening is an affine map per position applied to a whole K-component mixture, so these
tests use K = 3 with unequal components (K = 1 would not tell a mixture from a Gaussian) and a
position centre that is not zero, as the trainer's standardization has. Tiny models, CPU.
"""
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest

from deeppot import fit_all, flow_matching_conditional
from deeppot import flow_ot_flow_matching_conditional as foc
from deeppot import velocity_mixture as vm
from deeppot.velocity_mixture import VelocityMixture

OBSERVER, OBSERVER_V = [-8., 0., .02], [0., 2.3, .1]
K, H = 3, 4
CENTER = np.array([.5, -.3, .02, 0., 0., 0.], "f4")
SCALE = np.array([1.9, 1.7, .75, 1., 1., 1.], "f4")


def spec(whiten=False, seed=0):
    """Three unequal components with position-dependent weights, means and full covariances."""
    rng = np.random.default_rng(seed)
    F = 10 + H
    width = rng.normal(0, .08, (F, K, 3))
    width[0] = np.log(np.expm1(np.array([[.2, .15, .25], [.5, .4, .35], [1., .9, .8]]) - .02))
    width[4] = rng.normal(.5, .1, (K, 3))      # h ~ |z|: the dispersion grows with height, as in the mock
    return dict(
        observer=OBSERVER, observer_v=OBSERVER_V, whiten=whiten,
        params=dict(
            logits=rng.normal(0, .3, (F, K - 1)).tolist(), offset=[[0., -2.3, 0.], [.1, -1.2, .1], [0., 0., 0.]],
            stream=rng.normal(0, .05, (9, 3)).tolist(), width=width.tolist(),
            silu_hidden_weight=rng.normal(0, .5, (3, H)).tolist(), hidden_bias=rng.normal(0, .3, H).tolist(),
            mean_head=rng.normal(0, .1, (H, K, 3)).tolist(), chol_cross=rng.normal(0, .15, (2 + H, K, 3)).tolist()))


def positions(n, seed=1):
    return (np.random.default_rng(seed).normal(0, 1, (n, 3)) * [1.5, 1.5, 1.2]).astype("f4")


def draw_stars(n, seed=2):
    """(x, v) with v drawn from the spec's own mixture at each position (physical units)."""
    x = positions(n, seed)
    base = VelocityMixture(spec(whiten=False), np.zeros(6, "f4"), np.ones(6, "f4"))
    v = np.asarray(base.sample(jax.random.key(seed), condition=jnp.asarray(x)))
    return np.concatenate([x, v], 1).astype("f4")


def mixture_at(x, s=None):
    s = s or spec()
    P = {k: jnp.asarray(v, jnp.float32) for k, v in s["params"].items()}
    f, c, sn = vm.position_features(jnp.asarray(x), jnp.asarray(OBSERVER, jnp.float32))
    return vm.components(P, f), c, sn


def test_whitened_mixture_has_zero_mean_and_identity_covariance_with_all_components_kept():
    (logw, means, L), _, _ = mixture_at(positions(40))
    (logw_w, means_w, L_w), m, T = vm.whitened((logw, means, L))
    w = jnp.exp(logw_w)
    mean = jnp.einsum("nk,nkj->nj", w, means_w)
    cov = (jnp.einsum("nk,nkij,nklj->nil", w, L_w, L_w) + jnp.einsum("nk,nki,nkj->nij", w, means_w, means_w))
    assert np.abs(mean).max() < 3e-5
    assert np.abs(cov - np.eye(3)).max() < 5e-5
    # Still K different Gaussians: the components keep their separation and their own spread.
    assert means_w.shape == (40, K, 3) and np.abs(means_w[:, 0] - means_w[:, 2]).min() > 1e-3
    assert np.allclose(np.triu(np.asarray(L_w), 1), 0) and (np.diagonal(L_w, axis1=-2, axis2=-1) > 0).all()
    assert np.allclose(logw_w, logw)


def test_whitened_density_is_the_exact_change_of_variables():
    x = positions(64)
    cond = (x - CENTER[:3]) / SCALE[:3]
    plain = VelocityMixture(spec(), CENTER, SCALE)
    white = VelocityMixture(spec(whiten=True), CENTER, SCALE)
    v = (np.asarray(plain.sample(jax.random.key(5), condition=jnp.asarray(cond))) * SCALE[3:] + CENTER[3:])
    v = v + np.random.default_rng(6).normal(0, .2, v.shape).astype("f4")          # off the mixture's own draws
    lp = plain.log_prob((v - CENTER[3:]) / SCALE[3:], cond) - np.log(SCALE[3:]).sum()
    w, log_det = white.whiten_velocity(jnp.asarray(x), jnp.asarray(v))
    lw = white.log_prob((w - CENTER[3:]) / SCALE[3:], cond) - np.log(SCALE[3:]).sum() + log_det
    assert np.allclose(lw, lp, atol=2e-4), np.abs(lw - lp).max()


def test_whitening_round_trip_and_jacobian():
    base = VelocityMixture(spec(whiten=True), CENTER, SCALE)
    x, v = jnp.asarray(positions(20)), jnp.asarray(draw_stars(20)[:, 3:])
    w, log_det = base.whiten_velocity(x, v)
    assert np.allclose(base.unwhiten_velocity(x, w), v, atol=2e-5)
    J = jax.vmap(lambda xi, vi: jax.jacfwd(lambda vv: base.whiten_velocity(xi, vv)[0])(vi))(x, v)
    assert np.allclose(jnp.log(jnp.abs(jnp.linalg.det(J))), log_det, atol=1e-4)


def test_whitened_draws_have_identity_covariance_and_map_back_to_the_mixture():
    x = np.tile(np.array([-2., 1.5, 1.4], "f4"), (60000, 1))
    cond = (x - CENTER[:3]) / SCALE[:3]
    white = VelocityMixture(spec(whiten=True), np.zeros(6, "f4"), np.ones(6, "f4"))
    plain = VelocityMixture(spec(), np.zeros(6, "f4"), np.ones(6, "f4"))
    w = np.asarray(white.sample(jax.random.key(0), condition=jnp.asarray(x)))
    assert np.abs(w.mean(0)).max() < .02 and np.abs(np.cov(w.T) - np.eye(3)).max() < .03
    back = np.asarray(white.unwhiten_velocity(jnp.asarray(x), jnp.asarray(w)))
    ref = np.asarray(plain.sample(jax.random.key(1), condition=jnp.asarray(x)))
    assert np.abs(back.mean(0) - ref.mean(0)).max() < .02
    assert np.abs(np.cov(back.T) - np.cov(ref.T)).max() < .03
    # Not a single Gaussian: the mixture is skewed in at least one whitened coordinate.
    assert np.abs(((w - w.mean(0)) ** 3).mean(0)).max() > .05
    assert cond.shape == (60000, 3)


def test_whiten_eta_gives_zero_mean_unit_covariance_at_every_position():
    eta = draw_stars(40000)
    out = vm.whiten_eta(spec(whiten=True), eta)
    assert np.allclose(out[:, :3], eta[:, :3]) and out.dtype == eta.dtype
    assert np.abs(out[:, 3:].mean(0)).max() < .02 and np.abs(out[:, 3:].std(0) - 1).max() < .02
    # Also locally: the dispersion of the raw velocities depends on position, the whitened one does not.
    low, high = np.abs(eta[:, 2]) < .5, np.abs(eta[:, 2]) > 1.5
    raw = eta[high, 3:].std(0) / eta[low, 3:].std(0)
    assert low.sum() > 2000 and high.sum() > 2000
    assert np.abs(out[low, 3:].std(0) - out[high, 3:].std(0)).max() < .1 < np.abs(raw - 1).max()


def zero_field(model):
    net = model.conditional_velocity_flow.flow.bijection[0].dynamics_net
    net = eqx.tree_at(lambda n: (n.mlp.final_layer.weight, n.mlp.final_layer.bias), net,
                      (jnp.zeros_like(net.mlp.final_layer.weight), jnp.zeros_like(net.mlp.final_layer.bias)))
    return flow_matching_conditional.with_dynamics_net(model, "conditional_velocity", net)


NET = {"type": "FourierTimeResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4}


def test_model_with_a_zero_vector_field_is_the_physical_mixture_in_density_gradient_and_draws():
    mean = np.concatenate([CENTER[:3], np.zeros(3, "f4")])
    std = np.concatenate([SCALE[:3], np.ones(3, "f4")])
    model = zero_field(foc.ConditionalPhaseSpaceFlow(
        jax.random.key(0), jnp.asarray(mean), jnp.asarray(std), dict(NET), dict(NET),
        velocity_base=spec(whiten=True)))
    assert model.whitened
    ref = VelocityMixture(spec(), mean, std)

    def reference(eta):
        return ref.log_prob(eta[3:], (eta[:3] - mean[:3]) / std[:3])

    eta = jnp.asarray(draw_stars(24, seed=7))
    lp = model.log_prob_velocity_given_position(eta)
    assert np.allclose(lp, jax.vmap(reference)(eta), atol=3e-4)
    # The gradients the potential fit reads, in x and in v, through the whitening.
    g = jax.vmap(jax.grad(lambda e: model.log_prob_velocity_given_position(e)))(eta)
    g_ref = jax.vmap(jax.grad(reference))(eta)
    assert np.all(np.isfinite(g)) and np.allclose(g, g_ref, rtol=2e-3, atol=2e-3), np.abs(g - g_ref).max()
    x = jnp.tile(jnp.array([-2., 1.5, 1.4]), (30000, 1))
    drawn = np.asarray(model.sample_velocity_given_position(jax.random.key(1), x))
    want = np.asarray(ref.sample(jax.random.key(2), condition=(x - mean[:3]) / std[:3]))
    assert np.abs(drawn.mean(0) - want.mean(0)).max() < .02
    assert np.abs(np.cov(drawn.T) - np.cov(want.T)).max() < .03


def test_plain_base_with_batched_conditions_and_an_offset_centre_matches_the_analytic_moments():
    """The trainer's call: standardized, batched conditions about a centre that is not zero."""
    x = np.tile(np.array([1.5, 1., 1.], "f4"), (80000, 1))
    base = VelocityMixture(spec(), CENTER, SCALE)
    drawn = np.asarray(base.sample(jax.random.key(3), condition=jnp.asarray((x - CENTER[:3]) / SCALE[:3])))
    (logw, means, L), c, s = mixture_at(x[:1])
    m, T = vm.total_moments((logw, means, L))
    rot = np.array([[c[0], -s[0], 0], [s[0], c[0], 0], [0, 0, 1]])
    mean = (rot @ np.asarray(m[0]) - OBSERVER_V - CENTER[3:]) / SCALE[3:]
    cov = rot @ np.asarray(T[0] @ T[0].T) @ rot.T / np.outer(SCALE[3:], SCALE[3:])
    sd, n = np.sqrt(np.diag(cov)), len(drawn)       # five standard errors of the sample mean and covariance
    assert (np.abs(drawn.mean(0) - mean) < 5 * sd / np.sqrt(n)).all()
    assert (np.abs(np.cov(drawn.T) - cov) < 5 * np.sqrt(2) * np.outer(sd, sd) / np.sqrt(n) * 2).all()


def block(epochs=1):
    return dict(loss_opts=dict(kinetic_reg=0., jacobian_reg=0., sb_constant=0.),
                lr_opts=dict(type="CosineAnnealing", init=.0003, lr_factor=.01, num_cycles=1, decay_factor=.5,
                             warmup_epochs=0),
                n_epochs=epochs, batch_size=32, vector_field_opts=dict(NET))


def train(path, base, eta, **kw):
    return fit_all.train_flow_conditional(
        dict(eta=eta, weights=np.ones(len(eta), "f4")), str(path), training_method="FlowMatching",
        components=("conditional_velocity",), velocity_base=base, no_data_shuffling=True,
        spatial_flow_opts=block(), conditional_velocity_flow_opts=block(), **kw)


def test_training_in_whitened_coordinates_saves_reloads_and_stitches(tmp_path):
    eta = draw_stars(400)
    model, history = train(tmp_path / "w", spec(whiten=True), eta)
    assert np.isfinite(history["val_vel"]).all() and model.whitened
    loaded = fit_all.load_flow(tmp_path / "w")
    assert loaded.whitened and json.loads((tmp_path / "w" / "metadata.json").read_text())["velocity_base"]["whiten"]
    # The velocity flow's own affine is the identity: its normalization is the whitening.
    affine = paramax.unwrap(loaded.conditional_velocity_flow.flow.bijection[1])
    assert np.allclose(np.asarray(affine.loc), 0) and np.allclose(np.asarray(affine.scale), 1)
    lp = model.log_prob_velocity_given_position(eta[:5])
    assert np.isfinite(lp).all()
    foc.ConditionalPhaseSpaceFlow.from_components(loaded, loaded, str(tmp_path / "s")).save()
    assert np.allclose(fit_all.load_flow(tmp_path / "s").log_prob_velocity_given_position(eta[:5]), lp)
    # A model trained without whitening is still the model it was.
    plain, _ = train(tmp_path / "p", spec(), eta)
    assert not plain.whitened


RECIPE = dict(observer=OBSERVER, observer_v=OBSERVER_V, components=2, hidden=4, steps=20, batch=128)


def test_a_recipe_is_fitted_on_the_training_rows_cached_and_reused(tmp_path):
    eta = draw_stars(600)
    model, _ = train(tmp_path / "a", {"fit": RECIPE, "whiten": True}, eta)
    saved = json.loads((tmp_path / "a" / "velocity_base.json").read_text())
    stored = model.metadata["velocity_base"]
    assert saved["spec"]["params"].keys() == stored["params"].keys() and stored["whiten"] is True
    assert stored["fit"]["components"] == 2 and "offplane_gain" in stored["fit"]
    assert np.asarray(stored["params"]["offset"]).shape == (2, 3)
    # The same directory again reuses the fit exactly; another recipe there is refused.
    again, _ = train(tmp_path / "a", {"fit": RECIPE, "whiten": True}, eta)
    assert again.metadata["velocity_base"] == stored
    with pytest.raises(ValueError, match="another recipe or training set"):
        train(tmp_path / "a", {"fit": dict(RECIPE, steps=30), "whiten": True}, eta)
    # A different split of the same stars (the workflow's per-seed shuffle) is a different fit.
    with pytest.raises(ValueError, match="another recipe or training set"):
        train(tmp_path / "a", {"fit": RECIPE, "whiten": True}, eta[::-1].copy())


def test_a_misspelled_recipe_key_and_incompatible_options_fail_before_training(tmp_path):
    eta = draw_stars(200)
    with pytest.raises(ValueError, match="takes observer"):
        train(tmp_path / "b", {"fit": dict(RECIPE, componnents=3)}, eta)
    with pytest.raises(ValueError, match="either a fitted spec"):
        train(tmp_path / "c", {"fit": RECIPE, "extra": 1}, eta)
    with pytest.raises(ValueError, match="cannot be combined"):
        train(tmp_path / "d", spec(), eta, velocity_frame={"type": "galactocentric_L", "r0": 8., "v0": [0, 0, 0]})


def test_a_single_component_whitened_base_is_a_standard_normal_at_every_position(tmp_path):
    """K = 1 is one position-dependent Gaussian: whitened, the flow's source is exactly N(0, I)."""
    spec1 = vm.fit_spec(draw_stars(800), np.ones(800, "f4"), dict(RECIPE, components=1, whiten=True))
    assert spec1["whiten"] and np.asarray(spec1["params"]["offset"]).shape == (1, 3)
    base = VelocityMixture(spec1, np.zeros(6, "f4"), np.ones(6, "f4"))
    draw = jax.jit(lambda k, c: base.sample(k, condition=c))
    for i, x in enumerate(([0., 0., 0.], [2., -1., 1.5], [-3., 2., -2.5])):
        w = np.asarray(draw(jax.random.key(i), jnp.asarray(np.tile(x, (60_000, 1)), jnp.float32)))
        assert np.abs(w.mean(0)).max() < .03 and np.abs(np.cov(w.T) - np.eye(3)).max() < .04, x
    w0 = np.random.default_rng(3).normal(size=(50, 3)).astype("f4")
    x0 = jnp.asarray(positions(50))
    expected = -.5 * (w0 ** 2).sum(1) - 1.5 * np.log(2 * np.pi)
    assert np.allclose(jax.vmap(base.log_prob)(jnp.asarray(w0), x0), expected, atol=1e-4)
    # And it trains: the trainer fits it per flow, whitens the rows and saves the spec.
    model, history = train(tmp_path, {"fit": dict(RECIPE, components=1), "whiten": True}, draw_stars(400))
    assert model.whitened and np.isfinite(history["val_vel"]).all()


def test_the_fit_beats_a_single_gaussian_on_a_two_population_sample():
    rng = np.random.default_rng(0)
    n = 6000
    x = positions(n, 4)
    thin = rng.random(n) < .7
    v = np.where(thin[:, None], rng.normal([0, -2.3, 0], [.25, .2, .12], (n, 3)),
                 rng.normal([0, -.8, 0], [1., .9, .8], (n, 3))).astype("f4")
    eta, w = np.concatenate([x, v], 1), np.ones(n, "f4")
    held = slice(4500, n)
    nll = {}
    for k in (1, 2):
        opt, _ = fit_all.get_optimizer_and_schedule(vm.base_lr_options(150, .02), steps_per_epoch=1, epochs=150)
        p = vm.fit(k, "diag", eta[:4500], w[:4500], observer=OBSERVER, observer_v=OBSERVER_V, steps=150,
                   batch=1024, optimizer=opt)
        f, u = vm.prepare(eta[held], jnp.asarray(OBSERVER, jnp.float32), jnp.asarray(OBSERVER_V, jnp.float32))
        nll[k] = -float(vm.log_density(*vm.components({a: jnp.asarray(b) for a, b in p.items()}, f), u).mean())
    assert nll[2] < nll[1] - .1, nll


def test_denoising_refuses_a_velocity_base_rather_than_dropping_it():
    from deeppot.denoising import driver
    options = dict(df=dict(spatial_flow_opts=dict(vector_field_opts=dict(NET)),
                           conditional_velocity_flow_opts=dict(vector_field_opts=dict(NET)),
                           velocity_base=spec()))
    with pytest.raises(NotImplementedError, match="velocity_base"):
        driver.build_model(options, np.zeros(6), np.ones(6), "unused", 0, 2)
