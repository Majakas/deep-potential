"""The base's density and draws include the velocity rotation and the flow's standardization."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from deeppot import fit_all
from deeppot.flow_ot_flow_matching_conditional import ConditionalPhaseSpaceFlow
from deeppot.velocity_mixture import VelocityMixture


def spec(activation=None):
    width = np.zeros((10, 1, 3))
    width[0, 0] = [-.5, .3, -.9]
    cfg = dict(observer=[-8., 0., .02], observer_v=[0., 2., .1],
                params=dict(logits=np.zeros((10, 0)).tolist(), offset=[[.1, -2., .05]],
                            stream=np.zeros((9, 3)).tolist(), width=width.tolist(),
                            cross=[[[.2, -.1, .3]], [[0., .4, 0.]]]))

    if activation is not None:
        p = cfg["params"]
        p["silu_hidden_weight" if activation == "silu" else "hidden_weight"] = [[.3], [-.2], [.4]]
        p["hidden_bias"] = [.1]
        p["mean_head"] = [[[.12, -.04, .03]]]
        p["logits"].append([])
        p["width"].append([[.1, .02, -.04]])
        p["chol_cross"] = p.pop("cross") + [[[.06, -.04, .05]]]
    return cfg


@pytest.mark.parametrize("activation", [None, "tanh", "silu"])
def test_density_draws_and_position_score(activation):
    cfg = spec(activation)
    center = np.array([0., 0., 0., -.1, .15, .05])
    scale = np.array([2., 3., .6, .5, .7, .2])
    base = VelocityMixture(cfg, center, scale)
    q = np.array([.7, 1.2, 1.4])
    v = np.array([-.5, .3, .4])

    def reference(q):
        X, Y, Z = q + cfg["observer"]
        c, s = np.array([X, Y]) / np.hypot(X, Y)
        rot = np.array([[c,s,0], [-s,c,0], [0,0,1]])
        std = .02 + np.logaddexp(0, [-.5,.3,-.9])
        L = np.array([[1.,0,0],[.2,1.,0],[-.1+.4*Z,.3,1.]])
        mu = np.array([.1,-2.,.05])
        if activation is not None:
            r = (np.hypot(X,Y)-8.)/2
            a = 4*np.arctan2(-Y,-X)
            u = .3*r-.2*a+.4*Z+.1
            h = u/(1+np.exp(-u)) if activation == "silu" else np.tanh(u)
            diag = .02 + np.logaddexp(0, np.array([-.5,.3,-.9])+h*np.array([.1,.02,-.04]))
            np.fill_diagonal(L, diag)
            L[np.tril_indices(3,-1)] += h*np.array([.06,-.04,.05])
            mu += h*np.array([.12,-.04,.03])
        else:
            L *= (std/np.linalg.norm(L,axis=1))[:,None]
        mean = rot.T @ mu - cfg["observer_v"]
        cov = rot.T @ L @ L.T @ rot
        return mean, cov

    def lp(q):
        return base.log_prob((v-center[3:])/scale[3:], q/scale[:3]) - np.log(scale[3:]).sum()
    def exact(q):
        return multivariate_normal.logpdf(v, *reference(q))
    np.testing.assert_allclose(lp(q), exact(q), atol=3e-6)
    eps = np.eye(3)*1e-4
    np.testing.assert_allclose(jax.grad(lp)(jnp.asarray(q)),
                               [(exact(q+e)-exact(q-e))/2e-4 for e in eps], atol=2e-5)
    draws = base.sample(jax.random.key(3), (16384,), condition=q/scale[:3])*scale[3:] + center[3:]
    mean, cov = reference(q)
    np.testing.assert_allclose(draws.mean(0), mean, atol=.02)
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=.025)


@pytest.mark.parametrize("activation", ["tanh", "silu"])
def test_train_reload_and_stitch(tmp_path, activation):
    rng = np.random.default_rng(4)
    eta = rng.normal(size=(128, 6)).astype("f4")
    block = dict(loss_opts=dict(kinetic_reg=0., jacobian_reg=0., sb_constant=0.),
                 lr_opts=dict(type="CosineAnnealing", init=.0003, lr_factor=.01,
                              num_cycles=1, decay_factor=.5, warmup_epochs=0),
                 n_epochs=1, batch_size=32,
                 vector_field_opts=dict(type="FourierTimeResMLP", width=8, depth=1, time_embedding_dim=4))
    path = tmp_path / "vel"
    cfg = spec(activation)
    model, history = fit_all.train_flow_conditional(dict(eta=eta, weights=np.ones(128)), str(path),
        training_method="FlowMatching", components=("conditional_velocity",), velocity_base=cfg,
        spatial_flow_opts=block.copy(), conditional_velocity_flow_opts=block.copy())
    assert np.isfinite(history["val_vel"]).all()
    loaded = fit_all.load_flow(path)
    out = tmp_path / "stitched"
    ConditionalPhaseSpaceFlow.from_components(loaded, loaded, str(out)).save()
    stitched = fit_all.load_flow(out)
    lp = model.log_prob_velocity_given_position(eta[:3])
    assert np.isfinite(lp).all()
    np.testing.assert_allclose(stitched.log_prob_velocity_given_position(eta[:3]), lp)
    assert np.isfinite(stitched.sample_velocity_given_position(jax.random.key(1), eta[:3,:3])).all()
