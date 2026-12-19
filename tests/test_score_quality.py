"""The Hyvärinen score-quality estimator against densities whose scores are known. CPU, seconds.

The identity it rests on: for stars drawn from p, the mean of 1/2 |grad ln q|^2 + lap ln q
equals 1/2 E|grad ln q - grad ln p|^2 - 1/2 E|grad ln p|^2 (module docstring). A wrong
sign, a missing Laplacian term, or a window without its grad w . S term each break it.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deeppot import score_quality as sq


class Gaussians:
    """A stand-in for a flow: p(v | x) = N(A x, diag(sig_v^2)), n(x) = N(0, diag(sig_x^2))."""

    def __init__(self, A, sig_v, sig_x):
        self.A, self.sig_v, self.sig_x = jnp.asarray(A), jnp.asarray(sig_v), jnp.asarray(sig_x)

    def log_prob_velocity_given_position(self, eta, theta=None):
        x, v = eta[:3], eta[3:]
        z = (v - self.A @ x) / self.sig_v
        return -0.5 * jnp.sum(z ** 2) - jnp.sum(jnp.log(self.sig_v)) - 1.5 * jnp.log(2 * jnp.pi)

    def log_prob_position(self, x, theta=None):
        z = x / self.sig_x
        return -0.5 * jnp.sum(z ** 2) - jnp.sum(jnp.log(self.sig_x)) - 1.5 * jnp.log(2 * jnp.pi)

    def sample(self, n, rng):
        x = rng.normal(size=(n, 3)) * np.asarray(self.sig_x)
        v = x @ np.asarray(self.A).T + rng.normal(size=(n, 3)) * np.asarray(self.sig_v)
        return np.concatenate([x, v], axis=1)

    def scores(self, eta):
        """True d ln f / d eta for f = n(x) p(v | x), by autodiff."""
        f = lambda e: self.log_prob_position(e[:3]) + self.log_prob_velocity_given_position(e)
        return np.asarray(jax.vmap(jax.grad(f))(jnp.asarray(eta)))


def _terms_without_ode(model, eta, spatial):
    """`score_terms` for the stand-in (no ODE, no adjoint): the same jitted derivative code."""
    fn = sq._terms_fn(model, "velocity")
    out = np.asarray(fn(model, jnp.asarray(eta), None), np.float64)
    res = dict(lnp=out[:, 0], s=out[:, 1:7], hdiag=out[:, 7:13])
    fn_n = sq._terms_fn(spatial, "spatial")
    outn = np.asarray(fn_n(spatial, jnp.asarray(eta[:, :3]), None), np.float64)
    res.update(lnn=outn[:, 0], g=outn[:, 1:4], hdiag_n=outn[:, 4:7])
    return res


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    truth = Gaussians(A=[[0.3, 0, 0], [0, -0.2, 0.1], [0.05, 0, 0.4]], sig_v=[1.0, 0.8, 1.2], sig_x=[1.0, 1.0, 0.5])
    model = Gaussians(A=[[0.2, 0.1, 0], [0, -0.3, 0.1], [0.0, 0, 0.5]], sig_v=[1.1, 0.7, 1.0], sig_x=[1.0, 1.0, 0.5])
    eta = truth.sample(40000, rng).astype(np.float32)
    w = np.ones(len(eta))
    return truth, model, eta, w


def test_velocity_term_is_the_fisher_divergence_up_to_the_truth_constant(setup):
    truth, model, eta, w = setup
    terms = _terms_without_ode(model, eta, spatial=model)
    ps = sq.per_star(terms, eta[:, :3])
    lhs, se = sq.ratio_mean(ps["c_v"], w, ps["win"])
    s_q, s_p = terms["s"][:, 3:], truth.scores(eta)[:, 3:]
    rhs = 0.5 * np.mean(np.sum((s_q - s_p) ** 2, axis=1)) - 0.5 * np.mean(np.sum(s_p ** 2, axis=1))
    assert lhs == pytest.approx(rhs, abs=4 * se + 0.01)
    assert np.mean(np.sum((s_q - s_p) ** 2, axis=1)) > 0.05     # the two models do differ


def test_position_term_with_a_window_matches_the_windowed_fisher_divergence(setup):
    truth, model, eta, w = setup
    # The model's n(x) is the truth's, so S - S_true is the conditional's x-score error alone.
    terms = _terms_without_ode(model, eta, spatial=model)
    R = 2.5
    ps = sq.per_star(terms, eta[:, :3], window_kpc=R)
    lhs, se = sq.ratio_mean(ps["c_x"], w, ps["win"])
    S_q = terms["s"][:, :3] + terms["g"]
    S_p = truth.scores(eta)[:, :3]
    win, _ = sq.window(eta[:, :3], R)
    rhs = (0.5 * np.sum(win * np.sum((S_q - S_p) ** 2, axis=1)) - 0.5 * np.sum(win * np.sum(S_p ** 2, axis=1))) / np.sum(win)
    assert lhs == pytest.approx(rhs, abs=4 * se + 0.01)
    # Without the grad w . S term the identity fails: the window is not a mere reweighting.
    wrong = np.sum(ps["win"] * (0.5 * np.sum(S_q ** 2, axis=1) + np.sum(terms["hdiag"][:, :3], axis=1)
                                + np.sum(terms["hdiag_n"], axis=1))) / np.sum(ps["win"])
    assert abs(wrong - rhs) > 10 * se


def test_paired_difference_ranks_the_closer_model_first(setup):
    truth, model, eta, w = setup
    closer = Gaussians(A=[[0.28, 0.02, 0], [0, -0.22, 0.1], [0.04, 0, 0.42]], sig_v=[1.02, 0.8, 1.15], sig_x=[1.0, 1.0, 0.5])
    a = sq.per_star(_terms_without_ode(model, eta, model), eta[:, :3])
    b = sq.per_star(_terms_without_ode(closer, eta, closer), eta[:, :3])
    d, se = sq.paired(a["c_v"], b["c_v"], w)
    assert d > 5 * se                                    # `model` is worse, significantly
    # And the truth itself scores lowest of all.
    t = sq.per_star(_terms_without_ode(truth, eta, truth), eta[:, :3])
    assert sq.paired(b["c_v"], t["c_v"], w)[0] > 0


def test_window_and_ratio_mean_edge_cases():
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0]])
    w, gw = sq.window(x, 2.0)
    assert w[0] == 1.0 and w[2] == 0.0 and 0 < w[1] < 1
    np.testing.assert_allclose(gw[1], [-4 * 0.75 * 1.0 / 4, 0, 0])
    assert gw[2].tolist() == [0, 0, 0]
    w1, gw1 = sq.window(x, None)
    assert w1.tolist() == [1, 1, 1] and not gw1.any()
    # With unit window and weights the mean and error are those of flow_search.paired_delta.
    from deeppot.flow_search import paired_delta
    rng = np.random.default_rng(1)
    c, wt = rng.normal(size=100), rng.uniform(0.5, 2, 100)
    m, e = sq.ratio_mean(c, wt)
    d, de = paired_delta(np.zeros(100), c, wt)
    assert m == pytest.approx(d) and e == pytest.approx(de)
    # NaN rows (a stalled solve) are dropped, not propagated.
    c[3] = np.nan
    assert np.isfinite(sq.ratio_mean(c, wt)[0])


def test_save_and_load_round_trip(tmp_path):
    res = dict(eta=np.zeros((4, 6), np.float32), weights=np.ones(4, np.float32), lnp=np.zeros(4), s=np.zeros((4, 6)),
               hdiag=np.zeros((4, 6)), c_v=np.zeros(4), win=np.ones(4), fisher_v=1.5, fisher_v_se=0.1, nll=0.7,
               n_rows=4, n_slow=0, rate=10.0, seconds=1.0, window_kpc=None)
    sq.save(tmp_path / "a.npz", res, rows_fingerprint="abc")
    back = sq.load(tmp_path / "a.npz")
    assert back["fisher_v"] == 1.5 and back["rows_fingerprint"] == "abc" and back["c_v"].shape == (4,)
    assert "c_x" not in back and back["window_kpc"] is None


def test_gradient_only_terms_match_the_hessian_path(setup):
    truth, model, eta, w = setup
    e = jnp.asarray(eta[:256])
    full = np.asarray(sq._terms_fn(model, "velocity", hessian=True)(model, e, None))
    grad = np.asarray(sq._terms_fn(model, "velocity", hessian=False)(model, e, None))
    assert grad.shape == (256, 7)
    np.testing.assert_allclose(grad, full[:, :7], rtol=1e-5, atol=1e-5)


def test_residuals_are_the_library_cbe_residual_and_skip_stalled_rows(tmp_path):
    from deeppot import potential as P
    model = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params={"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]},
                             frameshift_params={"omega": -0.4, "r0": 8.277},
                             selection_function_params={"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]})
    rng = np.random.default_rng(2)
    eta, s = rng.normal(size=(300, 6)).astype("f4"), rng.normal(size=(300, 6))
    s[7] = np.nan                                         # a stalled solve
    r = sq.residuals(model, eta, s, batch_size=64)
    ok = np.isfinite(s).all(axis=1)
    np.testing.assert_allclose(r[ok], P.cbe_residual(model, eta[ok, :3], eta[ok, 3:], s[ok, :3].astype("f4"),
                                                     s[ok, 3:].astype("f4")), rtol=1e-5, atol=1e-6)
    assert np.isnan(r[7])
    m, e = sq.cbe_summary(r, np.ones(300))
    assert m == pytest.approx(np.mean(np.abs(r[ok]))) and e > 0


def test_force_term_and_cbe_rel_do_not_reward_a_smaller_score(tmp_path):
    from deeppot import potential as P
    mk = lambda sel: P.PotentialModel(jax.random.key(1), str(tmp_path), phi_params={"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]},
                                      frameshift_params={"omega": -0.4, "r0": 8.277}, selection_function_params=sel)
    rng = np.random.default_rng(3)
    eta, s = rng.normal(size=(300, 6)).astype("f4"), rng.normal(size=(300, 6)).astype("f4")
    q, p = jnp.asarray(eta[:, :3]), jnp.asarray(eta[:, 3:])
    wt = np.ones(300)
    for sel in (None, {"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]}):
        model = mk(sel)
        dphi, _ = jax.vmap(P.calc_phi_derivatives, in_axes=(None, 0))(model.phi_model, q)
        _, w = model.frameshift_model(q, p)
        F = sq.force_term(model, eta, s, batch_size=64)
        np.testing.assert_allclose(F, np.sum(np.asarray(dphi + w) * s[:, 3:], axis=1), rtol=1e-4, atol=1e-5)
    # Without a ln n term R is linear in the score: a third of the score gives a third of mean |R| and the same rel R.
    model = mk(None)
    R, Rl = sq.residuals(model, eta, s), sq.residuals(model, eta, s / 3)
    assert sq.cbe_summary(Rl, wt)[0] == pytest.approx(sq.cbe_summary(R, wt)[0] / 3, rel=1e-4)
    assert sq.cbe_rel(Rl, sq.force_term(model, eta, s / 3), wt) == pytest.approx(sq.cbe_rel(R, sq.force_term(model, eta, s), wt), rel=1e-4)
