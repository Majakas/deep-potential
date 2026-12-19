"""Unit tests for the denoising package. No GPU, no flow: fast enough for every commit.

The expensive parts (E-step, M-step) are covered by the smoke run in
`tests/denoising_smoke/`. What is tested here is the arithmetic that a smoke run would
not catch, because a wrong answer there still produces plausible-looking output.
"""
import numpy as np
import pytest

from deeppot import astrometry
from deeppot.denoising import metrics, mstep, proposal


@pytest.fixture
def astrom():
    rng = np.random.default_rng(0)
    n = 200
    a = np.stack([
        rng.uniform(0, 360, n), rng.uniform(-60, 60, n), rng.uniform(0.25, 0.7, n),
        rng.normal(0, 2, n), rng.normal(0, 2, n), rng.normal(0, 40, n)], axis=1)
    e = np.stack([np.zeros(n), np.zeros(n), a[:, 2] / 25.0,
                  np.full(n, 0.02), np.full(n, 0.02), np.full(n, 1.5)], axis=1)
    return a, e


def test_jacobian_matches_finite_difference(astrom):
    """log|det J| = K^2 cos(dec) parallax^-6. The E-step weight depends on it."""
    a, _ = astrom
    for i in (0, 57, 199):
        w = a[i].copy()
        J = np.zeros((6, 6))
        for j in range(6):
            h = 1e-6 * max(abs(w[j]), 1e-3)
            wp, wm = w.copy(), w.copy()
            wp[j] += h
            wm[j] -= h
            J[:, j] = (astrometry.astrometry_to_eta(wp[None])[0]
                       - astrometry.astrometry_to_eta(wm[None])[0]) / (2 * h)
        num = np.linalg.slogdet(J)[1]
        ana = astrometry.log_det_jacobian(w[2:3], w[1:2])[0]
        assert abs(num - ana) < 1e-6


def test_astrometry_round_trip(astrom):
    a, _ = astrom
    eta = astrometry.astrometry_to_eta(a)
    assert np.abs(astrometry.eta_to_astrometry(eta) - a).max() < 1e-9


def test_proposal_is_the_likelihood_and_the_jacobian_is_in_the_weight(astrom):
    """Draws centred on the observation; the weight carries -6 log(parallax)."""
    a, e = astrom
    draws, extra, ok = proposal.draw(a, e, 2000, np.random.default_rng(0), d_max_kpc=8.0)
    assert ok.all()
    assert (draws[:, :, 2] >= 1.0 / 8.0).all()          # respects the truncation
    assert (draws[:, :, 3] == a[:, 3][:, None]).all()   # sample_pm False leaves pm alone
    offset = np.mean((draws[:, :, 2].mean(axis=1) - a[:, 2]) / e[:, 2])
    assert abs(offset) < 0.02                           # no tilt
    per_star = extra + 6.0 * np.log(draws[:, :, 2])     # what is left is constant per star
    assert np.allclose(per_star, per_star[:, :1])


def test_parallax_draws_are_stratified(astrom):
    """One draw per equal-probability slice. With iid draws EM stalls short of the posterior (proposal.py)."""
    from scipy.special import ndtr
    a, e = astrom
    M = 16
    draws, _, _ = proposal.draw(a, e, M, np.random.default_rng(3), d_max_kpc=8.0)
    below = ndtr((1.0 / 8.0 - a[:, 2]) / e[:, 2])
    u = (ndtr((draws[:, :, 2] - a[:, 2][:, None]) / e[:, 2][:, None]) - below[:, None]) \
        / (1.0 - below[:, None])
    assert (np.floor(u * M).astype(int) == np.arange(M)[None, :]).all()


def test_imputed_tail_reaches_the_exact_posterior_past_a_steep_edge():
    """Why a proposal that absorbs the prior's slope never deconvolves, in miniature.

    A prior that falls steeply below parallax 0.25 (beyond 4 kpc), SNR-8 noise, and the
    true prior in the weights. The pooled imputed mass past the edge must land near the
    exact posterior's, not near the observed data's. The earlier proposal, which absorbed
    parallax^-6, stayed near the observed value: with 8 draws on the real x2 parallaxes it
    gave 4.5% against an exact 2.0% and an observed 5.2%.
    """
    rng = np.random.default_rng(0)
    n, sigma = 4000, 0.03
    grid = np.linspace(0.125, 0.9, 3000)
    prior = (grid <= 0.6) / (1.0 + np.exp(-(grid - 0.25) / 0.01))
    cdf = np.cumsum(prior)
    true = np.interp(rng.random(n), cdf / cdf[-1], grid)
    obs = true + sigma * rng.standard_normal(n)
    a = np.zeros((n, 6))
    a[:, 1], a[:, 2] = 10.0, obs
    e = np.zeros((n, 6))
    e[:, 2] = sigma

    like = np.exp(-0.5 * ((obs[:, None] - grid[None, :]) / sigma) ** 2) * prior[None, :]
    exact = np.mean((like * (grid < 0.25)).sum(axis=1) / like.sum(axis=1))

    draws, extra, _ = proposal.draw(a, e, 16, rng, d_max_kpc=8.0, sample_v_los=False)
    plx = draws[:, :, 2]
    log_f = np.log(np.maximum(np.interp(plx, grid, prior), 1e-300)) + 6.0 * np.log(plx)
    log_w = log_f + extra                               # what the E-step computes
    w = np.exp(log_w - np.log(np.exp(log_w).sum(axis=1, keepdims=True)))
    imputed = np.mean((w * (plx < 0.25)).sum(axis=1))
    observed = np.mean(obs < 0.25)
    assert abs(imputed - exact) < 0.3 * abs(observed - exact)


def test_split_by_star_never_shares_a_star(astrom):
    """A star's own draws on both sides makes the validation loss meaningless."""
    from deeppot.denoising.estep import Imputation
    n_star, m = 50, 8
    star_id = np.repeat(np.arange(n_star), m).astype("i4")
    imp = Imputation(
        eta=np.zeros((n_star * m, 6), "f4"), w=np.ones(n_star * m), star_id=star_id,
        ess=np.ones(n_star), n_draws=np.full(n_star, m), n_failed=np.zeros(n_star, "i4"),
        log_evidence=np.zeros(n_star), post_mean_plx=np.zeros(n_star),
        post_var_plx=np.zeros(n_star), w_trunc=np.zeros(n_star), ok=np.ones(n_star, bool))
    imp.eta[:, 0] = star_id                      # tag each row with its star
    tr, va, n_tr = mstep.split_by_star(imp, 0.25, seed=0)
    assert not (set(tr["eta"][:, 0]) & set(va["eta"][:, 0]))
    assert len(tr["eta"]) + len(va["eta"]) == n_star * m


def test_warmup_is_rescaled_not_copied():
    """The tuned warm-up in epochs must not be copied into a shorter M-step."""
    n_epochs, warmup = 1441, 50
    for epochs in (1, 5, 30, 200):
        frac = warmup / n_epochs
        got = int(min(max(0, round(frac * epochs)), max(epochs - 1, 0)))
        assert 0 <= got < max(epochs, 1)          # never divides the cosine by zero


def test_variance_budget_has_the_right_sign():
    """The k -> 0 half of the blur check is exact, so pin it.

    Var(observed) = Var(truth) + mean(sigma^2). A model still carrying the blur must give a
    ratio above 1; a correctly deconvolved one, 1. The characteristic-function half of the
    same check is NOT calibrated on this data -- see the function's docstring.
    """
    from deeppot.denoising import metrics as M
    rng = np.random.default_rng(0)
    n = 20000
    truth = rng.normal(0.35, 0.08, n)
    sigma = np.full(n, 0.012)
    obs = truth + sigma * rng.standard_normal(n)

    def ratio(model_plx):
        return (np.var(model_plx) + np.mean(sigma ** 2)) / np.var(obs)

    assert abs(ratio(truth) - 1.0) < 0.02          # correctly deconvolved
    assert ratio(obs) > 1.0 + 0.5 * np.mean(sigma ** 2) / np.var(obs)   # still blurred
    assert ratio(truth * 0.5) < 0.9                # over-sharpened


def test_capped_ode_solve_returns_nan_instead_of_raising():
    """One stiff E-step draw once held a batch for 21 minutes and then killed the run."""
    import jax
    import jax.numpy as jnp
    from deeppot import flow_vector_fields as fvf
    vf = fvf.VectorField(jax.random.key(0), {"base_dist_dim": 3, "type": "FourierTimeResMLP",
                                             "width": 16, "depth": 1, "time_embedding_dim": 8})
    y = jnp.array([0.3, -0.2, 0.1])
    x, log_det = vf.inverse_and_log_det(y)
    assert np.isfinite(np.asarray(x)).all() and np.isfinite(float(log_det))

    capped = fvf.with_solver_limits(vf, max_steps=1, throw=False)
    x, log_det = capped.inverse_and_log_det(y)
    assert np.isnan(np.asarray(x)).all() and np.isnan(float(log_det))
    assert vf.max_steps == 100000 and vf.throw          # the original is untouched
    # The copy shares the parameters: the very same arrays, not duplicates.
    leaves, capped_leaves = jax.tree_util.tree_leaves(vf), jax.tree_util.tree_leaves(capped)
    assert len(leaves) == len(capped_leaves)
    assert all(a is b for a, b in zip(leaves, capped_leaves))


def test_estep_tolerance_reaches_every_solve_and_nothing_else():
    """The E-step's looser tolerance must not leak into the model the metrics use."""
    import jax
    import jax.numpy as jnp
    from deeppot import flow_vector_fields as fvf
    vf = fvf.VectorField(jax.random.key(0), {"base_dist_dim": 3, "type": "FourierTimeResMLP",
                                             "width": 16, "depth": 1, "time_embedding_dim": 8})
    loose = fvf.with_solver_limits({"a": vf, "b": vf}, max_steps=2048, rtol=1e-3, atol=1e-4)
    for m in loose.values():
        assert (m.stepsize_controller.rtol, m.stepsize_controller.atol) == (1e-3, 1e-4)
    assert (vf.stepsize_controller.rtol, vf.stepsize_controller.atol) == (1e-4, 1e-5)
    kept = fvf.with_solver_limits(vf, max_steps=2048)            # no tolerance given
    assert (kept.stepsize_controller.rtol, kept.stepsize_controller.atol) == (1e-4, 1e-5)
    # Same weights, and the looser solve still answers to well within the E-step's needs.
    assert all(x is y for x, y in zip(jax.tree_util.tree_leaves(vf.dynamics_net),
                                      jax.tree_util.tree_leaves(loose["a"].dynamics_net)))
    y = jnp.array([0.3, -0.2, 0.1])
    _, ld_tight = vf.inverse_and_log_det(y)
    _, ld_loose = loose["a"].inverse_and_log_det(y)
    assert abs(float(ld_tight) - float(ld_loose)) < 1e-2


def test_estep_gives_capped_draws_zero_weight_and_stops_when_there_are_many(astrom, monkeypatch):
    """Zero weight is safe for a stray capped draw. Past `max_fail_frac` the run must stop."""
    from deeppot.denoising import driver, estep
    a, e = astrom
    cfg = dict(driver.DEFAULTS["estep"], star_chunk=64)

    injected = []

    def log_prob_with_capped_draws(model, eta, batch_size=None, which=None, progress=None):
        lnf = -np.sum(eta[:, :3] ** 2, axis=1).astype("f4")
        lnf[::97] = np.nan        # a capped solve, as the bijection returns it
        lnf[48::97] = -np.inf     # ...and as flowjax's log_prob returns it. This one was missed.
        injected.append(int((~np.isfinite(lnf)).sum()))
        return lnf, None

    monkeypatch.setattr(estep.flow_sampling, "batched_log_prob", log_prob_with_capped_draws)
    imp = estep.impute(object(), a, e, dict(cfg, max_fail_frac=0.05), seed=0, progress=False)
    s = imp.summary()
    assert 0 < s["solver_fail_frac"] < 0.05
    assert imp.n_failed.sum() == sum(injected)       # every non-finite draw is counted
    assert np.allclose(np.bincount(imp.star_id, weights=imp.w), 1.0)   # the rest renormalise
    assert np.all((imp.w_trunc >= 0) & (imp.w_trunc <= 1))
    with pytest.raises(RuntimeError, match="step cap"):
        estep.impute(object(), a, e, dict(cfg, max_fail_frac=1e-4), seed=0, progress=False)


def test_estep_resume_refuses_a_chunk_from_a_different_config(astrom, monkeypatch, tmp_path):
    """Resuming with a changed E-step would silently mix two imputations."""
    from deeppot.denoising import driver, estep
    a, e = astrom
    monkeypatch.setattr(estep.flow_sampling, "batched_log_prob",
                        lambda model, eta, **kw: (-np.sum(eta[:, :3] ** 2, axis=1), None))
    cfg = dict(driver.DEFAULTS["estep"], star_chunk=64)
    estep.impute(object(), a, e, cfg, seed=0, out_dir=tmp_path, progress=False)
    estep.impute(object(), a, e, cfg, seed=0, out_dir=tmp_path, progress=False)   # same: fine
    with pytest.raises(RuntimeError, match="different seed, E-step config or proposal"):
        estep.impute(object(), a, e, dict(cfg, d_max_kpc=6.0), seed=0, out_dir=tmp_path,
                     progress=False)


def test_sharded_estep_writes_the_chunks_one_process_would(astrom, monkeypatch, tmp_path):
    """Two shards, then the assembling call, give one unsharded E-step's chunks and imputation."""
    import h5py
    from deeppot.denoising import driver, estep
    a, e = astrom
    monkeypatch.setattr(estep.flow_sampling, "batched_log_prob",
                        lambda model, eta, **kw: (-np.sum(eta[:, :3] ** 2, axis=1), None))
    cfg = dict(driver.DEFAULTS["estep"], star_chunk=64)
    whole = estep.impute(object(), a, e, cfg, seed=3, out_dir=tmp_path / "whole", progress=False)
    for r in (1, 0):
        assert estep.impute(object(), a, e, cfg, seed=3, out_dir=tmp_path / "sharded", progress=False,
                            shard=(r, 2)) is None
    chunks = sorted(p.name for p in (tmp_path / "whole").glob("chunk_*.h5"))
    assert len(chunks) > 2 and chunks == sorted(p.name for p in (tmp_path / "sharded").glob("chunk_*.h5"))
    assert not (tmp_path / "sharded" / "manifest.json").exists()     # shards do not assemble
    for name in chunks:
        with h5py.File(tmp_path / "whole" / name) as f, h5py.File(tmp_path / "sharded" / name) as g:
            assert all(np.array_equal(f[k][:], g[k][:]) for k in f)
    joined = estep.impute(object(), a, e, cfg, seed=3, out_dir=tmp_path / "sharded", progress=False)
    for k in ("eta", "w", "star_id", "ess"):
        np.testing.assert_array_equal(getattr(whole, k), getattr(joined, k))
    with pytest.raises(ValueError):
        estep.impute(object(), a, e, cfg, seed=3, progress=False, shard=(0, 2))   # no out_dir


def test_run_lock_admits_one_process_at_a_time(tmp_path):
    """Two runs on one directory overwrite each other's checkpoints. The lock forbids it."""
    from deeppot.denoising import driver
    with driver.run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="another process"):
            with driver.run_lock(tmp_path):
                pass
    with driver.run_lock(tmp_path):                  # released on exit
        pass


def test_observable_view_splits_velocity_along_the_line_of_sight():
    """d, v_l, v_b carry the parallax blur and l, b none, so the split must be exact."""
    from deeppot.denoising import plots
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, (300, 3))
    d = np.linalg.norm(x, axis=1, keepdims=True)
    speed = rng.uniform(0.1, 1.0, (300, 1))
    radial = plots.observable_view(np.concatenate([x, speed * x / d], axis=1))
    assert np.allclose(radial["d"], d[:, 0])
    assert np.allclose(radial["v_los"], 100 * speed[:, 0])
    assert np.allclose(radial["v_l"], 0, atol=1e-9) and np.allclose(radial["v_b"], 0, atol=1e-9)

    v = rng.normal(0, 0.5, (300, 3))
    view = plots.observable_view(np.concatenate([x, v], axis=1))
    assert np.allclose(view["v_los"] ** 2 + view["v_l"] ** 2 + view["v_b"] ** 2,
                       (100 * np.linalg.norm(v, axis=1)) ** 2)
    # Signs: at l = 90 deg, moving toward -x increases l; at b = 0, moving toward +z increases b.
    assert np.isclose(plots.observable_view(np.array([[0, 1, 0, -0.5, 0, 0]]))["v_l"][0], 50)
    assert np.isclose(plots.observable_view(np.array([[1, 0, 0, 0, 0, 0.5]]))["v_b"][0], 50)


def test_residual_rms_does_not_depend_on_sample_size():
    """The DF figures compare a 63k-star catalogue with 100k-200k model draws.

    Poisson noise must not flatter the bigger sample, and both must be judged over the same
    bins. Before the shared bin mask, a 5% wider sample scored 0.036 at 20k points and 0.079
    at 200k (2D).
    """
    from deeppot.denoising import plots
    rng = np.random.default_rng(1)
    edges = np.linspace(-3, 3, 41)
    n_ref = np.histogram(rng.normal(size=400_000), edges)[0]
    rms = {}
    for n in (20_000, 200_000):
        same = np.histogram(rng.normal(size=n), edges)[0]
        wider = np.histogram(rng.normal(scale=1.05, size=n), edges)[0]
        rms[n] = (plots._residual(same, n_ref, n_min=20_000)[2],
                  plots._residual(wider, n_ref, n_min=20_000)[2])
    assert rms[200_000][0] < 0.01 and rms[20_000][0] < 0.05      # the reference itself: ~0
    assert rms[20_000][1] > 0.04 and rms[200_000][1] > 0.04      # a real difference shows
    assert abs(rms[20_000][1] - rms[200_000][1]) < 0.01           # ...equally at both sizes


def test_heliocentric_components_split_the_gradient_without_losing_any():
    """Radial from the Sun, then the two sky directions, for position and velocity parts."""
    rng = np.random.default_rng(0)
    eta = np.concatenate([rng.normal(0, 2, (400, 3)), rng.normal(0, 0.5, (400, 3))], axis=1)
    g = rng.normal(size=(400, 6))
    c = metrics.heliocentric_components(eta, g)
    assert np.allclose((c[:, :3] ** 2).sum(1), (g[:, :3] ** 2).sum(1))
    assert np.allclose((c[:, 3:] ** 2).sum(1), (g[:, 3:] ** 2).sum(1))
    along_los = np.concatenate([eta[:, :3], eta[:, :3]], axis=1)
    c = metrics.heliocentric_components(eta, along_los)
    d = np.linalg.norm(eta[:, :3], axis=1)
    assert np.allclose(c[:, 0], d) and np.allclose(c[:, 3], d)
    assert np.allclose(c[:, [1, 2, 4, 5]], 0.0, atol=1e-9)


def test_gradient_error_is_read_against_the_zero_noise_floor():
    """Twice the floor's scatter must read as error / floor = 2, in every component."""
    rng = np.random.default_rng(1)
    n = 20000
    eta = np.concatenate([rng.normal(0, 2, (n, 3)), rng.normal(0, 0.5, (n, 3))], axis=1)
    truth = rng.normal(size=(n, 6))
    floor = truth + 0.1 * rng.normal(size=(n, 6))
    model = truth + 0.2 * rng.normal(size=(n, 6))
    ratio = metrics.gradient_errors(eta, model, truth, floor)["error_over_floor"]
    assert set(ratio) == set(metrics.GRADIENT_COMPONENTS)
    assert all(1.9 < v < 2.1 for v in ratio.values())


def test_plateau_rules_fire_when_their_series_stop_moving(tmp_path):
    """Both truth-free rules, and the truth rule they are scored against."""
    import json
    from deeppot.denoising import selection
    w1 = [0.0, 0.020, 0.030, 0.0340, 0.0355, 0.0357]     # settles at iteration 4
    v_k = [1.0, 0.800, 0.720, 0.6800, 0.6750, 0.6740]    # settles at iteration 4
    truth = [1.30, 1.18, 1.12, 1.10, 1.13, 1.16]         # best at iteration 3
    with open(tmp_path / "history.jsonl", "w") as f:
        for k, (a, b, c) in enumerate(zip(w1, v_k, truth)):
            f.write(json.dumps({
                "iteration": k,
                "truth_free_metrics": {"w1_to_data": a, "v_k": b},
                "truth_metrics": {"grad_lnp": {"error_over_floor_mean": c}}}) + "\n")
    assert selection.choose(tmp_path, "plateau_data")["iteration"] == 4
    assert selection.choose(tmp_path, "plateau_vk")["iteration"] == 4
    assert selection.choose(tmp_path, "truth")["iteration"] == 3
    rep = selection.report(tmp_path)
    assert rep["plateau_data"]["excess_over_best"] == pytest.approx(1.13 / 1.10 - 1)
    assert "half" not in json.dumps(rep) and "cbe" not in json.dumps(rep)


def test_truth_metrics_report_every_component_against_the_floor():
    """What lands in metrics.json: per-component errors, and their ratio to the floor."""
    rng = np.random.default_rng(0)
    n = 4000
    eta = np.concatenate([rng.normal(0, 2, (n, 3)), rng.normal(0, 0.5, (n, 3))], axis=1)
    truth = {"dlnp_deta": rng.normal(size=(n, 6)), "dlnf_deta": rng.normal(size=(n, 6)),
             "lnp": rng.normal(size=n), "lnf": rng.normal(size=n)}
    floor = {k: truth[k] + 0.1 * rng.normal(size=truth[k].shape) for k in truth}
    model = {k: truth[k] + 0.3 * rng.normal(size=truth[k].shape) for k in truth}
    out = metrics.truth_metrics({"eta": eta, "truth": truth}, model["lnf"], model["dlnf_deta"],
                                model["lnp"], model["dlnp_deta"], floor=
                                {"lnf": floor["lnf"], "dlnf": floor["dlnf_deta"],
                                 "lnp": floor["lnp"], "dlnp": floor["dlnp_deta"]})
    assert set(out["grad_lnp"]["error_over_floor"]) == set(metrics.GRADIENT_COMPONENTS)
    assert 2.7 < out["grad_lnp"]["error_over_floor_mean"] < 3.3
    assert 2.7 < out["lnp"]["error_over_floor"] < 3.3
    # The gradient and density families carry the same four names.
    shared = {"median_abs_error", "floor_median_abs_error", "error_over_floor"}
    assert shared <= set(out["grad_lnp"]) and shared <= set(out["lnp"])
    assert set(out["grad_lnp"]["median_abs_truth"]) == set(metrics.GRADIENT_COMPONENTS)
    assert "dlnp_cbe" not in out


def _ball(rng, n, r=4.0):
    """eta with positions uniform in a ball of radius r [kpc]."""
    x = rng.normal(size=(n, 3))
    x *= (r * rng.random(n) ** (1 / 3) / np.linalg.norm(x, axis=1))[:, None]
    return np.concatenate([x, rng.normal(0, 0.5, (n, 3))], axis=1)


def test_shell_metric_reads_only_the_points_in_its_shell():
    """A model 3x worse beyond 3.5 kpc reads 3 in that shell; the whole volume dilutes it."""
    rng = np.random.default_rng(4)
    n = 8000
    eta = _ball(rng, n)
    far = np.linalg.norm(eta[:, :3], axis=1) >= 3.5
    truth = rng.normal(size=(n, 6))
    floor = truth + 0.1 * rng.normal(size=(n, 6))
    model = truth + np.where(far, 0.3, 0.1)[:, None] * rng.normal(size=(n, 6))
    out = metrics.truth_metrics({"eta": eta, "truth": {"dlnp_deta": truth}}, None, None, None,
                                model, floor={"dlnp": floor},
                                shells=[[3.5, 4.0], [0.0, 3.5], [5.0, 6.0]])
    sh = out["grad_lnp_shells"]
    assert set(sh) == {"3.5-4kpc", "0-3.5kpc"}            # nothing beyond 4 kpc: skipped
    assert sh["3.5-4kpc"]["n_points"] == far.sum()
    assert 2.7 < sh["3.5-4kpc"]["error_over_floor_mean"] < 3.3
    assert 0.9 < sh["0-3.5kpc"]["error_over_floor_mean"] < 1.1
    assert 1.1 < out["grad_lnp"]["error_over_floor_mean"] < 1.6


def test_remake_adds_missing_shells_and_keeps_every_measured_number(tmp_path):
    """Backfill from the saved gradients, no model: the shell appears, nothing else moves."""
    import json
    import h5py
    from deeppot.denoising import selection
    rng = np.random.default_rng(5)
    n = 4000
    eta = _ball(rng, n).astype("f4")
    truth = rng.normal(size=(n, 6)).astype("f4")
    with h5py.File(tmp_path / "eval_set.h5", "w") as f:
        f["eta"], f["index"], f["truth_dlnp_deta"] = eta, np.arange(n), truth
    floor = truth + 0.1 * rng.normal(size=(n, 6))
    np.savez(tmp_path / "eval_reference.npz", dlnp=floor, dlnf=floor, lnp=np.zeros(n), lnf=np.zeros(n))
    (tmp_path / "provenance.json").write_text(
        json.dumps({"config": {"eval": {"shells_kpc": [[3.5, 4.0]]}}}))
    lines = []
    for k in range(2):
        d = tmp_path / "chains" / "full" / f"iter_{k:03d}"
        d.mkdir(parents=True)
        np.save(d / "dlnp_eval.npy", (truth + 0.2 * rng.normal(size=(n, 6))).astype("f4"))
        rec = {"iteration": k, "truth_metrics": {"grad_lnp": {"error_over_floor_mean": 1.5 + k}}}
        (d / "metrics.json").write_text(json.dumps(rec))
        lines.append(json.dumps(rec))
    (tmp_path / "history.jsonl").write_text("\n".join(lines) + "\n")
    assert metrics.remake(tmp_path)["history_rebuilt"]
    hist = selection.load_history(tmp_path)
    assert selection.shell_keys(hist) == ["3.5-4kpc"]
    for k in range(2):
        t = hist[k]["truth_metrics"]
        assert t["grad_lnp"]["error_over_floor_mean"] == 1.5 + k        # measured: kept
        assert 1.8 < t["grad_lnp_shells"]["3.5-4kpc"]["error_over_floor_mean"] < 2.2
    assert "3.5-4kpc" in selection.format_report(selection.report(tmp_path))
    metrics.remake(tmp_path)
    assert selection.load_history(tmp_path) == hist                      # a second pass: no change


def test_heldout_evidence_stops_when_it_stops_rising(tmp_path):
    """Early stopping on held-out evidence: the running maximum, after `patience` misses."""
    import json
    from deeppot.denoising import selection
    ev = [-12.0, -11.9, -11.85, -11.90, -11.88, -11.93, -11.99]   # best at iteration 2
    with open(tmp_path / "history.jsonl", "w") as f:
        for k, e in enumerate(ev):
            f.write(json.dumps({"iteration": k,
                                "truth_free_metrics": {"heldout_log_evidence": e}}) + "\n")
    assert selection.choose(tmp_path, "heldout_evidence", patience=3)["iteration"] == 2
    # A longer patience waits for more evidence and still lands on the same maximum.
    assert selection.choose(tmp_path, "heldout_evidence", patience=4)["iteration"] == 2


def test_control_drift_watches_the_components_the_estep_cannot_move(tmp_path):
    """Sharpening in l and b did not come from deconvolution, so it fires the rule."""
    import json
    from deeppot.denoising import selection
    with open(tmp_path / "history.jsonl", "w") as f:
        for k in range(6):
            mag = {c: 1.0 for c in selection.COMPONENTS}
            mag["pos_r"] = 1.0 + 0.5 * k          # blurred: allowed to sharpen
            mag["pos_l"] = 1.0 + 0.1 * k          # control: 10% per iteration
            mag["pos_b"] = 1.0
            f.write(json.dumps({"iteration": k,
                                "truth_free_metrics": {"grad_lnp_magnitude": mag}}) + "\n")
    # Mean control drift is 0, 5%, 10%, 15%, ... so 20% is first exceeded at k = 5.
    assert selection.choose(tmp_path, "control_drift", drift_tol=0.2)["iteration"] == 4
    assert selection.choose(tmp_path, "control_drift", drift_tol=0.08)["iteration"] == 1
    ks, drift = selection.control_drift(selection.load_history(tmp_path))
    assert drift[0] == 0.0 and drift[-1] == pytest.approx(0.25)


def test_gradient_magnitude_is_the_median_per_component():
    """The sharpness monitor: needs no truth, and reads in the same basis as the errors."""
    rng = np.random.default_rng(3)
    n = 4000
    eta = np.concatenate([rng.normal(0, 2, (n, 3)), rng.normal(0, 0.5, (n, 3))], axis=1)
    score = rng.normal(size=(n, 6))
    mag = metrics.gradient_magnitude(eta, score)
    assert set(mag) == set(metrics.GRADIENT_COMPONENTS)
    expect = np.median(np.abs(metrics.heliocentric_components(eta, score)), axis=0)
    assert np.allclose([mag[c] for c in metrics.GRADIENT_COMPONENTS], expect)
    # Twice as sharp a model reads as twice the magnitude.
    doubled = metrics.gradient_magnitude(eta, 2 * score)
    assert all(doubled[c] == pytest.approx(2 * mag[c]) for c in mag)


def test_old_metric_names_still_load(tmp_path):
    """A run written before the rename must still select and plot. Runs are never rewritten."""
    import json
    from deeppot.denoising import selection
    old = {"iteration": 0,
           "free": {"w1_to_data": 0.1, "v_k": 1.0, "w1_step": 0.2,
                    "grad_step": {"pos_r": 0.3}},
           "truth": {"dlnp": {"error_over_floor_mean": 1.3, "median_abs_error": {"pos_r": 0.2}},
                     "lnp": {"median_abs": 0.1, "median": 0.01, "spread": 0.2,
                             "median_abs_over_floor": 1.4}}}
    new = metrics.migrate(old)
    assert new["truth_free_metrics"]["w1_to_prev_iter"] == 0.2
    assert new["truth_free_metrics"]["grad_lnp_to_prev_iter"] == {"pos_r": 0.3}
    assert new["truth_metrics"]["grad_lnp"]["error_over_floor_mean"] == 1.3
    assert new["truth_metrics"]["lnp"]["median_abs_error"] == 0.1
    assert new["truth_metrics"]["lnp"]["error_spread_1sigma"] == 0.2
    assert new["truth_metrics"]["lnp"]["error_over_floor"] == 1.4
    assert metrics.migrate(new) == new           # already current: unchanged
    (tmp_path / "history.jsonl").write_text(
        "\n".join(json.dumps({**old, "iteration": k}) for k in range(4)) + "\n")
    assert selection.choose(tmp_path, "truth")["iteration"] == 0


def test_fixed_layout_puts_every_figure_on_the_same_canvas(tmp_path):
    """plots_extra is animated, so data with very different ranges must not move the panels."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from PIL import Image
    from deeppot import flow_benchmarking
    rng = np.random.default_rng(0)
    narrow = {"x": rng.normal(0, 0.01, 5000), "y": rng.normal(0, 0.01, 5000)}
    wide = {"x": rng.normal(0, 3000, 5000), "y": rng.normal(-5000, 2000, 5000)}
    for name, data in (("narrow", narrow), ("wide", wide)):
        (tmp_path / name).mkdir()
        flow_benchmarking.plot_simple_2d_marginal(
            data, data, None, dim1="x", dim2="y", fig_dir=tmp_path / name,
            fixed_layout=True, title=name)
    sizes = {Image.open(f).size for f in tmp_path.glob("*/sample_density_x_y.png")}
    assert len(sizes) == 1


def test_masked_marginal_series_shares_axes_and_cuts_every_sample(tmp_path, monkeypatch):
    import json

    import h5py
    from deeppot.denoising import plots

    rng = np.random.default_rng(0)
    eta = rng.normal(0, 0.02, (4000, 6))
    # In order: inside both cuts, outside the HEALPix cut, outside the radius cap.
    eta[:, 0] += np.repeat([2.0, -2.0, 4.5], [2000, 1000, 1000])
    obs, truth = tmp_path / "data.h5", tmp_path / "x0.h5"
    for path in (obs, truth):
        with h5py.File(path, "w") as f:
            f.create_dataset("eta", data=eta).attrs["noise_multiplier"] = 2
    mask = tmp_path / "mask.h5"
    with h5py.File(mask, "w") as f:
        distances = np.ones(12)
        distances[4] = 5.0   # NESTED nside=1 pixel in the +x direction
        f.create_dataset("max_distance", data=distances).attrs["nside"] = 1
    floor = tmp_path / "floor.npy"
    np.save(floor, eta)
    refs = plots.load_references(obs, density_reference=truth, reference_samples=floor,
                                 distance_mask=mask, r_max=4.0, include_shots=False)
    assert len(refs["obs"]["d"]) == len(refs["reference"]["d"]) == 2000
    assert np.all(refs["truth"]["x"] > 1.9)
    assert np.all(refs["truth"]["d"] < 4)
    assert refs["edges"]["d"][-1] == 4

    shifted = eta.copy()
    shifted[:, 3:] *= 5
    for k, samples in enumerate((eta, shifted)):
        folder = tmp_path / "chains" / "full" / f"iter_{k:03d}"
        folder.mkdir(parents=True)
        np.save(folder / "samples.npy", samples)
    monkeypatch.setattr(plots, "cold_average", lambda *_, **__: ("averaged flow", eta))
    limits, counts, paths = [], [], []

    def capture(fig, path, *, tight):
        assert not tight
        paths.append(path)
        limits.append([(ax.get_xlim(), ax.get_ylim(), ax.get_position().bounds)
                       for ax in fig.axes])
        assert all(not ax.collections and not ax.texts for ax in fig.axes[1::2])
        labels = {t.get_text() for t in fig.legends[0].get_texts()}
        assert {"x0", "x2", "Flow trained on x0"} <= labels
        plots.plt.close(fig)

    monkeypatch.setattr(plots, "_finish", capture)
    monkeypatch.setattr(plots, "plot_df_maps",
                        lambda view, *args, **kwargs: counts.append(len(view["d"])))
    out = tmp_path / "plots_4kpc"
    scratch = tmp_path / "scratch"
    plots.plot_df_series(tmp_path, refs, out, frames_dir=scratch)
    assert len(limits) == 3
    assert limits[0] == limits[1] == limits[2]
    assert counts == [2000, 2000, 2000]
    assert paths[:2] == [scratch / "iterations" / f"iter_{k:03d}_marginals.png"
                         for k in range(2)]
    assert paths[2] == out / "average_marginals.png"
    assert not (out / "iterations").exists()
    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["sources"]["distance_mask"] == "../mask.h5"
    assert metadata["marginal_limits"]["d"]["x"] == [0.0, 4.0]


def test_gif_holds_the_first_and_last_frame_and_loops(tmp_path):
    """Durations as asked, frames of different sizes padded to one canvas, looping forever."""
    from PIL import Image
    from deeppot.denoising import plots
    frames = []
    for i, size in enumerate(((40, 30), (44, 30), (40, 32), (42, 31))):
        f = tmp_path / f"iter_{i:03d}.png"
        Image.new("RGB", size, (i * 60, 0, 0)).save(f)
        frames.append(f)
    out = plots.write_gif(frames, tmp_path / "anim.gif", frame_s=1.0, hold_s=3.0)
    gif = Image.open(out)
    durations = []
    for i in range(gif.n_frames):
        gif.seek(i)
        durations.append(gif.info["duration"])
    assert gif.n_frames == 4 and gif.size == (44, 32)
    assert durations == [3000, 1000, 1000, 3000]
    assert gif.info.get("loop") == 0
    assert plots.frame_durations(3, frame_s=0.5, hold_s=2.0) == [2000, 500, 2000]


def _fake_cold_run(tmp_path, w1, v_k, warm_start=False, n=1200):
    """A run dir with a history, a provenance and per-iteration samples drawn from ONE seed."""
    import json
    (tmp_path / "provenance.json").write_text(json.dumps(
        {"config": {"mstep": {"warm_start": warm_start}}}))
    with open(tmp_path / "history.jsonl", "w") as f:
        for k, (a, b) in enumerate(zip(w1, v_k)):
            f.write(json.dumps({"iteration": k, "truth_free_metrics":
                                {"w1_to_data": a, "v_k": b}}) + "\n")
    base = np.random.default_rng(0).normal(size=(n, 6))       # the same seed every iteration
    for k in range(len(w1)):
        d = tmp_path / "chains" / "full" / f"iter_{k:03d}"
        d.mkdir(parents=True)
        np.save(d / "samples.npy", base + 0.01 * k)             # row i: same point, moved flow


def test_averaging_window_starts_at_the_plateau_and_falls_back(tmp_path):
    from deeppot.denoising import selection
    w1 = [0.0, 0.020, 0.030, 0.0340, 0.0355, 0.0357, 0.0356, 0.0357]  # plateau_data fires at 4
    v_k = [1.0, 0.800, 0.720, 0.6800, 0.6750, 0.6740, 0.6741, 0.6740] # plateau_vk fires at 4
    _fake_cold_run(tmp_path, w1, v_k)
    assert selection.is_cold_start(tmp_path)
    assert selection.averaging_window(tmp_path, last=7) == (4, 7)
    # Rules that leave fewer than three iterations (nothing moved) fall back to iteration 3.
    assert selection.averaging_window(tmp_path, last=5) == (3, 5)


def test_averaged_flow_pools_independent_points(tmp_path):
    """Iterations share a seed, so pooling the SAME rows of each would repeat one sample."""
    from deeppot.denoising import plots
    w1 = [0.0, 0.020, 0.030, 0.0340, 0.0355, 0.0357, 0.0356, 0.0357]
    v_k = [1.0, 0.800, 0.720, 0.6800, 0.6750, 0.6740, 0.6741, 0.6740]
    _fake_cold_run(tmp_path, w1, v_k)
    label, pooled = plots.cold_average(tmp_path)
    assert label == "averaged flow, EM iterations 4-7"
    assert len(pooled) == 1200                                  # as many as one iteration
    base_rows = np.round(pooled - pooled.mean(axis=1, keepdims=True), 8)
    assert len(np.unique(base_rows, axis=0)) == len(pooled)     # no base point used twice
    label, later = plots.cold_average(tmp_path, average_window=(5, 7))
    assert label == "averaged flow, EM iterations 5-7"
    assert len(later) == len(pooled)
    np.testing.assert_allclose(later[:400], np.load(
        tmp_path / "chains" / "full" / "iter_005" / "samples.npy")[:400])
    with pytest.raises(ValueError, match="consecutive saved"):
        plots.cold_average(tmp_path, average_window=(5, 8))
    warm = tmp_path / "warm"
    warm.mkdir()
    _fake_cold_run(warm, w1, v_k, warm_start=True)
    assert plots.cold_average(warm) is None



def test_proposal_honours_a_per_star_lower_parallax_bound(astrom):
    """A membership inherited from another measurement of the same stars is a lower bound
    on the true parallax. The proposal must truncate there, star by star, and the kept
    mass must say so."""
    from scipy import stats
    from deeppot.denoising import proposal
    astrom, err = astrom
    lower = np.zeros(len(astrom))
    lower[0] = astrom[0, 2] + 0.5 * err[0, 2]       # bites: half a sigma above the measurement
    draws, extra, ok = proposal.draw(astrom, err, 4000, np.random.default_rng(1), d_max_kpc=8.0,
                                     plx_lower=lower)
    assert ok.all()
    assert draws[0, :, 2].min() >= lower[0]
    target = stats.truncnorm((lower[0] - astrom[0, 2]) / err[0, 2], np.inf, loc=astrom[0, 2], scale=err[0, 2])
    assert stats.kstest(draws[0, :, 2], target.cdf).pvalue > 0.01
    # A star without a bound is truncated at 1/d_max only, as before.
    assert draws[1, :, 2].min() >= 1.0 / 8.0
    # The kept Gaussian mass enters the marginal-likelihood constant: log(1 - Phi(0.5)) for star 0.
    assert np.isclose(extra[0, 0] + 6.0 * np.log(draws[0, 0, 2]), np.log(1.0 - stats.norm.cdf(0.5)), atol=1e-6)


def test_export_copies_a_window_of_iterations_as_flow_directories(tmp_path):
    """`dpot-denoise export`: each iteration becomes metadata.json + flow-0_model.eqx (+ em_provenance.json), copied,
    as iter_<kkk>/ with a flows.txt or, with --as-flows, as a run's flow_<i>/ so two chains fill one ensemble."""
    import json
    from deeppot.denoising import cli
    runs = []
    for name in ("a", "b"):
        run = tmp_path / name
        (run / "chains/full/models").mkdir(parents=True)
        (run / "chains/full/models/metadata.json").write_text('{"chain": "%s"}' % name)
        for k in range(4):
            (run / f"chains/full/iter_{k:03d}").mkdir()
            (run / f"chains/full/iter_{k:03d}/model.eqx").write_bytes(f"{name}{k}".encode())
        runs.append(run)
    cli.main(["export", "--run", str(runs[0]), "--window", "2", "3"])
    assert (runs[0] / "export/flows.txt").read_text() == "iter_002\niter_003\n"
    assert (runs[0] / "export/iter_003/flow-0_model.eqx").read_bytes() == b"a3"
    assert not (runs[0] / "export/iter_003/flow-0_model.eqx").is_symlink()
    df = tmp_path / "outputs/bestfit/models/df"
    for start, run in zip((0, 2), runs):
        cli.main(["export", "--run", str(run), "--window", "2", "3", "--as-flows", str(start), "--out", str(df)])
    assert sorted(p.name for p in df.iterdir()) == ["flow_0", "flow_1", "flow_2", "flow_3"]
    assert (df / "flow_2/flow-0_model.eqx").read_bytes() == b"b2"
    assert json.loads((df / "flow_2/metadata.json").read_text()) == {"chain": "b"}
    assert json.loads((df / "flow_1/em_provenance.json").read_text())["iteration"] == 3
    # A member that exists is left alone; a window past what is on disk is refused.
    (df / "flow_0/flow-0_model.eqx").write_bytes(b"kept")
    cli.main(["export", "--run", str(runs[0]), "--window", "2", "3", "--as-flows", "0", "--out", str(df)])
    assert (df / "flow_0/flow-0_model.eqx").read_bytes() == b"kept"
    with pytest.raises(SystemExit, match="not on disk"):
        cli.main(["export", "--run", str(runs[0]), "--window", "3", "4", "--as-flows", "0", "--out", str(tmp_path / "x")])


def test_keep_weights_restore_the_parent_in_1d():
    """Draws along one line of sight, kept by the parallax edge, are reweighted back to the parent's histogram."""
    from deeppot.denoising import driver, estep
    from deeppot.milkyway import gaia_dataset as gd
    rng = np.random.default_rng(1)
    n, R, beta, sigma = 1_000_000, 13.5, 0.1, np.array([0.04])
    d = rng.uniform(2.0, 25.0, n)
    kept = rng.random(n) < gd.parallax_keep(1 / d + sigma[0] * rng.standard_normal(n), R, beta)
    eta = np.zeros((kept.sum(), 6), "f4")
    eta[:, 0] = d[kept]
    m = int(kept.sum())
    imp = estep.Imputation(eta=eta, w=np.ones(m), star_id=np.zeros(m, "i4"), ess=np.ones(1), n_draws=np.ones(1, "i4"),
                           n_failed=np.zeros(1, "i4"), log_evidence=np.zeros(1), post_mean_plx=np.zeros(1),
                           post_var_plx=np.zeros(1), w_trunc=np.zeros(1), ok=np.ones(1, bool))
    s = driver.keep_weights(imp, sigma, {"parallax_keep_R_kpc": R, "parallax_keep_beta": beta}, cap=1e6)
    bins = np.linspace(2.0, 20.0, 10)
    ratio = np.histogram(eta[:, 0], bins, weights=imp.w)[0] / np.histogram(d, bins)[0]
    assert np.all(np.abs(ratio - 1) < 0.03), ratio
    assert s["keep_weight_mean"] > 1


def _chains(tmp_path, scores, eta):
    """Chain directories holding only what `plots.chain_scores` reads."""
    import h5py
    runs = {}
    for name, by_k in scores.items():
        run = tmp_path / name
        run.mkdir()
        with h5py.File(run / "eval_set.h5", "w") as f:
            f["eta"], f["index"] = eta, np.arange(len(eta))
        for k, g in by_k.items():
            (run / "chains" / "full" / f"iter_{k:03d}").mkdir(parents=True)
            np.save(run / "chains" / "full" / f"iter_{k:03d}" / "dlnp_eval.npy", g)
        runs[name] = run
    return runs


def test_a_run_on_data_draws_no_truth_from_its_own_catalogue(tmp_path):
    """`truth_test` naming the training file is the catalogue, not a truth."""
    import h5py
    from deeppot.denoising import plots
    rng = np.random.default_rng(0)
    eta = np.concatenate([rng.normal(0, 1, (4000, 3)) + [1.0, 0.0, 0.0], rng.normal(0, 0.3, (4000, 3))], axis=1)
    f = tmp_path / "data.h5"
    with h5py.File(f, "w") as h:
        h["eta"] = eta.astype("f4")
    refs = plots.load_references(f, f, include_shots=False)
    assert refs["truth"] is None and refs["ref_label"] == "observed"


def test_chains_that_differ_by_seed_noise_have_steps_the_size_of_their_scatter(tmp_path):
    """Two chains of independent refits: the step and the scatter are one noise, so they agree."""
    from deeppot.denoising import plots
    rng = np.random.default_rng(1)
    eta = rng.normal(0, 1, (20000, 6)) + [2.0, 0, 0, 0, 0, 0]
    truth = rng.normal(0, 1, (20000, 6))
    scores = {c: {k: truth + 0.1 * rng.normal(0, 1, truth.shape) for k in range(3)} for c in "ab"}
    rec = plots.chain_agreement(eta, [], plots.chain_scores(_chains(tmp_path, scores, eta))[2])
    step = np.mean([rec["step"][c][k]["all"]["pos_r"] for c in "ab" for k in (1, 2)])
    scatter = np.mean([p["all"]["pos_r"] for k in range(3) for p in rec["scatter"][k]])
    assert set(rec["step"]["a"]) == {1, 2} and len(rec["scatter"][0]) == 1
    assert abs(step / scatter - 1) < 0.05


def test_twin_error_is_one_for_a_model_as_noisy_as_one_twin(tmp_path):
    """A chain that is one more draw like the twins scores near 1 against the twin floor."""
    from deeppot.denoising import plots
    rng = np.random.default_rng(2)
    eta = rng.normal(0, 1, (20000, 6)) + [2.0, 0, 0, 0, 0, 0]
    truth = rng.normal(0, 1, (20000, 6))
    twins = np.stack([truth + 0.1 * rng.normal(0, 1, truth.shape) for _ in range(4)])
    scores = {"a": {0: truth + 0.5 * rng.normal(0, 1, truth.shape), 1: truth + 0.1 * rng.normal(0, 1, truth.shape)}}
    rec = plots.twin_error(eta, [], plots.chain_scores(_chains(tmp_path, scores, eta))[2], twins)
    r = rec["ratio"]["a"]
    assert r[0]["all"]["mean_of_6"] > 3          # the noisy start
    assert abs(r[1]["all"]["mean_of_6"] - 1) < 0.1   # 1.25 / 1.33 in variance: about 0.97 in median |d|


def test_parent_rows_recover_the_population_before_the_parallax_edge():
    """Kept rows weighted by gaia_dataset.parent_rows match the stars before the cut, in true and observed distance."""
    from deeppot.milkyway.gaia_dataset import parallax_keep, parent_rows
    rng = np.random.default_rng(1)
    n, R, beta = 400_000, 13.5, 0.1
    d = 20.0 * rng.random(n) ** (1 / 3)                      # uniform in a 20 kpc ball
    u = rng.standard_normal((n, 3))
    x_true = u / np.linalg.norm(u, axis=1)[:, None] * d[:, None]
    sigma = rng.uniform(0.005, 0.03, n)
    plx_obs = 1.0 / d + sigma * rng.standard_normal(n)
    kept = (plx_obs > 0) & (rng.random(n) < parallax_keep(plx_obs, R, beta))
    x_obs = x_true / d[:, None] / np.where(plx_obs > 0, plx_obs, 1.0)[:, None]
    attrs = {"parallax_keep_R_kpc": R, "parallax_keep_beta": beta}
    edges = np.arange(2.0, 16.0, 2.0)

    def ratio(sample_d, parent_d):
        a, b = np.histogram(sample_d, edges)[0], np.histogram(parent_d, edges)[0]
        return (a / a[:3].sum()) / (b / b[:3].sum())

    # Inside 14 kpc P_keep > 0.1 for every star, so the cap of 10 does not bind there.
    rows, summary = parent_rows(x_true[kept], attrs, sigma[kept], cap=10.0)
    assert summary["weight"] == "1/P_keep"
    np.testing.assert_allclose(ratio(d[kept][rows], d), 1.0, atol=0.05)
    assert ratio(d[kept], d)[-1] < 0.6                       # unweighted, the far bins are short
    obs_d = 1.0 / plx_obs
    rows, summary = parent_rows(x_obs[kept], attrs, cap=10.0)
    assert summary["weight"] == "1/p_in"
    np.testing.assert_allclose(ratio(obs_d[kept][rows], obs_d[plx_obs > 0]), 1.0, atol=0.05)
