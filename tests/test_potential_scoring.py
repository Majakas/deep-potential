"""The potential's truth metrics and its CBE residual. CPU, seconds."""
import numpy as np
import pytest

from deeppot import potential_benchmarking as pb


def test_truth_errors_are_zero_for_the_truth_and_blind_to_a_constant_in_phi():
    rng = np.random.default_rng(0)
    phi, acc, rho = rng.normal(size=100), rng.normal(size=(100, 3)), rng.uniform(0.01, 0.3, 100)
    e = pb.truth_errors(phi + 3.0, acc, rho, phi, acc, rho)
    assert e["acc_median_rel"] == 0 and e["rho_median_rel"] == 0 and e["rho_neg_frac"] == 0
    assert e["phi_rms_over_spread"] == pytest.approx(0.0, abs=1e-12) and e["n_points"] == 100


def test_truth_errors_measure_a_scaled_acceleration_and_a_negative_density():
    rng = np.random.default_rng(1)
    phi, acc, rho = rng.normal(size=1000), rng.normal(size=(1000, 3)), rng.uniform(0.01, 0.3, 1000)
    e = pb.truth_errors(phi, 1.1 * acc, -rho, phi, acc, rho)
    assert e["acc_median_rel"] == pytest.approx(0.1) and e["acc_rms_rel"] == pytest.approx(0.1)
    assert e["rho_median_rel"] == pytest.approx(2.0) and e["rho_neg_frac"] == 1.0


def test_cbe_residual_matches_the_loss_without_its_penalties(tmp_path):
    import jax
    from deeppot import potential as P
    model = P.PotentialModel(jax.random.key(0), str(tmp_path), phi_params={"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]},
                             frameshift_params={"omega": -0.4, "r0": 8.277},
                             selection_function_params={"type": "MLP", "width": 8, "depth": 2, "scale": [1.0, 1.0, 1.0]})
    rng = np.random.default_rng(2)
    q, p = rng.normal(size=(64, 3)).astype("f4"), rng.normal(size=(64, 3)).astype("f4")
    gq, gp = rng.normal(size=(64, 3)).astype("f4"), rng.normal(size=(64, 3)).astype("f4")
    r = P.cbe_residual(model, q, p, gq, gp, batch_size=20)
    # arcsinh(a |R|) / a -> |R| as a -> 0, and the penalties are off.
    _, loss_noreg = P.get_phi_loss(model.phi_model, model.frameshift_model, model.log_selection_function_model,
                                   q, p, gq, gp, alpha=1e-4, lambda_=0.0, lambda_selection_function=0.0,
                                   l2_potential=0.0, l2_selection_function=0.0)
    assert r.shape == (64,)
    assert float(loss_noreg) == pytest.approx(float(np.mean(np.abs(r))), rel=1e-4)
