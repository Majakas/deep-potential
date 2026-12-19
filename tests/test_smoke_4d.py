"""End-to-end regression test: the 4D mock stochastic-EM denoising experiment.

This is the only end-to-end check the project has. It exercises the whole stack --
mock data generation, the conditional flow, weighted flow-matching training, the
E-step importance sampling with adaptive top-up, and the EM loop -- in about five
minutes on a GPU.

Two things to know before trusting a failure here:

1. **The pipeline is not bit-reproducible.** Two identical runs on the same GPU
   differ by ~1e-3 in `test_ll` and ~4e-5 in `L_k` (non-deterministic XLA
   reductions). The tolerances below are set well above the measured spread,
   which is recorded in ``baselines/smoke_4d.json``.

2. **`truth_test_ll` is the canary.** It is computed analytically from the mock
   ground truth with no network involved, so it *is* deterministic. If only that
   value moves, the data generation or coordinate transforms changed -- a real
   regression. If everything else drifts but it holds, you are looking at GPU
   noise.

Run with::

    pytest tests/test_smoke_4d.py -m slow -s

Regenerate the baseline after an intentional change to the model or config::

    cd tests/mock_4d && python run_experiment.py --smoke --outdir <a scratch directory>
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import BASELINES, EXPERIMENT_4D as EXPERIMENT

BASELINE = BASELINES / "smoke_4d.json"

# Generous relative to the measured run-to-run spread (see module docstring).
TOL = {
    "L_k": 1e-2,
    "test_ll": 1e-2,
    "val_loss": 5e-2,
    "ess_median": 1e-1,
    "noisy_test_ll": 1e-2,
    "clean_test_ll": 1e-2,
    "final_test_ll": 1e-2,
    # Analytic, no training involved -- must not move at all.
    "truth_test_ll": 1e-9,
}


@pytest.fixture(scope="module")
def smoke_metrics(tmp_path_factory) -> dict:
    """Run the smoke experiment once and return its metrics."""
    if not (EXPERIMENT / "run_experiment.py").exists():
        pytest.skip(f"4D mock experiment not found at {EXPERIMENT}")

    outdir = tmp_path_factory.mktemp("smoke_4d")
    proc = subprocess.run(
        [sys.executable, "run_experiment.py", "--smoke", "--outdir", str(outdir)],
        cwd=EXPERIMENT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"smoke run failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")

    metrics = outdir / "metrics.json"
    assert metrics.exists(), f"smoke run produced no metrics.json in {outdir}"
    return json.loads(metrics.read_text())


@pytest.mark.slow
def test_smoke_runs_and_matches_baseline(smoke_metrics):
    baseline = json.loads(BASELINE.read_text())
    failures = []

    for key, tol in TOL.items():
        if key in baseline["history"]:
            for i, (want, got) in enumerate(
                zip(baseline["history"][key], smoke_metrics["history"][key])
            ):
                if abs(want - got) > tol:
                    failures.append(f"history.{key}[{i}]: {got:.8f} vs {want:.8f} (tol {tol})")
        else:
            want, got = baseline[key], smoke_metrics[key]
            if abs(want - got) > tol:
                failures.append(f"{key}: {got:.8f} vs {want:.8f} (tol {tol})")

    assert not failures, "smoke metrics drifted from baseline:\n  " + "\n  ".join(failures)


@pytest.mark.slow
def test_denoising_improves_on_the_noisy_baseline(smoke_metrics):
    """EM should move the test LL toward the truth, not away from it.

    A weak assertion on purpose: the smoke config runs only 3 EM iterations on 5k
    stars, so the effect is small. It still catches a sign error or a broken E-step,
    which would push the model away from the truth.
    """
    noisy = smoke_metrics["noisy_test_ll"]
    final = smoke_metrics["final_test_ll"]
    truth = smoke_metrics["truth_test_ll"]

    assert noisy < truth, "sanity: the noisy baseline should sit below the truth LL"
    assert final >= noisy - 5e-3, (
        f"EM made the fit worse than the noisy baseline: {final:.6f} < {noisy:.6f}"
    )


# Packaging and import hygiene live in test_package.py -- they are fast and should
# not be gated behind this file's `slow` marker.
