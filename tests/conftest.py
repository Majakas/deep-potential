"""Shared fixtures and paths for the deep-potential pytest suite.

Tests are split by cost:

* unmarked  -- pure Python, no GPU, milliseconds. Always run these.
* ``slow``  -- real training on a GPU, minutes.

The full-pipeline check is deliberately NOT a pytest test: it is a plain shell
script, ``pipeline_400pc/run.sh``, which you run from the directory you want the
outputs in. See ``tests/README.md``.

Everything the suite reads is in ``tests/``: the 400 pc dataset and its mask in
``tests/data/``, the 4D mock in ``tests/mock_4d/``. A test whose input is absent skips
rather than fails.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

# In-process tests run on the CPU: their models are tiny, and a GPU compile costs more than
# the run. This is set through jax.config, not os.environ, so the subprocesses that the slow
# tests start (the 4D smoke run) still get the GPU. It must come before any test module
# imports deeppot, and some of those initialise JAX at import, so it is set here.
try:
    import jax
    jax.config.update("jax_platforms", "cpu")
except ImportError:
    pass

REPO = Path(__file__).resolve().parent.parent
TESTS = REPO / "tests"
BASELINES = TESTS / "baselines"

DATA_400PC = TESTS / "data" / "data_400pc_lite.h5"
MASK_400PC = TESTS / "data" / "mask_sph_400pc.h5"
EXPERIMENT_4D = TESTS / "mock_4d"


@pytest.fixture(scope="session")
def repo() -> Path:
    return REPO


@pytest.fixture(scope="session")
def data_400pc() -> Path:
    """The 200k-star, 5 MB test dataset. Skips if it is absent."""
    if not DATA_400PC.exists():
        pytest.skip(f"test dataset not found: {DATA_400PC}")
    return DATA_400PC


def pytest_report_header(config):
    """Show what the suite can actually exercise, so skips are not mysterious."""
    platform = "unknown"
    try:
        out = subprocess.run(
            [sys.executable, "-c", "import jax; print(jax.devices()[0].platform)"],
            capture_output=True, text=True, timeout=120,
        )
        platform = out.stdout.strip() or "none"
    except Exception:
        pass
    return [
        f"deep-potential: repo={REPO}",
        f"  jax platform: {platform}",
        f"  400pc dataset: {'yes' if DATA_400PC.exists() else 'MISSING (tests will skip)'}",
        f"  4D mock: {'yes' if EXPERIMENT_4D.exists() else 'MISSING (tests will skip)'}",
    ]
