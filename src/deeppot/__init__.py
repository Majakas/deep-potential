"""deeppot -- inferring a gravitational potential from the kinematics of its tracers.

The method models the phase-space distribution function with normalizing flows and
the potential with a neural network, then finds the potential that renders the DF
stationary under the collisionless Boltzmann equation.

Conditional Deep Potential decomposes ``f(x, v) = n(x) p(v | x)`` and models only
``p(v | x)`` with a conditional flow, which is unaffected by a purely spatial
selection function. ``Phi(x)``, ``n(x)`` and the frame rotation ``Omega`` are then
learned jointly.

Submodules are not imported eagerly -- importing any of them pulls in JAX, which is
slow. Import what you need::

    from deeppot import utils, potential, flow_sampling
    from deeppot.denoising import driver

The method is here; what belongs to one stellar system is in a subpackage of its own
(``deeppot.milkyway``), which the method does not depend on.

Provenance
----------
`provenance()` returns the package version and git SHA. It is stamped into every
model's ``metadata.json`` at save time so a trained model always records the code
that produced it -- this repository deliberately does not track runs in git, so the
model file and the run's ``outputs/provenance/`` are the record.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# JAX claims 75% of GPU memory on first use unless told otherwise, so two runs cannot share
# a GPU. Every workflow profile already turns that off; this does the same for everything
# else that imports deeppot (the denoising CLI, notebooks, tests). It has to live here: this
# file runs before any submodule, and some submodules start JAX's GPU client at import --
# which is why the same line in `fit_all` never took effect. `setdefault`, so an explicit
# setting still wins: the optuna launcher sets it true and claims a fixed memory slice.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

__version__ = "0.5.0.dev0"

__all__ = ["__version__", "git_sha", "provenance"]


def git_sha(short: bool = True) -> str | None:
    """Return the git SHA of the working tree this package was imported from.

    Returns ``None`` when the package is not inside a git repository (e.g. installed
    from a wheel) or when git is unavailable. Appends ``"-dirty"`` if the working
    tree has uncommitted changes, since that SHA alone would not reproduce the run.
    """
    repo = Path(__file__).resolve().parent.parent.parent
    if not (repo / ".git").exists():
        return None
    rev_parse = ["git", "-C", str(repo), "rev-parse"]
    if short:
        rev_parse.append("--short")
    rev_parse.append("HEAD")
    try:
        rev = subprocess.run(
            rev_parse, capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None
    return f"{rev}-dirty" if dirty else rev


def provenance() -> dict[str, str | None]:
    """Version and git SHA, for stamping into model metadata and run outputs."""
    return {"deeppot_version": __version__, "deeppot_git_sha": git_sha()}
