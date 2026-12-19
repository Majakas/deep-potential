"""Packaging and import hygiene -- the guardrail on this repo's oldest failure mode.

Before `deeppot` was a package, every consumer reached the library through
`sys.path.append(".../scripts")`. That made code impossible to version,
so it got copied instead: seven near-duplicate `scripts*` trees and ten forks of
`plot_utils.py`. These tests fail if that starts happening again.

Fast: no GPU, no training.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

MODULES = [
    "utils",
    "potential",
    "potential_analytic",
    "potential_benchmarking",
    "fit_all",
    "flow_matching",
    "flow_matching_conditional",
    "flow_ot_flow_matching",
    "flow_ot_flow_matching_conditional",
    "flow_ot_dataset_loader_maker",
    "flow_sampling",
    "flow_vector_fields",
    "flow_benchmarking",
    "flow_benchmarking_df_gradients",
    "plotting",
    "plummer.plummer_sphere",
    "diagnostics",
    "projections",
    "flow_search",
    "score_quality",
    "populations",
    "realisations",
    "astrometry",
    "disequilibrium",
    "parametric_potential",
    "velocity_mixture",
    "tracer_density_feh",
    "denoising.driver",
    "denoising.cli",
    "milkyway.gaia_dataset",
    "milkyway.selection_function",
    "milkyway.literature",
    "milkyway.galactic_context",
    "milkyway.reference_potentials",
    "milkyway.mw2022_comparison",
    "milkyway.clearpotential_projections",
    "milkyway.potential_exploration",
    "milkyway.tracer_density_exploration",
]

# The modules that moved into deeppot.milkyway; each old name forwards to the new one.
MOVED = [m.split(".")[1] for m in MODULES if m.startswith("milkyway.")]

# The method must not depend on an application. These are the imports of deeppot.milkyway from
# outside it that exist today, module -> what it may import; the test fails on any other, and on
# an entry here that is no longer needed, so the list can only shrink.
KNOWN_COUPLINGS = {
    "diagnostics.py": {"gaia_dataset", "selection_function", "clearpotential_projections", "mw2022_comparison"},
    "potential.py": {"reference_potentials"},
    "tracer_density_feh.py": {"clearpotential_projections"},
    "denoising/driver.py": {"gaia_dataset"},
    "denoising/plots.py": {"gaia_dataset"},
}

# Names of machines, sites and people that tracked files must not carry: the repository is
# public and must read the same wherever it is cloned. Spelled in pieces so that this file
# passes its own test.
SITE_WORDS = ["west" + "lake", "mp" + "cdf", "vi" + "per", "ra" + "ven", r"\bve" + r"ra\b", "ne" + "xus",
              r"\bgpu" + r"[12]\b", "gregory" + "Lab", "tka" + "lda", "activate" + "_jax"]


def test_imports_from_an_unrelated_directory():
    """`import deeppot` must work with no path manipulation and no particular cwd."""
    proc = subprocess.run(
        [sys.executable, "-c", "import deeppot; print(deeppot.__version__)"],
        cwd="/tmp",
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"import deeppot failed from /tmp:\n{proc.stderr}"
    assert proc.stdout.strip(), "deeppot.__version__ is empty"


def test_provenance_is_reportable():
    """Provenance must be available, since it is stamped into every saved model."""
    import deeppot

    prov = deeppot.provenance()
    assert prov["deeppot_version"] == deeppot.__version__
    # git_sha is None outside a git checkout (e.g. installed from a wheel), which is
    # a legitimate state -- only the key's presence is required.
    assert "deeppot_git_sha" in prov


def test_every_submodule_imports():
    """Catches a missed import rewrite, a circular import, or a lost module.

    All modules in one subprocess: importing JAX costs ~6 s, and paying that once
    per module turned this file into 90 s of the fast suite. The subprocess collects
    every failure before reporting, so a single run still names each broken module.
    It runs on CPU and from /tmp, so it needs no GPU and proves cwd-independence.
    """
    probe = (
        "import importlib, traceback\n"
        f"mods = {MODULES!r}\n"
        "bad = []\n"
        "for m in mods:\n"
        "    try:\n"
        "        importlib.import_module('deeppot.' + m)\n"
        "    except Exception:\n"
        "        bad.append(m + ': ' + traceback.format_exc(limit=3))\n"
        "print('\\n'.join(bad))\n"
        "raise SystemExit(1 if bad else 0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd="/tmp",
        capture_output=True,
        text=True,
        env={"JAX_PLATFORMS": "cpu", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
    )
    assert proc.returncode == 0, (
        f"{len(proc.stdout.strip().splitlines())} module(s) failed to import:\n"
        f"{proc.stdout[-4000:]}\n{proc.stderr[-1000:]}"
    )


def test_no_sys_path_hacks_in_the_library():
    """The library must never manipulate sys.path to find its own modules."""
    src = Path(__file__).resolve().parent.parent / "src" / "deeppot"
    offenders = [
        path.relative_to(src)
        for path in src.rglob("*.py")
        if "sys.path" in path.read_text(errors="ignore")
    ]
    assert not offenders, f"sys.path manipulation inside the library: {offenders}"


def test_no_absolute_home_paths_in_the_library():
    """Hardcoded absolute paths are how the old notebooks broke.

    They pointed into a home directory that no longer exists. The library itself must
    stay free of them.
    """
    src = Path(__file__).resolve().parent.parent / "src" / "deeppot"
    offenders = []
    for path in src.rglob("*.py"):
        for lineno, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if "/home/" in line and not line.lstrip().startswith("#"):
                offenders.append(f"{path.relative_to(src)}:{lineno}")
    assert not offenders, f"hardcoded /home/ paths in the library: {offenders}"


def test_gpu_memory_is_claimed_on_demand(tmp_path):
    """`import deeppot` must stop JAX grabbing 75% of the GPU, and must not override a choice.

    The setting only works if it lands before any submodule starts JAX's GPU client. It
    lived in `fit_all` once, after the imports that start it, and silently did nothing:
    every run held 61 GB whatever it needed.
    """
    import os
    code = ("import os, deeppot; "
            "print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'))")
    env = {k: v for k, v in os.environ.items() if k != "XLA_PYTHON_CLIENT_PREALLOCATE"}
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "false"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"     # the optuna launcher's choice
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "true"


def test_moved_modules_forward_to_the_application_package():
    """An old import path gives the very module object of the new one, and still runs with -m."""
    probe = (
        "import importlib\n"
        f"for m in {MOVED!r}:\n"
        "    old = importlib.import_module('deeppot.' + m)\n"
        "    new = importlib.import_module('deeppot.milkyway.' + m)\n"
        "    assert old is new, m\n"
        "import deeppot\n"
        "from deeppot import literature\n"
        "assert literature is deeppot.milkyway.literature\n"
    )
    env = {"JAX_PLATFORMS": "cpu", "PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
    proc = subprocess.run([sys.executable, "-c", probe], cwd="/tmp", capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    old = subprocess.run([sys.executable, "-m", "deeppot.literature", "BAR"], cwd="/tmp", capture_output=True,
                         text=True, env=env)
    new = subprocess.run([sys.executable, "-m", "deeppot.milkyway.literature", "BAR"], cwd="/tmp",
                         capture_output=True, text=True, env=env)
    assert old.returncode == 0 and old.stdout and old.stdout == new.stdout, old.stderr[-2000:]


def test_the_method_does_not_import_an_application():
    """Only the listed couplings reach into deeppot.milkyway from outside it."""
    import re
    src = Path(__file__).resolve().parent.parent / "src" / "deeppot"
    pattern = re.compile(r"^\s*(?:from|import)\s+deeppot\.milkyway(?:\.(\w+))?(?:\s+import\s+(.+))?", re.M)
    found = {}
    for path in src.rglob("*.py"):
        rel = path.relative_to(src).as_posix()
        if rel.startswith(("milkyway/", "local_utilities/")) or path.stem in MOVED or rel == "_moved.py":
            continue
        for module, names in pattern.findall(path.read_text(errors="ignore")):
            used = {module} if module else {n.split(" as ")[0].strip() for n in names.split("#")[0].split(",")}
            found.setdefault(rel, set()).update(used)
    assert found == KNOWN_COUPLINGS, (
        f"imports of deeppot.milkyway from the method changed.\n  found:    {found}\n  expected: {KNOWN_COUPLINGS}")


def test_tracked_files_name_no_machine():
    """Nothing git tracks, or would track, names a machine, a site or a person's account."""
    import re
    repo = Path(__file__).resolve().parent.parent
    if not (repo / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard"],
                            capture_output=True, text=True)
    if listed.returncode != 0:
        pytest.skip("git is not available")
    words = re.compile("|".join(SITE_WORDS), re.I)
    offenders = []
    for name in listed.stdout.splitlines():
        path = repo / name
        if not path.is_file() or path.suffix in {".h5", ".npz", ".png", ".pdf", ".eqx", ".lock"}:
            continue
        for lineno, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if words.search(line):
                offenders.append(f"{name}:{lineno}: {line.strip()[:80]}")
    assert not offenders, "machine or site names in tracked files:\n" + "\n".join(offenders[:40])
