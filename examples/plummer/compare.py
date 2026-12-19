"""Compare the fitted potentials with the Plummer sphere the data were drawn from.

Reads the potential ensemble of the run in this directory, evaluates the radial acceleration
and the density rho = laplacian(Phi) / (4 pi G) on shells, and draws both against the truth.
"""

from pathlib import Path

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deeppot.potential import PotentialModel, calc_phi_derivatives

model_dirs = sorted(Path("outputs/bestfit/models").glob("Phi_n*/Phi_*"))
if not model_dirs:
    raise SystemExit("no potentials under outputs/bestfit/models: run ./run.sh first")

r = np.linspace(0.1, 2.9, 57)
u = np.random.default_rng(0).normal(size=(64, 3))
u /= np.linalg.norm(u, axis=1, keepdims=True)
q = (r[:, None, None] * u[None]).reshape(-1, 3).astype("f4")

a_r, rho = [], []
for path in model_dirs:
    model, _ = PotentialModel.load(path, load_history=False)
    dphi, lap = jax.vmap(lambda x: calc_phi_derivatives(model.phi_model, x))(q)
    dphi = np.asarray(dphi).reshape(len(r), len(u), 3)
    a_r.append(-(dphi * u[None]).sum(axis=-1).mean(axis=1))       # shell average of -dPhi/dr
    rho.append(np.asarray(lap).reshape(len(r), len(u)).mean(axis=1) / (4 * np.pi))
a_r, rho = np.array(a_r), np.array(rho)

a_true = -r / (1 + r**2) ** 1.5
rho_true = 3 / (4 * np.pi) * (1 + r**2) ** -2.5

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
for ax, fit, truth, label in ((axes[0], a_r, a_true, r"$a_r$"), (axes[1], rho, rho_true, r"$\rho$")):
    ax.plot(r, truth, color="k", lw=1.5, label="Plummer sphere")
    for i, member in enumerate(fit):
        ax.plot(r, member, color="C0", lw=1, alpha=0.8, label="fitted potentials" if i == 0 else None)
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(label + r"  ($G = M = a = 1$)")
axes[1].set_yscale("log")
axes[0].legend(frameon=False)
out = Path("outputs/compare.png")
fig.savefig(out, dpi=150)

inner = (r > 0.3) & (r < 2.5)
print(f"{len(model_dirs)} potentials, 0.3 < r < 2.5:")
print(f"  a_r : median |fit / truth - 1| = {np.median(np.abs(np.median(a_r, axis=0) / a_true - 1)[inner]):.1%}")
print(f"  rho : median |fit / truth - 1| = {np.median(np.abs(np.median(rho, axis=0) / rho_true - 1)[inner]):.1%}")
print(f"wrote {out}")
