"""Figures for an EM denoising run.

Nine figures, each answering one question:

    history      which iteration should we keep, and do the truth-free rules agree with
                 the truth?
    blur         does the model claim more fine structure than the data support?
    estep        is the importance sampling healthy, and where is it struggling?
    scores       where in the volume did the score actually improve?
    iteration    what does the DF look like at one iteration, beside the reference?
    convergence  how does the DF move over the iterations, one coordinate at a time?
    benchmark    the standard flow-benchmark 2D marginals, per iteration (`extra-plots`)
    v spread     does the velocity dispersion at each distance come back down? (`extra-plots`)
    plateau      is the plateau's error shared by its iterations? (`extra-plots`)

`iteration` and `convergence` use the coordinates the noise acts along, not Galactic
Cartesian: distance d, sky position (l, b), and velocity split into the line of sight and
the two sky directions. Parallax error moves d and rescales v_l and v_b with it
(v_tan = K d mu). Radial-velocity error moves v_los. Nothing moves l or b, so those two are
a built-in control: they must not change over the iterations.

All are written with a plain matplotlib backend and no project styling, so they render the
same on a headless cluster node as on a laptop.
"""
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deeppot import astrometry, utils
from deeppot.denoising import selection

C_TRUTH = "#111111"
C_MODEL = "#c1272d"
C_DATA = "#1f6fb4"
C_FLOOR = "#2b8a3e"
C_GUIDE = "#7a7a7a"
C_CONTROL = "#b5179e"
RULE_STYLE = {"plateau_data": ("#1f6fb4", "--"), "plateau_vk": ("#e08c1a", "-."),
              "heldout_evidence": ("#0d8b8b", (0, (4, 1, 1, 1))),
              "control_drift": (C_CONTROL, "-"), "truth": ("#6a3d9a", ":")}
SPREAD_COMPONENTS = ("v_los", "v_l", "v_b")
VIEW_COMPONENTS = ("pos_r", "pos_l", "pos_b", "vel_r", "vel_l", "vel_b")
SHELL_LS = ("--", ":", "-.")        # the distance shells of `eval.shells_kpc`, nearest first
# The direction each component is differentiated along. The three position ones are
# directional derivatives per kpc along the unit vectors, not derivatives in the angle.
GRAD_LABEL = {"pos_r": r"$\partial\ln p/\partial r$", "pos_l": r"$\partial\ln p/\partial l$",
              "pos_b": r"$\partial\ln p/\partial b$",
              "vel_r": r"$\partial\ln p/\partial v_{\rm los}$",
              "vel_l": r"$\partial\ln p/\partial v_l$",
              "vel_b": r"$\partial\ln p/\partial v_b$"}


def _finish(fig, out_path, tight=True, dpi=150):
    """Save and close. `tight=False` keeps the figure's fixed size, for animation frames."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight" if tight else None)
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)
    return out_path


def plot_history(run_dir, out_path=None, tol=0.1):
    """The decision figure: what the truth-free rules see, and what the truth says.

    Only the top-left panel needs truth. It shows the gradient error divided by the error of
    the flow trained on the same stars without noise, so 1.0 is the floor and the noisy fit
    starts around 1.25 at twice Gaia's noise. The other three are what a real run has: how far the
    model has moved from the data and how much its E-step posterior has shrunk (the two
    plateau rules), how much the last iteration changed anything, and the health checks.
    """
    run_dir = Path(run_dir)
    hist = selection.load_history(run_dir)
    rep = selection.report(run_dir, tol=tol)
    ks, err = selection.series(hist, *selection.TRUTH_KEY)
    _, w1_data = selection.series(hist, "truth_free_metrics", "w1_to_data")
    _, v_k = selection.series(hist, "truth_free_metrics", "v_k")
    _, w1_step = selection.series(hist, "truth_free_metrics", "w1_to_prev_iter")
    _, grad_step = selection.series(hist, "truth_free_metrics",
                                   "grad_lnp_to_prev_iter", "pos_r")
    _, held = selection.series(hist, "truth_free_metrics", "heldout_log_evidence")
    _, ess = selection.series(hist, "estep", "ess_median")

    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")

    ax = axs[0, 0]
    if np.isfinite(err).any():
        for c in VIEW_COMPONENTS:
            _, v = selection.series(hist, "truth_metrics", "grad_lnp",
                                    "error_over_floor", c)
            ax.plot(ks, v, lw=1.0, alpha=0.65, label=c)
        ax.plot(ks, err, "o-", color=C_MODEL, lw=1.8, ms=4, label="mean of 6")
        for s, ls in zip(selection.shell_keys(hist), SHELL_LS):
            _, v = selection.series(hist, "truth_metrics", "grad_lnp_shells", s,
                                    "error_over_floor_mean")
            ax.plot(ks, v, marker="s", ls=ls, color=C_MODEL, lw=1.5, ms=3.5, label=f"mean of 6, {s}")
        ax.axhline(1.0, color=C_FLOOR, ls="--", lw=1.4, label="flow trained without noise")
        ax.set_ylabel(r"error in $\partial\ln p/\partial\eta$ / floor")
    else:
        ax.text(0.5, 0.5, "no truth in this run", ha="center", transform=ax.transAxes)
    for r, sel in rep.items():
        if sel["iteration"] >= 0:
            c, ls = RULE_STYLE.get(r, (C_GUIDE, "-"))
            ax.axvline(sel["iteration"], color=c, ls=ls, lw=1.4, label=f"{r} -> {sel['iteration']}")
    ax.set_xlabel("EM iteration")
    ax.set_title("Gradient error against the zero-noise floor")
    ax.legend(fontsize=6.5, ncol=2, loc="best")

    ax = axs[0, 1]
    ax.plot(ks, w1_data, "o-", color=C_DATA, lw=1.5, ms=4)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("W1 in d, model to observed [kpc]", color=C_DATA)
    ax.tick_params(axis="y", labelcolor=C_DATA)
    ax2 = ax.twinx()
    ax2.plot(ks, v_k, "s--", color="#e08c1a", lw=1.3, ms=3)
    ax2.set_ylabel("E-step posterior variance of parallax", color="#e08c1a")
    ax2.tick_params(axis="y", labelcolor="#e08c1a")
    for r in ("plateau_data", "plateau_vk"):
        if r in rep and rep[r]["iteration"] >= 0:
            c, ls = RULE_STYLE[r]
            ax.axvline(rep[r]["iteration"], color=c, ls=ls, lw=1.4)
    ax.set_title(f"The two plateau rules (tol {tol:g})")

    ax = axs[1, 0]
    ax.plot(ks, w1_step, "o-", color=C_DATA, lw=1.5, ms=4, label="W1 in d since last iteration")
    ax2 = ax.twinx()
    ax2.plot(ks, grad_step, "s--", color=C_MODEL, lw=1.3, ms=3,
             label=r"median $|\Delta\, \partial\ln p/\partial r|$ since last iteration")
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("W1 step [kpc]", color=C_DATA)
    ax2.set_ylabel(r"change in $\partial\ln p/\partial r$", color=C_MODEL)
    ax.tick_params(axis="y", labelcolor=C_DATA)
    ax2.tick_params(axis="y", labelcolor=C_MODEL)
    ax.set_title("How much the last iteration changed")

    ax = axs[1, 1]
    ax.plot(ks, held, "o-", color=C_DATA, lw=1.5, ms=4)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("held-out log evidence", color=C_DATA)
    ax.tick_params(axis="y", labelcolor=C_DATA)
    ax2 = ax.twinx()
    ax2.plot(ks, ess, "s--", color=C_MODEL, lw=1.2, ms=3)
    ax2.set_ylabel("E-step ESS median", color=C_MODEL)
    ax2.tick_params(axis="y", labelcolor=C_MODEL)
    ax.set_title("Health checks (they catch breakage, not the optimum)")

    fig.suptitle(f"EM denoising: {run_dir.name}", fontsize=11)
    return _finish(fig, out_path or run_dir / "plots" / "history.png")


def plot_blur_consistency(result, out_path, title=""):
    """|chi| per sigma bin: what the data allow, and what the model claims.

    The model curve rising above the target inside the trusted range is over-deconvolution
    -- structure finer than the observations can support.
    """
    bins = result["bins"]
    n = len(bins)
    fig, axs = plt.subplots(1, n, figsize=(3.1 * n, 3.1), layout="constrained", squeeze=False)
    for ax, b in zip(axs[0], bins):
        k = np.array(b["k"])
        tr = np.array(b["trusted"], dtype=bool)
        ax.plot(k, b["chi_obs"], color=C_DATA, lw=1.4, label=r"$|\chi_{\rm obs}|$")
        ax.plot(k, b["chi_target"], color=C_TRUTH, lw=1.8,
                label=r"$|\chi_{\rm obs}|/K$ (allowed)")
        ax.plot(k, b["chi_model"], color=C_MODEL, lw=1.6, ls="--", label=r"$|\chi_{\rm model}|$")
        ax.plot(k, b["K"], color=C_GUIDE, lw=1.0, ls=":", label=r"$K(k)$")
        if tr.any():
            ax.axvspan(k.min(), k[tr].max(), color="#000000", alpha=0.04)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 2)
        ax.set_xlabel(r"$k$ [1/mas]")
        ax.set_title(f"$\\sigma_\\varpi \\approx {b['sigma_median']:.4f}$ mas\n"
                     f"overshoot {b['max_overshoot']:+.1%}", fontsize=8)
    axs[0][0].set_ylabel("characteristic function")
    axs[0][0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle(title or "Blur consistency, stratified by reported parallax error", fontsize=10)
    return _finish(fig, out_path)


def plot_estep(imputation, astrom, astrom_err, out_path, title=""):
    """Is the importance sampling healthy, and where does it struggle?"""
    ok = imputation.ok
    ess = imputation.ess[ok]
    snr = (astrom[:, 2] / astrom_err[:, 2])[ok]
    m = imputation.n_draws[ok]

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    axs[0].hist(ess / m, bins=40, color=C_DATA, alpha=0.85)
    axs[0].set_xlabel("ESS / draws")
    axs[0].set_ylabel("stars")
    axs[0].set_title(f"efficiency: median {np.median(ess / m):.2f}")

    axs[1].hexbin(snr, ess / m, gridsize=45, bins="log", cmap="viridis")
    axs[1].set_xscale("log")
    axs[1].set_xlabel(r"parallax SNR $\varpi/\sigma_\varpi$")
    axs[1].set_ylabel("ESS / draws")
    axs[1].set_title("efficiency vs SNR (low SNR is where it bites)")

    shrink = imputation.post_var_plx[ok] / astrom_err[ok, 2] ** 2
    axs[2].hexbin(snr, shrink, gridsize=45, bins="log", cmap="magma")
    axs[2].set_xscale("log")
    axs[2].axhline(1.0, color=C_TRUTH, ls="--", lw=1.2)
    axs[2].set_xlabel(r"parallax SNR")
    axs[2].set_ylabel(r"Var$(\varpi\,|\,$obs$)\,/\,\sigma_\varpi^2$")
    axs[2].set_title("posterior shrinkage per star (1 = prior did nothing)")
    fig.suptitle(title or "E-step health", fontsize=10)
    return _finish(fig, out_path)


def plot_scores(eval_set, score_sets, out_path, title=""):
    """Where in the volume the score error lives, and how the distribution changes.

    The quantity mapped is the radial component of the gradient error, |d/dr of the
    difference in ln p|: radial from the Sun is the direction parallax noise acts along.
    `score_sets` maps a label to a `dlnp_deta` array on the evaluation set. If the set
    carries truth, errors are against it; otherwise differences are against the first entry,
    which then gets no panel of its own.
    """
    from deeppot.denoising import metrics as M

    eta = eval_set["eta"]
    ref = eval_set.get("truth", {}).get("dlnp_deta")
    ref_label, word = "truth", "error"
    if ref is None:
        word = "change"
        # Against the first entry, which is not drawn: its panel would be zero everywhere and
        # would set the colour scale to nothing, saturating the rest.
        ref_label, ref = next(iter(score_sets.items()))
        score_sets = dict(list(score_sets.items())[1:])

    fig, axs = plt.subplots(1, len(score_sets) + 1, figsize=(3.3 * (len(score_sets) + 1), 3.2),
                            layout="constrained", squeeze=False)
    axs = axs[0]
    lims = [(eta[:, 0].min(), eta[:, 0].max()), (eta[:, 1].min(), eta[:, 1].max())]
    vmax = None
    for ax, (label, s) in zip(axs, score_sets.items()):
        e = np.abs(M.heliocentric_components(eta, s - ref)[:, 0])
        total = np.histogram2d(eta[:, 0], eta[:, 1], bins=40, range=lims, weights=e)[0]
        count = np.histogram2d(eta[:, 0], eta[:, 1], bins=40, range=lims)[0]
        img = np.where(count > 5, total / np.maximum(count, 1), np.nan)
        if vmax is None:
            vmax = np.nanpercentile(img, 98)
        h = ax.imshow(img.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=vmax,
                      extent=[lims[0][0], lims[0][1], lims[1][0], lims[1][1]])
        ax.set_xlabel("x [kpc]")
        ax.set_title(f"{label}\nRMS {np.sqrt(np.mean(e ** 2)):.4f}", fontsize=9)
    axs[0].set_ylabel("y [kpc]")
    fig.colorbar(h, ax=axs[len(score_sets) - 1], label=f"|radial gradient {word}|\nvs {ref_label}")

    ax = axs[-1]
    for label, s in score_sets.items():
        e = np.abs(M.heliocentric_components(eta, s - ref)[:, 0])
        ax.hist(np.log10(np.maximum(e, 1e-8)), bins=50, histtype="step", lw=1.6, label=label)
    ax.set_xlabel(rf"$\log_{{10}}$ |radial gradient {word}|")
    ax.set_ylabel("eval points")
    ax.legend(fontsize=7)
    ax.set_title(f"{word} distribution")
    fig.suptitle(title or f"Score {word} against {ref_label}", fontsize=10)
    return _finish(fig, out_path)


def plot_marginals(samples, out_path, bins=60, title="", *, z_sun=utils.DEFAULT_Z_SUN):
    """1D marginals of several samples on shared axes. Truth / data / model at a glance."""
    labels = list(samples)
    names = ["x [kpc]", "y [kpc]", "z [kpc]", r"$v_x$", r"$v_y$", r"$v_z$"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.5), layout="constrained")
    ref = samples[labels[0]]
    for j, ax in enumerate(axs.ravel()):
        offset = z_sun if j == 2 else 0.
        lo, hi = np.percentile(ref[:, j] + offset, [0.5, 99.5])
        edges = np.linspace(lo, hi, bins)
        for i, lab in enumerate(labels):
            color = [C_TRUTH, C_DATA, C_MODEL, "#2b8a3e"][i % 4]
            ax.hist(samples[lab][:, j] + offset, bins=edges, density=True, histtype="step",
                    lw=1.5, color=color, label=lab)
        ax.set_xlabel(names[j])
        if j == 0:
            ax.legend(fontsize=7)
    fig.suptitle(title or "Phase-space marginals", fontsize=10)
    return _finish(fig, out_path)


# ----------------------------------------------------------------------------------------
# The DF itself: one iteration, and all iterations together
# ----------------------------------------------------------------------------------------
VIEW = ("d", "l", "b", "v_los", "v_l", "v_b")
LABEL = {"d": "d [kpc]", "l": r"$l - l_0$ [deg]", "b": "b [deg]",
         "v_los": r"$v_{\rm los}$ [km/s]", "v_l": r"$v_l$ [km/s]", "v_b": r"$v_b$ [km/s]",
         "x": "x [kpc] (to the Galactic centre)", "y": "y [kpc]"}
UNIT = {"d": "kpc", "l": "deg", "b": "deg", "v_los": "km/s", "v_l": "km/s", "v_b": "km/s",
        "x": "kpc", "y": "kpc"}
BLUR = {"d": "blurred by parallax", "l": "not blurred: control", "b": "not blurred: control",
        "v_los": "blurred by radial velocity", "v_l": "blurred by parallax",
        "v_b": "blurred by parallax"}
# Distance against the sky and face-on first: parallax noise streaks stars radially, along d
# at fixed (l, b). Then (d, v_l), where it streaks them along rays through the origin, since
# it scales d and v_l by the same factor.
MAP_PAIRS = (("d", "l"), ("d", "b"), ("x", "y"), ("d", "v_l"), ("d", "v_los"), ("v_l", "v_b"))
MAP_LIM = 0.5           # the fixed scale of every fractional-difference map, so frames compare
CLIP = {"d": (0.0, np.inf), "l": (-180.0, 180.0), "b": (-90.0, 90.0)}   # padded axis ranges
MIN_COUNT = 20          # a residual bin needs this many expected counts
N_QUANTILES = 512       # resolution of the 1-Wasserstein distance
N_SHOT_DRAWS = 5        # independent catalogue-sized truth samples behind the shot-noise line


def observable_view(eta, l0=0.0):
    """eta -> {d, l, b, v_los, v_l, v_b}: phase space along the directions the noise acts.

    `l` is relative to `l0` and wrapped to (-180, 180], so a footprint that straddles l = 0
    plots as one piece. (x, y) are heliocentric Galactic Cartesian, for the face-on view.
    Velocities are heliocentric, in km/s. (v_los, v_l, v_b) is an
    orthonormal split of the velocity: the unit vectors are the radial direction and the
    directions of increasing l and increasing b.
    """
    eta = np.asarray(eta, dtype=np.float64)
    x, v = eta[:, :3], eta[:, 3:] * astrometry.V_UNIT
    d = np.linalg.norm(x, axis=1)
    l, b, _ = utils.galactic_lon_lat(eta)
    lr, br = np.deg2rad(l), np.deg2rad(b)
    e_los = x / np.maximum(d, 1e-12)[:, None]
    e_l = np.stack([-np.sin(lr), np.cos(lr), np.zeros_like(lr)], axis=1)
    e_b = np.stack([-np.sin(br) * np.cos(lr), -np.sin(br) * np.sin(lr), np.cos(br)], axis=1)
    return {"d": d, "l": utils.wrap_delta_deg(l - l0), "b": b, "x": x[:, 0], "y": x[:, 1],
            "v_los": np.sum(v * e_los, axis=1), "v_l": np.sum(v * e_l, axis=1),
            "v_b": np.sum(v * e_b, axis=1)}


def split_truth(truth_file, n_shot, n_draws=N_SHOT_DRAWS, seed=0, rows=None):
    """Split the truth sample once, at random: (reference half, n_draws disjoint samples).

    `rows`, optional, are the truth file's rows to split instead of all of them, once each in
    the given order: `gaia_dataset.parent_rows` for a keep-weighted run.

    The reference half is what every distance is measured to. The shot samples come from the
    other half, so none of them shares a point with the reference; each has `n_shot` points,
    or fewer if the half cannot supply `n_draws` of that size.
    """
    import h5py
    with h5py.File(truth_file, "r") as f:
        eta = f["eta"][:]
    if rows is not None:
        eta = eta[rows]
    perm = np.random.default_rng(seed).permutation(len(eta))
    half = len(eta) // 2
    if not n_draws:
        return eta[perm[:half]], []
    pool = eta[perm[half:]]
    size = min(int(n_shot), len(pool) // n_draws)
    return eta[perm[:half]], [pool[i * size:(i + 1) * size] for i in range(n_draws)]


def _cut_sample(eta, distance_mask, r_max):
    if eta is None or (distance_mask is None and r_max is None):
        return eta
    inside, _ = utils.get_mask_eta(eta, distance_mask, r_max=r_max)
    return eta[inside]


def _sample_view(eta, refs):
    eta = _cut_sample(eta, refs.get("distance_mask"), refs.get("r_max"))
    return observable_view(eta, refs["l0"])


def load_references(train_file, truth_file=None, reference_samples=None,
                    density_reference=None, *, distance_mask=None, r_max=None,
                    include_shots=True, keep_cap=None):
    """The fixed samples every DF figure is drawn against.

    `obs` is the noisy catalogue the run was fitted to. The mock adds, from the truth file
    split once by `split_truth`:

    - `truth`: the reference half.
    - `shots`: independent samples the size of the catalogue. Their distance from `truth` is
      the shot noise of N stars. The catalogue's own clean positions are NOT used for this:
      they sit closer to the truth than an independent sample of the same size does (W1 in
      v_b 0.07 km/s against 0.13-0.16 over three draws), so they understate the shot noise.
    - `reference`, optional: draws from a flow trained without noise (`4_reference_flow`,
      then `dpot-denoise sample`). Its distance from `truth` adds that flow's fitting error
      to the shot noise, so it is the floor an EM model -- itself such a flow -- can reach.

    `density_reference`, optional on the mock: a catalogue of the same stars without noise
    (x0). It takes the truth file's place in every DF figure, split the same way, and the
    figures call it "x0". It shares the observed catalogue's selection exactly, which an
    independent truth sample need not: on the barred mock the truth set has 6.2% of its stars
    beyond 5 kpc and x0 2.5%, so against the truth every model looked short of far stars. The
    truth file still supplies the gradient metrics, which do not depend on the selection.

    `keep_cap`, for a run with `mstep.keep_weights`: its flow models every star, not the kept
    ones, so the observed catalogue is weighted by min(1/p_in, cap) and x0 by
    min(1/P_keep, cap), with the catalogue's parallax errors (`gaia_dataset.parent_rows`).
    Unweighted, both fall short of the flow beyond ~6 kpc, by 2x at 14 kpc on the barred mock,
    which reads as EM pushing stars out. An independent truth sample is not row-aligned with
    the catalogue, so it cannot be weighted and is drawn as it is.

    A distance mask and radius apply to each sample's own positions. Each sample is
    given in the observable view; `obs_eta`, `truth_eta` and `shots_eta` keep the corresponding
    Cartesian coordinates. The extra plots can skip the shot-noise views.
    """
    import h5py
    from deeppot.milkyway.gaia_dataset import keep_sigma_plx, parent_rows
    with h5py.File(train_file, "r") as f:
        obs = f["eta"][:]
        noise_multiplier = f["eta"].attrs.get("noise_multiplier")
        attrs = dict(f.attrs)
        sigma_plx = keep_sigma_plx(f) if keep_cap is not None else None
        train_ids = f["source_id"][:] if keep_cap is not None and "source_id" in f else None
    weighting = {}
    if keep_cap is not None:
        rows, weighting["catalogue"] = parent_rows(obs, attrs, cap=keep_cap)
        obs = obs[rows]
    # A run on data names its own catalogue as `truth_test`, to draw the evaluation points
    # from it. That file is the noisy catalogue, not a truth: drawing it as one would compare
    # every iteration with the blur it removes.
    if truth_file is not None and Path(truth_file).exists() and Path(train_file).exists() \
            and Path(truth_file).samefile(train_file):
        truth_file = None
    truth, shots = None, []
    density_file = density_reference if density_reference is not None else truth_file
    if density_file is not None and Path(density_file).exists():
        truth_rows = None
        if keep_cap is not None and density_reference is not None:
            with h5py.File(density_file, "r") as f:
                x0 = f["eta"][:]
                same = len(x0) == len(sigma_plx) and (
                    train_ids is None or "source_id" not in f or np.array_equal(f["source_id"][:], train_ids))
            if not same:
                raise ValueError(f"{density_file} is not row-aligned with {train_file}, so its stars' "
                                 "parallax errors, which weight it, are unknown")
            truth_rows, weighting["reference_catalogue"] = parent_rows(x0, attrs, sigma_plx, cap=keep_cap)
            del x0
        elif keep_cap is not None:
            print("  the truth sample is not the catalogue's stars, so it is drawn without the keep "
                  "weights; beyond ~6 kpc it falls short of a keep-weighted flow", flush=True)
        truth, shots = split_truth(density_file, len(obs),
                                   n_draws=N_SHOT_DRAWS if include_shots else 0, rows=truth_rows)
    reference = None
    if reference_samples is not None:
        if Path(reference_samples).exists():
            reference = np.load(reference_samples)
        else:
            print(f"  no reference samples at {reference_samples}; "
                  "the figures are drawn without the reference-flow floor", flush=True)
    obs = _cut_sample(obs, distance_mask, r_max)
    truth = _cut_sample(truth, distance_mask, r_max)
    reference = _cut_sample(reference, distance_mask, r_max)
    shots = [_cut_sample(s, distance_mask, r_max) for s in shots]
    if not len(obs) or (truth is not None and not len(truth)):
        raise ValueError("No catalogue stars in the plotting volume")
    lon = np.deg2rad(utils.galactic_lon_lat(obs)[0])
    l0 = float(np.rad2deg(np.arctan2(np.sin(lon).mean(), np.cos(lon).mean())))
    view = lambda e: None if e is None else observable_view(e, l0)
    obs_view = view(obs)
    truth_view = view(truth)
    # Ranges from the observed catalogue: the blur widens it, so it covers the truth too,
    # tails included, and the tails are where over- and under-deconvolution show first.
    # Against x0 they come from x0 plus 10% each side instead: at twice the Gaia errors the
    # observed d reaches 12 kpc where x0 stops at 6.4, which left half of every panel empty.
    span = {c: np.percentile(obs_view[c], [0.1, 99.9]) for c in VIEW + ("x", "y")}
    if density_reference is not None and truth is not None:
        for c in span:
            lo, hi = np.percentile(truth_view[c], [0.1, 99.9])
            pad = 0.1 * (hi - lo)
            span[c] = np.clip([lo - pad, hi + pad], *CLIP.get(c, (-np.inf, np.inf)))
    if r_max is not None:
        span["d"] = (0.0, r_max)
    edges = {c: np.linspace(*span[c], 61) for c in span}
    if noise_multiplier is None:
        m = re.search(r"noise[_-]?(\d+(?:\.\d+)?)", Path(train_file).stem)
        noise_multiplier = float(m.group(1)) if m else None
    obs_label = f"x{float(noise_multiplier):g}" if noise_multiplier is not None else "observed"
    if weighting:
        obs_label += " / p_in"
    sources = {"catalogue": train_file, "reference_catalogue": density_file if truth is not None else None,
               "x0_flow_samples": reference_samples if reference is not None else None,
               "distance_mask": distance_mask, "keep_weighting": weighting or None}
    return {"obs_label": obs_label,
            "obs": obs_view, "truth": truth_view, "shots": [view(s) for s in shots],
            "reference": view(reference),
            "obs_eta": obs, "truth_eta": truth, "shots_eta": shots,
            "l0": l0, "edges": edges,
            "distance_mask": distance_mask, "r_max": r_max, "sources": sources,
            "ref": truth_view if truth_view is not None else obs_view,
            "ref_label": (obs_label if truth is None else
                          ("x0 / P_keep" if "reference_catalogue" in weighting else "x0")
                          if density_reference is not None else "truth"),
            "ref_desc": ("the observed catalogue" if truth is None else
                         "x0, the same stars without noise" if density_reference is not None
                         else "an independent truth sample")
                        + (", weighted to the population before the parallax edge"
                           if weighting else "")}


def _residual(n_a, n_ref, n_min=None, min_count=MIN_COUNT):
    """Fractional difference of two histograms, its Poisson sigma, and a debiased rms.

    Returns (r, sigma, rms). `r = p_a / p_ref - 1` per bin, NaN where a sample of `n_min`
    points would expect fewer than `min_count` counts. Pass the size of the SMALLEST sample
    in a figure as `n_min`, so every curve in it is judged over the same bins; by default a
    sample is judged over its own. Without that, a 5% wider sample scored 0.036 at 20k
    points and 0.079 at 200k (2D, 40x40 bins): the smaller sample lost the tails, which is
    where the difference lives.

    `rms` is the count-weighted rms of `r` with the Poisson variance subtracted, so a bigger
    sample is not flattered by its lower noise. With a shared mask at 63k points, a 5% wider
    sample scores 0.067 (1D) and 0.056-0.062 (2D) at both 63k and 200k points, and a sample
    of the reference itself stays below 0.023 in 90% of draws. Differences below ~0.02 are
    noise at catalogue size.
    """
    n_a, n_ref = np.asarray(n_a, dtype=float), np.asarray(n_ref, dtype=float)
    tot_a, tot_ref = max(n_a.sum(), 1.0), max(n_ref.sum(), 1.0)
    exp_a = n_ref * tot_a / tot_ref
    n_min = tot_a if n_min is None else n_min
    good = (n_ref >= min_count) & (n_ref * n_min / tot_ref >= min_count)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(good, (n_a / tot_a) / (n_ref / tot_ref) - 1.0, np.nan)
        sig = np.where(good, np.sqrt(1.0 / exp_a + 1.0 / n_ref), np.nan)
    w = np.where(good, n_ref, 0.0)
    rms = np.sqrt(max(np.nansum(w * (r ** 2 - sig ** 2)) / max(w.sum(), 1.0), 0.0))
    return r, sig, float(rms)


def _quantiles(x):
    return np.quantile(x, (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES)


def _w1(q_a, q_b):
    """1-Wasserstein distance between two 1D samples, from their quantiles. Units of x."""
    return float(np.mean(np.abs(q_a - q_b)))


def _lim(*residuals, floor=0.05, cap=1.0):
    """A symmetric axis limit that shows the bulk of the residuals, not one outlier bin."""
    vals = [np.nanpercentile(np.abs(r), 95) for r in residuals if np.isfinite(r).any()]
    return float(np.clip(1.2 * max(vals, default=floor), floor, cap))


def plot_iteration(run_dir, k, refs, chain="full", overwrite=False, out_dir=None):
    """Both per-iteration DF figures, from the samples the driver saved. CPU only.

    Into `plots/iterations/` by default; `extra-plots` draws its own into
    `plots_extra/iterations/`, so it can change the reference without touching `plots/`.
    """
    run_dir = Path(run_dir)
    out = Path(out_dir) if out_dir is not None else run_dir / "plots" / "iterations"
    paths = (out / f"iter_{k:03d}_marginals.png", out / f"iter_{k:03d}_maps.png")
    if not overwrite and all(p.exists() for p in paths):
        return paths
    cdir = run_dir / "chains" / chain
    view = _sample_view(np.load(cdir / f"iter_{k:03d}" / "samples.npy"), refs)
    plot_df_marginals(view, refs, k, paths[0])
    plot_df_maps(view, refs, k, paths[1], prev_view=_previous_view(cdir, k, refs))
    return paths


def _previous_view(cdir, k, refs):
    prev = cdir / f"iter_{k - 1:03d}" / "samples.npy"
    if refs["truth"] is None and k > 0 and prev.exists():
        return _sample_view(np.load(prev), refs)
    return None


def _comparison_guides(refs):
    guides = []
    if refs["truth"] is not None:
        guides.append((refs.get("obs_label", "observed"), refs["obs"], C_DATA, "-"))
    if refs["reference"] is not None:
        guides.append(("Flow trained on x0", refs["reference"], C_FLOOR, "--"))
    return guides


def _marginal_comparison(refs, views):
    """Bin the guides and every frame once, with the same residual support."""
    ref = refs["ref"]
    guides = _comparison_guides(refs)
    n_min = min(len(s["d"]) for s in [*views, *(s for _, s, _, _ in guides)])
    panels = {}
    for c in VIEW:
        edges = refs["edges"][c]
        width = np.diff(edges)
        n_ref = np.histogram(ref[c], edges)[0]
        density_ref = n_ref / max(n_ref.sum(), 1) / width

        def compare(view):
            n = np.histogram(view[c], edges)[0]
            return n / max(n.sum(), 1) / width, _residual(n, n_ref, n_min)[0]

        guide_stats = [compare(view) for _, view, _, _ in guides]
        comparisons = [(name, color, ls, *stats)
                       for (name, _, color, ls), stats in zip(guides, guide_stats)]
        frames = [compare(view) for view in views]
        densities, residuals = zip(*guide_stats, *frames)
        density_max = 1.06 * max(d.max() for d in (density_ref, *densities))
        panels[c] = (density_ref, comparisons, frames, density_max, _lim(*residuals))
    return panels


def _draw_df_marginals(refs, panels, frame, k, out_path, label=None):
    title = f"DF marginals, {label}" if label else f"DF marginals at EM iteration {k}"
    if refs.get("r_max") is not None:
        title += f" · {refs['r_max']:g} kpc production volume"
    fig = plt.figure(figsize=(13, 8))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.075, top=0.88,
                        hspace=0.40, wspace=0.30)
    gs = fig.add_gridspec(4, 3, height_ratios=[3, 1.5, 3, 1.5])
    for j, c in enumerate(VIEW):
        top = fig.add_subplot(gs[2 * (j // 3), j % 3])
        bot = fig.add_subplot(gs[2 * (j // 3) + 1, j % 3], sharex=top)
        edges = refs["edges"][c]
        mid = 0.5 * (edges[1:] + edges[:-1])
        density_ref, guides, frames, density_max, lim = panels[c]
        top.stairs(density_ref, edges, color=C_TRUTH, lw=1.8, label=refs["ref_label"])
        model = ("Averaged flow" if label else "EM flow", C_MODEL, "-", *frames[frame])
        for name, color, ls, density, residual in [*guides, model]:
            top.stairs(density, edges, color=color, lw=1.3, ls=ls, label=name)
            bot.plot(mid, residual, color=color, lw=1.3, ls=ls)
        bot.axhline(0.0, color=C_GUIDE, lw=0.8)
        top.set_ylim(0, density_max)
        bot.set_ylim(-lim, lim)
        bot.set_xlim(edges[0], edges[-1])
        bot.set_xlabel(LABEL[c])
        top.tick_params(labelbottom=False)
        if j % 3 == 0:
            top.set_ylabel("density")
            bot.set_ylabel(f"/ {refs['ref_label']} - 1")
        if j == 0:
            handles, labels = top.get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955),
                       ncols=len(labels), frameon=False)
    fig.suptitle(title, fontsize=12)
    return _finish(fig, out_path, tight=False)


def plot_df_marginals(view, refs, k, out_path, label=None):
    """One standalone frame with density and fractional difference from the reference."""
    return _draw_df_marginals(refs, _marginal_comparison(refs, [view]), 0, k, out_path, label)


def plot_df_series(run_dir, refs, out_dir, iterations=None, chain="full", *,
                   frames_dir=None, average_window=None):
    """Draw the iteration and average frames on shared marginal axes for the GIF."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    cdir = run_dir / "chains" / chain
    files = {int(f.parent.name[5:]): f for f in sorted(cdir.glob("iter_*/samples.npy"))}
    views = {k: _sample_view(np.load(f), refs) for k, f in files.items()
             if iterations is None or k in iterations}
    avg = cold_average(run_dir, chain, average_window=average_window)
    average_view = [_sample_view(avg[1], refs)] if avg is not None else []
    all_views = [*views.values(), *average_view]
    if not all_views:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = _marginal_comparison(refs, all_views)
    folder = Path(frames_dir or out_dir) / "iterations"
    for frame, (k, view) in enumerate(views.items()):
        _draw_df_marginals(refs, panels, frame, k, folder / f"iter_{k:03d}_marginals.png")
        prev_view = None
        if refs["truth"] is None:
            prev_view = views.get(k - 1)
            if prev_view is None:
                prev_view = _previous_view(cdir, k, refs)
        plot_df_maps(view, refs, k, folder / f"iter_{k:03d}_maps.png",
                     prev_view=prev_view)
    if avg is not None:
        _draw_df_marginals(refs, panels, len(views), None, out_dir / "average_marginals.png",
                           label=avg[0])
        plot_df_maps(average_view[0], refs, None, out_dir / "average_maps.png", label=avg[0])
    limits = {c: {"x": refs["edges"][c][[0, -1]].tolist(), "density": [0, peak],
                  "residual": [-lim, lim]} for c, (_, _, _, peak, lim) in panels.items()}
    utils.write_metadata({
        "sources": {name: os.path.relpath(path, out_dir)
                    for name, path in refs.get("sources", {}).items() if path is not None},
        "run": os.path.relpath(run_dir, out_dir), "chain": chain,
        "r_max_kpc": refs.get("r_max"), "iterations": list(views),
        "average": avg[0] if avg is not None else None,
        "marginal_limits": limits,
    }, out_dir / "metadata.json")


def plot_df_maps(view, refs, k, out_path, prev_view=None, bins=50, label=None):
    """2D projections at one iteration, against the reference, on a fixed layout.

    Rows: `MAP_PAIRS`. Columns on the mock: the reference, the observed catalogue and the
    model (log density, one scale per row), then observed / reference - 1 and model /
    reference - 1, on the fixed scale +-MAP_LIM so the frames of an animation compare.
    Without truth the reference is the observed data, and the last column is iteration k /
    iteration k-1 - 1. Grey bins are empty, or have too few expected counts to say anything.
    The figure is not tight-cropped, so every frame has the same geometry.
    """
    ref, has_truth = refs["ref"], refs["truth"] is not None
    name = label or f"iteration {k}"
    rl = refs["ref_label"]
    observed = refs.get("obs_label", "observed")
    dens = [(rl, ref)] + ([(observed, refs["obs"])] if has_truth else []) + [(name, view)]
    diffs = ([(f"{observed} / {rl}", refs["obs"], ref)] if has_truth else []) + \
        [(f"{name} / {rl}", view, ref)]
    if not has_truth and prev_view is not None:
        diffs.append((f"iteration {k} / iteration {k - 1}", view, prev_view))
    n_min = min(len(s["d"]) for _, s in dens)
    ncol = len(dens) + len(diffs)
    fig, axs = plt.subplots(len(MAP_PAIRS), ncol, figsize=(3.8 * ncol, 3.3 * len(MAP_PAIRS)),
                            squeeze=False)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.955, bottom=0.055, wspace=0.42,
                        hspace=0.42)
    for i, (cx, cy) in enumerate(MAP_PAIRS):
        ex = np.linspace(refs["edges"][cx][0], refs["edges"][cx][-1], bins + 1)
        ey = np.linspace(refs["edges"][cy][0], refs["edges"][cy][-1], bins + 1)
        extent = (ex[0], ex[-1], ey[0], ey[-1])
        cache = {}

        def hist(s):
            if id(s) not in cache:
                cache[id(s)] = np.histogram2d(s[cx], s[cy], bins=(ex, ey))[0]
            return cache[id(s)]

        peak = max((hist(ref) / max(hist(ref).sum(), 1)).max(), 1e-12)
        norm = matplotlib.colors.LogNorm(vmin=1e-4 * peak, vmax=peak)
        for j, (title, s) in enumerate(dens):
            p = hist(s) / max(hist(s).sum(), 1)
            im = axs[i, j].imshow(np.ma.masked_less_equal(p.T, 0.0), origin="lower",
                                  aspect="auto", extent=extent, norm=norm, cmap="viridis")
            axs[i, j].set_title(title, fontsize=9)
        fig.colorbar(im, ax=axs[i, len(dens) - 1], fraction=0.05, pad=0.02,
                     label="fraction per bin")
        for j, (title, a, b) in enumerate(diffs, start=len(dens)):
            r, _, rms = _residual(hist(a), hist(b), n_min)
            im = axs[i, j].imshow(r.T, origin="lower", aspect="auto", extent=extent,
                                  cmap="RdBu_r", vmin=-MAP_LIM, vmax=MAP_LIM)
            axs[i, j].set_title(f"{title} - 1\nPoisson-corrected RMS {rms:.3f}", fontsize=9)
        fig.colorbar(im, ax=axs[i, -1], fraction=0.05, pad=0.02, label="fractional difference")
        for ax in axs[i]:
            ax.set_xlabel(LABEL[cx], fontsize=8)
            ax.set_facecolor("#e8e8e8")
        axs[i, 0].set_ylabel(LABEL[cy])
    title = f"DF projections, {label}" if label else f"DF projections at EM iteration {k}"
    if refs.get("r_max") is not None:
        title += f" · {refs['r_max']:g} kpc production volume"
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.006, "Colours show raw residuals. Only the RMS is corrected for "
             "expected Poisson variance.", ha="center", fontsize=9)
    return _finish(fig, out_path, tight=False, dpi=90)


def plot_convergence(run_dir, refs, chain="full", out_path=None):
    """Every iteration at once, one column per coordinate. Four rows on the mock.

    Row 1, the shape of the DF: fractional difference from the reference, coloured by
    iteration.

    Row 2, how far it is from the truth: the 1-Wasserstein distance in the coordinate's own
    units, against up to three guides --- the noisy catalogue where denoising starts, N
    independent truth samples, and the flow of the same architecture trained on no noise,
    which adds that flow's fitting error to the shot noise and so is the floor an EM model
    can reach. The grey band is the full range of those independent truth samples: how far
    apart two correct models of this many stars land by chance. A curve inside the band is
    as close to the truth as the sample size allows. A blurred coordinate should fall from
    the first toward the last. l and b are not blurred, so theirs should not move at all.

    Row 3, the gradient the potential fit actually consumes: the median absolute error of
    that column's component of `d ln p / d eta`, divided by the floor flow's error in the
    same component, so 1.0 is the floor. The mean over all six components is repeated in
    every panel, because that is the number `selection`'s truth rule reads. Square markers
    repeat the component inside each distance shell of `eval.shells_kpc`: the blur grows as
    d^2, so the outer shell shows the denoising that the whole volume dilutes.

    Row 4, the log-density itself: the median absolute error of `ln p` and `ln f` over the
    floor's. One column wide on purpose, so its iteration axis reads at the same scale as the
    row above; the rest of the row is left empty rather than stretching one curve over six
    columns.

    **Rows 1 and 2 can look healthy while rows 3 and 4 diverge**, and on the 6D mock at Gaia's noise they do:
    every 1D marginal stays inside its Monte Carlo scatter from iteration 2 to 20 while the
    gradient error triples. Over-sharpening adds fine structure, which barely moves a
    quantile. Read rows 3 and 4 for the decision and rows 1 and 2 for what went wrong.

    Row 5, needing no truth: the sharpness, median |d ln p/d eta| per component divided by
    its iteration-0 value. `pos_l` and `pos_b` are marked as controls, because nothing in
    the E-step moves l or b -- sharpening there did not come from deconvolution. On the mock
    the dotted line is the truth's own sharpness, i.e. where the model should end up.

    Vertical lines mark where each truth-free rule in `selection` would stop, so a real run
    shows what it would have picked without ever seeing the truth; they are listed in the
    second row's legend. Rows 3 and 4 need truth
    and are dropped without it; row 2 then becomes the distance moved since the previous
    iteration.
    """
    run_dir = Path(run_dir)
    files = sorted((run_dir / "chains" / chain).glob("iter_*/samples.npy"))
    if not files:
        return None
    # Where the truth-free rules would stop, and the truth series for rows 3-4. Both read
    # history.jsonl, which a run being re-plotted from samples alone may not have.
    picks, hist = {}, {}
    try:
        hist = selection.load_history(run_dir)
        picks = {r: s["iteration"] for r, s in selection.report(run_dir).items()
                 if s.get("iteration", -1) >= 0}
    except Exception:
        pass
    ks_h, eof_mean = selection.series(hist, *selection.TRUTH_KEY)
    eof = {c: selection.series(hist, "truth_metrics", "grad_lnp", "error_over_floor", c)[1]
           for c in VIEW_COMPONENTS}
    shell_eof = {s: {c: selection.series(hist, "truth_metrics", "grad_lnp_shells", s,
                                         "error_over_floor", c)[1] for c in VIEW_COMPONENTS}
                 for s in selection.shell_keys(hist)}
    dens = {q: selection.series(hist, "truth_metrics", q, "error_over_floor")[1]
            for q in ("lnp", "lnf")}
    mag = {c: selection.series(hist, "truth_free_metrics", "grad_lnp_magnitude", c)[1]
           for c in VIEW_COMPONENTS}
    mag_truth = {c: selection.series(hist, "truth_metrics", "grad_lnp",
                                     "median_abs_truth", c)[1] for c in VIEW_COMPONENTS}
    truth_rows = bool(np.isfinite(eof_mean).any())
    sharp_row = all(len(mag[c]) and np.isfinite(mag[c][0]) and mag[c][0] > 0
                    for c in VIEW_COMPONENTS)

    ks = np.array([int(f.parent.name.split("_")[1]) for f in files])
    views = [observable_view(np.load(f), refs["l0"]) for f in files]
    ref, has_truth = refs["ref"], refs["truth"] is not None
    guides = []                 # (label, [views], colour, linestyle), mock only
    if has_truth:
        guides.append((refs.get("obs_label", "observed"),
                       [refs["obs"]], C_DATA, "--"))
        if refs["shots"]:
            guides.append((f"{refs['ref_label']}: N independent samples", refs["shots"],
                           C_TRUTH, ":"))
        if refs["reference"] is not None:
            guides.append(("floor: flow trained on no noise", [refs["reference"]],
                           C_FLOOR, "--"))
    n_min = min([len(v["d"]) for v in views] + [len(g[1][0]["d"]) for g in guides])
    cmap = plt.get_cmap("viridis")

    heights = [1, 1] + ([1, 1] if truth_rows else []) + ([1] if sharp_row else [])
    n_rows = len(heights)
    # The colorbar gets its own gridspec column. Handing it `ax=axs[0, :]` instead steals
    # width from the first row only, which leaves every row below it a different width.
    fig = plt.figure(figsize=(3.7 * len(VIEW), 2.7 * sum(heights)), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.005, hspace=0.02)
    gs = fig.add_gridspec(n_rows, len(VIEW) + 1, height_ratios=heights,
                          width_ratios=[1] * len(VIEW) + [0.045])
    axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(len(VIEW))] for i in range(2)])
    for j, c in enumerate(VIEW):
        e = refs["edges"][c]
        mid = 0.5 * (e[1:] + e[:-1])
        n_ref = np.histogram(ref[c], e)[0]
        top, bot = axs[0, j], axs[1, j]
        rs = []
        for i, v in enumerate(views):
            rs.append(_residual(np.histogram(v[c], e)[0], n_ref, n_min)[0])
            top.plot(mid, rs[-1], color=cmap(i / max(len(views) - 1, 1)), lw=1.1)
        q = [_quantiles(v[c]) for v in views]
        if has_truth:
            q_ref = _quantiles(ref[c])
            bot.plot(ks, [_w1(qi, q_ref) for qi in q], "o-", color=C_MODEL, ms=3.5, lw=1.4,
                     label="model")
            for label, group, color, ls in guides:
                rs.append(_residual(np.histogram(group[0][c], e)[0], n_ref, n_min)[0])
                top.plot(mid, rs[-1], color=color, ls=ls, lw=1.2, label=label)
                vals = [_w1(_quantiles(g[c]), q_ref) for g in group]
                bot.axhline(np.mean(vals), color=color, ls=ls, lw=1.3,
                            label=f"{label} (mean of {len(vals)})" if len(vals) > 1 else label)
                if len(vals) > 1:
                    bot.axhspan(min(vals), max(vals), color=color, alpha=0.12, lw=0,
                                label=f"their full range, {len(vals)} draws")
            bot.set_ylabel(f"W1 to {refs['ref_label']} [{UNIT[c]}]", fontsize=8)
        else:
            bot.plot(ks[1:], [_w1(q[i], q[i - 1]) for i in range(1, len(q))], "o-",
                     color=C_MODEL, ms=3.5, lw=1.4)
            bot.set_ylabel(f"W1 moved since previous [{UNIT[c]}]", fontsize=8)
        # Constrained layout reserves a column gap wide enough for the longest tick label,
        # so fewer and shorter labels give width back to the panels. The shared exponent
        # only fires when W1 gets small enough to need it; six ticks is what actually
        # narrows the gap here.
        bot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6))
        bot.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
        bot.yaxis.get_offset_text().set_fontsize(7)
        lim = _lim(*rs)
        top.axhline(0.0, color=C_GUIDE, lw=0.8)
        top.set_ylim(-lim, lim)
        top.set_title(f"{LABEL[c]}\n{BLUR[c]}", fontsize=9)
        top.set_xlabel(LABEL[c], fontsize=8)
        top.tick_params(labelsize=8)
        rules = _rule_lines(bot, picks)
        # Headroom for the two legends, so they sit above the curves instead of on them.
        bot.set_ylim(0, bot.get_ylim()[1] * (1.6 if j in (0, 1) else 1.0))
        _iteration_axis(bot, xlabel=not truth_rows)
    axs[0, 0].set_ylabel(f"/ {refs['ref_label']} - 1")
    if has_truth:
        axs[1, 0].legend(fontsize=6.5, loc="upper right", frameon=False,
                         labelspacing=0.3, handlelength=1.6)
    if picks:
        leg = axs[1, 1].legend(*rules, title="stopping criteria:", fontsize=6.5,
                               title_fontsize=6.5, loc="upper left", frameon=False,
                               labelspacing=0.3, handlelength=1.6)
        leg._legend_box.align = "left"

    if truth_rows:
        for j, c in enumerate(VIEW_COMPONENTS):
            ax = fig.add_subplot(gs[2, j])
            ax.axhline(1.0, color=C_FLOOR, ls="--", lw=1.2,
                       label="floor: flow trained on no noise" if j == 0 else None)
            ax.plot(ks_h, eof_mean, "-", color=C_GUIDE, lw=1.2,
                    label="mean of all six" if j == 0 else None)
            ax.plot(ks_h, eof[c], "o-", color=C_MODEL, ms=3.5, lw=1.4,
                    label="this component" if j == 0 else None)
            for (s, per), ls in zip(shell_eof.items(), SHELL_LS):
                ax.plot(ks_h, per[c], marker="s", ls=ls, color=C_MODEL, ms=3, lw=1.2, alpha=0.85,
                        label=f"this component, {s}" if j == 0 else None)
            _rule_lines(ax, picks)
            _iteration_axis(ax)
            # Capped at 1.5. Past that the model is so far gone that the only question left
            # is when it left the floor, and an unclipped axis squashes that against 1.
            _floor_axis(ax, eof[c], eof_mean, *[per[c] for per in shell_eof.values()])
            ax.set_ylabel(f"median |error of {GRAD_LABEL[c]}| / floor", fontsize=7.5)
            if j == 0:
                ax.legend(fontsize=6.5, loc="upper left", frameon=False,
                          labelspacing=0.3, handlelength=1.6)

        # One column wide, so the iteration axis is at the same scale as the row above it.
        ax = fig.add_subplot(gs[3, 0])
        ax.axhline(1.0, color=C_FLOOR, ls="--", lw=1.2, label="floor")
        ax.plot(ks_h, dens["lnp"], "o-", color=C_MODEL, ms=3.5, lw=1.4, label=r"$\ln p(v|x)$")
        ax.plot(ks_h, dens["lnf"], "s--", color=C_DATA, ms=3.5, lw=1.3, label=r"$\ln f(x,v)$")
        _rule_lines(ax, picks)
        _iteration_axis(ax)
        _floor_axis(ax, dens["lnp"], dens["lnf"])
        ax.set_ylabel("median |error of flow density| / floor", fontsize=7.5)
        ax.legend(fontsize=6.5, loc="upper left", frameon=False, ncol=3, handlelength=1.6)

    if sharp_row:
        row = 2 + (2 if truth_rows else 0)
        for j, c in enumerate(VIEW_COMPONENTS):
            ax = fig.add_subplot(gs[row, j])
            control = c in selection.CONTROL_COMPONENTS
            ax.axhline(1.0, color=C_GUIDE, lw=0.9,
                       label="iteration 0" if j == 0 else None)
            if np.isfinite(mag_truth[c]).any():
                ax.axhline(np.nanmedian(mag_truth[c]) / mag[c][0], color=C_TRUTH, ls=":",
                           lw=1.3, label="truth" if j == 0 else None)
            ax.plot(ks_h, mag[c] / mag[c][0], "o-", ms=3.5, lw=1.4, color=C_MODEL,
                    label="model" if j == 0 else None)
            _rule_lines(ax, picks)
            _iteration_axis(ax)
            # The curve is the model here as everywhere else, so it keeps the model's
            # colour. A control panel is marked by its own background, not by its line.
            if control:
                ax.set_facecolor("#fbeef8")
            ax.set_title(f"{c.replace('_', ' ')}"
                         f"{' -- control: the E-step cannot move it' if control else ''}",
                         fontsize=9, color=C_CONTROL if control else "black")
            if j == 0:
                ax.set_ylabel(r"sharpness: median $|\partial\ln p/\partial\eta|$"
                              "\n/ iteration 0", fontsize=8)
                ax.legend(fontsize=6.5, loc="upper left", frameon=False,
                          labelspacing=0.3, handlelength=1.6)

    norm = matplotlib.colors.Normalize(ks.min(), max(ks.max(), ks.min() + 1))
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                 cax=fig.add_subplot(gs[0, -1]), label="EM iteration")
    fig.suptitle(f"Convergence of the DF: {run_dir.name}", fontsize=11)
    return _finish(fig, out_path or run_dir / "plots" / "convergence.png")


FLOOR_AXIS_TOP = 1.5


def _floor_axis(ax, *series):
    """A ratio-to-floor axis, capped so the interesting range near 1 is readable."""
    lo = np.nanmin([np.nanmin(x) for x in series if np.isfinite(x).any()] or [1.0])
    ax.set_ylim(min(lo, 1.0) - 0.04, FLOOR_AXIS_TOP)


def _rule_lines(ax, picks):
    """Mark where each truth-free rule would stop. Returns (handles, labels) for a legend."""
    handles = []
    for r, k_pick in picks.items():
        colour, ls = RULE_STYLE.get(r, (C_GUIDE, "-"))
        handles.append(ax.axvline(k_pick, color=colour, ls=ls, lw=1.2, alpha=0.8))
    return handles, [f"{r} -> {k}" for r, k in picks.items()]


def _iteration_axis(ax, xlabel=True):
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.tick_params(labelsize=8)
    if xlabel:
        ax.set_xlabel("EM iteration", fontsize=9)


# ----------------------------------------------------------------------------------------
# The averaged flow of a cold-start run
# ----------------------------------------------------------------------------------------
def _average_iterations(run_dir, on_disk, window):
    if window is None:
        first, last = selection.averaging_window(run_dir, last=on_disk[-1])
        return [k for k in on_disk if first <= k <= last]
    first, last = window
    available = [k for k in on_disk if first <= k <= last]
    if first < 1 or last <= first or len(available) != last - first + 1:
        raise ValueError("The average window must contain at least two consecutive saved "
                         "EM iterations starting at iteration 1 or later.")
    return available


def cold_average(run_dir, chain="full", *, average_window=None):
    """(label, samples) for the averaged flow of a cold-start run, or None for a warm one.

    The averaged flow is the equal-weight mixture of the requested iterations, defaulting
    to `selection.averaging_window`. Sampling it is pooling an equal share of each
    iteration's saved draws, as many in total as one iteration saved, so its figures carry
    the same shot noise as a single iteration's. (The mixture averages densities. The
    gradient averages that `selection` quotes average scores, which is the geometric mean of
    the densities instead; with iterations 2% apart the two are indistinguishable.)
    """
    run_dir = Path(run_dir)
    if not selection.is_cold_start(run_dir):
        if average_window is not None:
            raise ValueError("An average window requires a cold-start EM run.")
        return None
    files = {int(f.parent.name[5:]): f for f in
             sorted((run_dir / "chains" / chain).glob("iter_*/samples.npy"))}
    if len(files) < 2 and average_window is None:
        return None
    ks = _average_iterations(run_dir, sorted(files), average_window)
    draws = [np.load(files[k]) for k in ks]
    share = min(len(d) for d in draws) // len(draws)
    # Every iteration draws from the same seed, so row i of each file is the same base
    # point pushed through a different flow. Taking the first `share` rows of each would
    # pool near-copies of one small sample; a different slice from each iteration pools
    # independent points.
    return (f"averaged flow, EM iterations {ks[0]}-{ks[-1]}",
            np.concatenate([d[j * share:(j + 1) * share] for j, d in enumerate(draws)]))


def plot_average_df(run_dir, refs, out_dir=None):
    """The DF marginals and projections of the averaged flow, into `plots_extra/`."""
    avg = cold_average(run_dir)
    if avg is None:
        return None
    label, samples = avg
    out_dir = Path(out_dir or Path(run_dir) / "plots_extra")
    view = _sample_view(samples, refs)
    return (plot_df_marginals(view, refs, None, out_dir / "average_marginals.png", label=label),
            plot_df_maps(view, refs, None, out_dir / "average_maps.png", label=label))


# ----------------------------------------------------------------------------------------
# Velocity spread against distance, and the spread between the plateau iterations
# ----------------------------------------------------------------------------------------
SPREAD_MIN_COUNT = 100      # a distance bin needs this many stars in the smallest sample


def _binned_std(v, comp, edges):
    """Standard deviation of `comp` and count in each distance bin."""
    i = np.digitize(v["d"], edges) - 1
    ok = (i >= 0) & (i < len(edges) - 1)
    m = len(edges) - 1
    x = np.asarray(v[comp], dtype=np.float64)[ok]
    n = np.bincount(i[ok], minlength=m).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(i[ok], x, minlength=m) / n
        var = np.bincount(i[ok], x * x, minlength=m) / n - mean ** 2
    return np.sqrt(np.maximum(var, 0.0)), n


def plot_velocity_spread(run_dir, refs, chain="full", out_path=None, dd=0.25, *,
                         average_window=None):
    """The velocity dispersion in shells of distance, at every iteration.

    Parallax noise turns into tangential-velocity noise that grows with distance (v_tan =
    K d mu, and d's relative error grows with d), so the observed v_l and v_b spreads rise
    above the reference more the farther out; v_los is blurred by the radial-velocity error
    alone, about evenly in d. The EM should bring each iteration's curve down onto the
    reference. The top shows the standard deviation and the bottom its fractional
    difference from the reference. Every iteration and the floor flow draw from the same
    base points, so they share sampling noise.
    Distances are each sample's own, so stars a blur moved across a bin edge count where
    they were moved to: near the outer edge of the selection the observed curve mixes both.
    """
    run_dir = Path(run_dir)
    files = sorted((run_dir / "chains" / chain).glob("iter_*/samples.npy"))
    if not files:
        return None
    ref = refs["ref"]
    ks = [int(f.parent.name.split("_")[1]) for f in files]
    views = [_sample_view(np.load(f), refs) for f in files]
    end = refs.get("r_max")
    if end is None:
        end = dd * max(1, np.ceil(np.percentile(ref["d"], 99.5) / dd))
    edges = np.r_[np.arange(0.0, end, dd), end]
    mid = 0.5 * (edges[1:] + edges[:-1])
    guides = _comparison_guides(refs)
    avg = cold_average(run_dir, chain, average_window=average_window)
    if avg is not None:
        guides.append((avg[0].replace("averaged", "Averaged", 1),
                       _sample_view(avg[1], refs), C_MODEL, "-"))
    n_model = min(len(v["d"]) for v in views)
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(min(ks), max(max(ks), min(ks) + 1))

    fig, axs = plt.subplots(2, len(SPREAD_COMPONENTS), figsize=(5 * len(SPREAD_COMPONENTS), 7),
                            sharex=True, height_ratios=[3, 2], layout="constrained")
    for j, c in enumerate(SPREAD_COMPONENTS):
        s_ref, n_ref = _binned_std(ref, c, edges)
        n_exp = n_ref * n_model / max(n_ref.sum(), 1)
        good = (n_exp >= SPREAD_MIN_COUNT) & (s_ref > 0)
        s_ref = np.where(good, s_ref, np.nan)
        top, bot = axs[0, j], axs[1, j]
        top.plot(mid, s_ref, color=C_TRUTH, lw=2.2, label=refs["ref_label"], zorder=5)
        for k, v in zip(ks, views):
            s = _binned_std(v, c, edges)[0]
            col = cmap(norm(k))
            top.plot(mid, np.where(good, s, np.nan), color=col, lw=0.9)
            bot.plot(mid, np.where(good, s / s_ref - 1, np.nan), color=col, lw=0.9)
        for label, v, col, ls in guides:
            s = np.where(good, _binned_std(v, c, edges)[0], np.nan)
            top.plot(mid, s, color=col, ls=ls, lw=1.8, label=label, zorder=4)
            bot.plot(mid, s / s_ref - 1, color=col, ls=ls, lw=1.8, zorder=4)
        bot.axhline(0.0, color=C_GUIDE, lw=0.8)
        top.set_title(LABEL[c])
        if j == 0:
            top.set_ylabel("Standard deviation [km/s]")
            bot.set_ylabel(f"/ {refs['ref_label']} - 1")
        bot.set_xlabel(LABEL["d"])
        if refs.get("r_max") is not None:
            bot.set_xlim(0, end)
    axs[0, 0].legend(loc="best", frameon=False)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs[:, -1],
                 label="EM iteration", shrink=0.6)
    title = f"Velocity spread against distance · {refs.get('obs_label', run_dir.name)}"
    if refs.get("r_max") is not None:
        title += f" · {end:g} kpc production volume"
    fig.suptitle(title, fontsize=12)
    return _finish(fig, out_path or run_dir / "plots_extra" / "velocity_spread.png")


def plot_plateau_spread(run_dir, refs, chain="full", out_path=None, bins=40, *,
                        average_window=None):
    """Is the plateau's error shared by its iterations, or does averaging them remove it?

    Cold-start runs only. For the iterations of the averaging window, per bin of each
    `MAP_PAIRS` plane: the average / reference - 1 (the error the averaged flow keeps), the
    same error in units of its Poisson sigma (where the average is really off), and the
    standard deviation of the iterations about their average as a fraction of it (what
    averaging removes).

    The answer is in the first column's title: the rms error of one iteration, of the
    average, and what the average would reach if the iterations' errors were independent
    (one iteration's / sqrt(K)). An average well above that means the error is shared, and
    neither more iterations nor more members from the same chain would remove it.

    Every iteration draws its samples from the same base points (`cold_average`), so their
    shot noise is shared too. It lands in the error of the average, not in the spread between
    iterations; the rms values have it removed, the maps do not. "Poisson alone" in the third
    title is what one sample of the model's size scatters by per bin.
    """
    run_dir = Path(run_dir)
    if not selection.is_cold_start(run_dir):
        return None
    on_disk = sorted(int(f.parent.name.split("_")[1])
                     for f in (run_dir / "chains" / chain).glob("iter_*/samples.npy"))
    if len(on_disk) < 3 and average_window is None:
        return None
    ks = _average_iterations(run_dir, on_disk, average_window)
    views = [_sample_view(np.load(run_dir / "chains" / chain / f"iter_{k:03d}" /
                                  "samples.npy"), refs) for k in ks]
    ref, rl = refs["ref"], refs["ref_label"]
    n_model = min(len(v["d"]) for v in views)

    fig, axs = plt.subplots(len(MAP_PAIRS), 3, figsize=(14, 3.3 * len(MAP_PAIRS)),
                            squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.955, bottom=0.03, wspace=0.45,
                        hspace=0.45)
    for i, (cx, cy) in enumerate(MAP_PAIRS):
        ex = np.linspace(refs["edges"][cx][0], refs["edges"][cx][-1], bins + 1)
        ey = np.linspace(refs["edges"][cy][0], refs["edges"][cy][-1], bins + 1)
        extent = (ex[0], ex[-1], ey[0], ey[-1])
        hist = lambda s: np.histogram2d(s[cx], s[cy], bins=(ex, ey))[0]
        h_ref = hist(ref)
        p_ref = h_ref / max(h_ref.sum(), 1)
        P = np.stack([h / max(h.sum(), 1) for h in map(hist, views)])
        p_avg = P.mean(0)
        expect = p_ref * n_model
        good = (h_ref >= MIN_COUNT) & (expect >= MIN_COUNT)
        with np.errstate(divide="ignore", invalid="ignore"):
            bias = np.where(good, p_avg / p_ref - 1.0, np.nan)
            scatter = np.where(good, P.std(0, ddof=1) / p_avg, np.nan)
            z = bias / np.sqrt(1.0 / expect + 1.0 / np.maximum(h_ref, 1))
        w = np.where(good, h_ref, 0.0)
        wrms = lambda x: float(np.sqrt(np.nansum(w * x ** 2) / max(w.sum(), 1)))
        rms_avg = _residual(p_avg * n_model, h_ref, n_model)[2]
        rms_single = np.sqrt(np.mean([_residual(h, h_ref, n_model)[2] ** 2
                                      for h in P * n_model]))
        poisson = wrms(np.where(good, 1.0 / np.sqrt(np.maximum(expect, 1)), np.nan))
        panels = (
            (bias, "RdBu_r", matplotlib.colors.Normalize(-MAP_LIM, MAP_LIM),
             f"average / {rl} - 1: rms {rms_avg:.3f}\none iteration {rms_single:.3f}; "
             f"independent: {rms_single / np.sqrt(len(ks)):.3f}"),
            (z, "RdBu_r", matplotlib.colors.Normalize(-5, 5),
             f"the same in Poisson sigma\n{np.nanmean(np.abs(z) > 3):.1%} of bins beyond 3"),
            (scatter, "magma", matplotlib.colors.Normalize(0, 0.1),
             f"std between iterations / average\nrms {wrms(scatter):.3f}; "
             f"Poisson alone {poisson:.3f}"))
        for j, (x, cmap, norm, title) in enumerate(panels):
            im = axs[i, j].imshow(x.T, origin="lower", aspect="auto", extent=extent,
                                  cmap=cmap, norm=norm)
            axs[i, j].set_title(title, fontsize=8.5)
            fig.colorbar(im, ax=axs[i, j], fraction=0.05, pad=0.02)
            axs[i, j].set_xlabel(LABEL[cx], fontsize=8)
            axs[i, j].set_facecolor("#e8e8e8")
        axs[i, 0].set_ylabel(LABEL[cy])
    title = (f"Spread between the plateau iterations {ks[0]}-{ks[-1]} ({len(ks)} flows) "
             f"against {rl}: {run_dir.name}")
    if refs.get("r_max") is not None:
        title += f" · {refs['r_max']:g} kpc production volume"
    fig.suptitle(title, fontsize=11)
    return _finish(fig, out_path or run_dir / "plots_extra" / "plateau_spread.png",
                   tight=False, dpi=90)


# ----------------------------------------------------------------------------------------
# Animations
# ----------------------------------------------------------------------------------------
def frame_durations(n, frame_s=1.0, hold_s=3.0):
    """Milliseconds per frame: `hold_s` on the first and last frame, `frame_s` between."""
    ms = [int(round(1000 * frame_s))] * n
    if n:
        ms[0] = ms[-1] = int(round(1000 * hold_s))
    return ms


def write_gif(frames, out_path, frame_s=1.0, hold_s=3.0):
    """One looping GIF from a list of image files, in the order given.

    Frames of different sizes are placed on a white canvas the size of the largest, aligned
    at the top right. The figures that vary in size are tight-cropped, and what varies is
    the width of the y tick labels on their left, so the right edge is the stable one.
    """
    from PIL import Image
    images = [Image.open(f).convert("RGB") for f in frames]
    if not images:
        return None
    w, h = max(i.width for i in images), max(i.height for i in images)
    canvas = []
    for im in images:
        c = Image.new("RGB", (w, h), "white")
        c.paste(im, (w - im.width, 0))
        canvas.append(c)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas[0].save(out_path, save_all=True, append_images=canvas[1:], loop=0,
                   duration=frame_durations(len(canvas), frame_s, hold_s))
    print(f"  wrote {out_path} ({len(canvas)} frames)", flush=True)
    return out_path


def write_animations(run_dir, frame_s=1.0, hold_s=3.0, out_dir=None, *,
                     frames_dir=None, average_dir=None, iterations=None, fallback_to_plots=True):
    """Animate every per-iteration figure across the iterations, into `plots_extra/`.

    One GIF per figure type: each flow-benchmark projection (`anim_<dim1>_<dim2>_vs_<ref>.gif`,
    frames `plots_extra/iterations/iter_<kkk>_<dim1>_<dim2>_vs_<ref>.png`), and the DF
    marginals and projections (`anim_marginals.gif`, `anim_maps.gif`), from
    `plots_extra/iterations/` (or `frames_dir/iterations/` if supplied). The legacy
    `plots/iterations/` frames are a fallback for the full volume.
    On a cold-start run the last
    frame is the averaged flow (`cold_average`). Built from the PNGs already on disk, so it
    needs no samples and no GPU; run `extra-plots` or `plot` first.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir or run_dir / "plots_extra")
    groups = {}                # GIF name -> (frames, the averaged-flow frame if any)
    source = Path(frames_dir or run_dir / "plots_extra")
    averages = Path(average_dir or source)
    it_dir = source / "iterations"

    def frames(folder, pattern):
        return [f for f in sorted(folder.glob(pattern))
                if iterations is None or int(f.name.split("_", 2)[1]) in iterations]

    for f in frames(it_dir, "iter_*_vs_*.png"):
        name = f.name.split("_", 2)[2]            # <dim1>_<dim2>_vs_<ref>.png
        groups.setdefault("anim_" + name[:-4], ([], averages / f"average_{name}"))[0].append(f)
    if fallback_to_plots and not any(it_dir.glob("iter_*_maps.png")):
        it_dir = run_dir / "plots" / "iterations"
    for kind in ("marginals", "maps"):
        files = frames(it_dir, f"iter_*_{kind}.png")
        if files:
            groups[f"anim_{kind}"] = (files, averages / f"average_{kind}.png")
    # A cold-start run ends on its averaged flow, the estimate it actually delivers. A warm
    # run has no such frame: `extra-plots` only draws it for cold starts.
    cold = selection.is_cold_start(run_dir)
    groups = {name: files + ([avg] if cold and avg.exists() else [])
              for name, (files, avg) in groups.items()}
    return [write_gif(files, out_dir / f"{name}.gif", frame_s, hold_s)
            for name, files in sorted(groups.items())]


# ----------------------------------------------------------------------------------------
# The standard flow-benchmark marginals, per iteration
# ----------------------------------------------------------------------------------------
# Spherical coordinates are heliocentric: (r, phi) is distance against longitude, and
# (r, cth) distance against sin b, the two planes in which parallax noise streaks radially.
BENCHMARK_PAIRS = (("x", "y"), ("vx", "vy"), ("z", "vz"), ("phi", "cth"), ("r", "vr"),
                   ("r", "phi"), ("r", "cth"), ("cylR", "cylz"), ("cylvz", "cylvT"))
MASKED_BENCHMARK_PAIRS = (("phi", "cth"), ("r", "phi"), ("r", "vr"), ("x", "y"))


def plot_benchmark_marginals(run_dir, refs, iterations=None, chain="full", out_dir=None, *,
                             frames_dir=None, pairs=BENCHMARK_PAIRS, average_window=None):
    """`flow_benchmarking.plot_simple_2d_marginal` for each iteration's saved samples.

    Each figure has three panels: the reference (x0 or the truth on the mock, else the
    observed catalogue), the sample, and sample - reference in units of Poisson sigma (red:
    the sample has more stars there, as in the other figures of this module); the
    panel titles and the line above them say which is which. The coordinates are the
    shared function's: `r`, `phi`, `cth` are heliocentric distance, longitude and cos of the
    polar angle (= sin b); `cyl*` are Galactocentric cylindrical. Files, all ending in
    `_<dim1>_<dim2>_vs_<ref>.png`:

    - `iterations/iter_<kkk>_...`: one per iteration, the frames of the `anim_*` GIFs.
    - `average_...`: the averaged flow of a cold-start run, the estimate the run delivers.
    - `observed_...`, mock only: the noisy catalogue itself against the reference, i.e. what
      the noise does, which the EM has to undo.

    The Poisson significance grows with sample size, so compare figures by their pattern,
    not by the absolute sigma: the model samples and the catalogue differ in size. (A sample
    of the reference against the reference is +-1 sigma by construction, so none is drawn.)
    CPU only; the samples are the ones the driver saved.
    """
    from deeppot import flow_benchmarking
    from deeppot.denoising.metrics import R0_KPC

    run_dir = Path(run_dir)
    out_dir = Path(out_dir or run_dir / "plots_extra")
    def coords(eta):
        return utils.plot_coords(np.asarray(eta, dtype=np.float64),
                                 cylindrical_origin=(R0_KPC, 0., -utils.DEFAULT_Z_SUN))

    def cut(eta):
        return _cut_sample(eta, refs.get("distance_mask"), refs.get("r_max"))

    has_truth = refs["truth_eta"] is not None
    c_ref = coords(refs["truth_eta"] if has_truth else refs["obs_eta"])
    rl = refs["ref_label"]

    jobs = []                  # (file prefix, folder, middle-panel title, loader)
    if has_truth:
        jobs.append(("observed", out_dir, refs.get("obs_label", "observed"),
                     lambda: refs["obs_eta"]))
    for f in sorted((run_dir / "chains" / chain).glob("iter_*/samples.npy")):
        k = int(f.parent.name.split("_")[1])
        if iterations is None or k in iterations:
            jobs.append((f"iter_{k:03d}", Path(frames_dir or out_dir) / "iterations",
                         f"EM iteration {k}",
                         lambda f=f: cut(np.load(f))))
    avg = cold_average(run_dir, chain, average_window=average_window)
    if avg is not None:
        jobs.append(("average", out_dir, "averaged flow", lambda: cut(avg[1])))

    import tempfile
    for prefix, folder, name, load in jobs:
        folder.mkdir(parents=True, exist_ok=True)
        c_sample = coords(load())
        title = (f"{avg[0] if prefix == 'average' else name} against {refs['ref_desc']}")
        if refs.get("r_max") is not None:
            title += f" · {refs['r_max']:g} kpc production volume"
        # The shared function names its files by dimensions only, so draw into a scratch
        # folder and move each file out under its full name. The fixed layout keeps every
        # panel at the same place in every file, so the series can be animated.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            for dim1, dim2 in pairs:
                flow_benchmarking.plot_simple_2d_marginal(
                    c_sample, c_ref, None, dim1=dim1, dim2=dim2, cmap="viridis",
                    fig_dir=Path(tmp), fig_fmt=("png",), dont_overwrite_skymap_lims=True,
                    fixed_layout=True, title=title,
                    panel_titles=(f"{rl} (reference)", name,
                                  r"middle $-$ left (Poisson $\sigma$)"),
                    diff_cmap="coolwarm")          # red = excess, as in every figure here
            for f in sorted(Path(tmp).iterdir()):
                dims = f.stem.removeprefix("sample_density_")
                os.replace(f, folder / f"{prefix}_{dims}_vs_{rl}.png")
        print(f"  wrote {len(pairs)} figures as {folder}/{prefix}_*_vs_{rl}.png",
              flush=True)
    return out_dir


# ----------------------------------------------------------------------------------------
# Across chains: the step against the scatter, and the error against a noise-free twin
# ----------------------------------------------------------------------------------------
C_STEP = "#c1272d"
C_SCATTER = "#111111"
CHAIN_COLORS = ("#1f6fb4", "#e08c1a", "#2b8a3e", "#b5179e")


def chain_scores(runs, chain="full"):
    """The evaluation points and every saved `dlnp_eval.npy` of several chains of one run.

    `runs` maps a chain's name to its directory (`em/a`, ...). The chains must share their
    evaluation points, which they do when they read the same `truth_test` with the same
    `eval.seed`; that is checked, since every comparison below is point by point. Returns
    (eta, shells, {name: {k: dlnp}}), `shells` from the first chain's provenance.
    """
    import h5py
    eta, index, scores = None, None, {}
    for name, run in runs.items():
        run = Path(run)
        with h5py.File(run / "eval_set.h5", "r") as f:
            e, i = f["eta"][:], f["index"][:]
        if eta is None:
            eta, index = e, i
        elif not (np.array_equal(i, index) and np.array_equal(e, eta)):
            raise ValueError(f"{run} has other evaluation points than {next(iter(runs.values()))}")
        scores[name] = {int(p.parent.name.split("_")[1]): np.load(p)
                        for p in sorted((run / "chains" / chain).glob("iter_*/dlnp_eval.npy"))}
    prov = Path(next(iter(runs.values()))) / "provenance.json"
    shells = (json.loads(prov.read_text())["config"].get("eval", {}).get("shells_kpc", [])
              if prov.exists() else [])
    return eta, [tuple(s) for s in shells], scores


def _point_sets(eta, shells):
    """The whole volume, then each distance shell with enough points (`metrics.MIN_SHELL_POINTS`)."""
    from deeppot.denoising import metrics
    d = np.linalg.norm(np.asarray(eta, dtype=np.float64)[:, :3], axis=1)
    sets = {"all": np.ones(len(d), bool)}
    for lo, hi in shells:
        keep = (d >= lo) & (d < hi)
        if keep.sum() >= metrics.MIN_SHELL_POINTS:
            sets[metrics.shell_key(lo, hi)] = keep
    return sets


def _shown_sets(sets):
    """The whole volume and the outermost shell: two line styles per series at most."""
    return sets[:1] + sets[-1:] if len(sets) > 1 else sets


def _component_axes(ylabel):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, layout="constrained")
    for ax, c in zip(axs.flat, VIEW_COMPONENTS):
        ax.set_title(GRAD_LABEL[c])
        ax.set_ylabel(ylabel)
    for ax in axs[1]:
        _iteration_axis(ax)
    return fig, axs


def chain_agreement(eta, shells, scores):
    """The numbers of `plot_chain_agreement`, in `metrics.gradient_difference`'s unit.

    `step[name][k]`: chain `name`'s iteration k against its iteration k-1.
    `scatter[k]`: one entry per pair of chains, iteration k of one against the other.
    Each is a dict over the point sets of `_point_sets` ("all", then the shells).
    """
    from itertools import combinations
    from deeppot.denoising import metrics
    sets = _point_sets(eta, shells)

    def diff(a, b):
        return {s: metrics.gradient_difference(eta[m], a[m], b[m]) for s, m in sets.items()}

    step = {n: {k: diff(g[k], g[k - 1]) for k in sorted(g) if k - 1 in g} for n, g in scores.items()}
    ks = sorted(set.union(*(set(g) for g in scores.values())))
    scatter = {k: [diff(scores[a][k], scores[b][k]) for a, b in combinations(scores, 2)
                   if k in scores[a] and k in scores[b]] for k in ks}
    return {"point_sets": {s: int(m.sum()) for s, m in sets.items()},
            "step": step, "scatter": {k: v for k, v in scatter.items() if v}}


def plot_chain_agreement(runs, out_path, chain="full"):
    """Does another iteration still change the gradients by more than a new seed does?

    Truth-free, and the stopping signal a single chain cannot give. Red: how much each
    chain's gradient field moved from the previous iteration. Black: how far two chains lie
    apart at the same iteration. Both are median |Δ ∂ln p| per heliocentric component at the
    run's fixed evaluation points (`metrics.gradient_difference`, the unit of
    `grad_lnp_to_prev_iter`). The lines are medians over chains (red) and pairs of chains
    (black), the bands their full range.

    A cold-started iteration is a refit from scratch on a fresh E-step sample, so its step
    holds the same seed noise as the difference between two chains, plus whatever the
    deconvolution still moves. Red falling onto black is the plateau: past it, iterating
    changes nothing a new seed would not. Black at iteration 0 is the scatter of two flows
    fitted to the same noisy catalogue. Dashed: the same in the outer distance shell, where
    the parallax blur, growing as d^2, is largest.
    """
    eta, shells, scores = chain_scores(runs, chain)
    if len(scores) < 2:
        raise ValueError("the scatter between chains needs at least two chains")
    rec = chain_agreement(eta, shells, scores)
    sets = list(rec["point_sets"])
    fig, axs = _component_axes(r"median $|\Delta\,\partial\ln p|$")
    for ax, c in zip(axs.flat, VIEW_COMPONENTS):
        for s in _shown_sets(sets):
            ls = "-" if s == "all" else "--"
            lab = "" if s == "all" else f" ({s})"
            ks = sorted({k for st in rec["step"].values() for k in st})
            v = np.array([[rec["step"][n][k][s][c] if k in rec["step"][n] else np.nan
                           for n in rec["step"]] for k in ks])
            if len(ks):
                ax.plot(ks, np.nanmedian(v, axis=1), ls, color=C_STEP, marker="o", ms=3,
                        label=f"step from k$-$1{lab}")
                ax.fill_between(ks, np.nanmin(v, axis=1), np.nanmax(v, axis=1),
                                color=C_STEP, alpha=0.12 if s == "all" else 0.06, lw=0)
            ks = sorted(rec["scatter"])
            v = [[p[s][c] for p in rec["scatter"][k]] for k in ks]
            ax.plot(ks, [np.median(x) for x in v], ls, color=C_SCATTER, marker="s", ms=3,
                    label=f"between chains{lab}")
            ax.fill_between(ks, [min(x) for x in v], [max(x) for x in v],
                            color=C_SCATTER, alpha=0.10 if s == "all" else 0.05, lw=0)
        ax.set_ylim(bottom=0)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle(f"Step against scatter: chains {', '.join(scores)}, "
                 f"{rec['point_sets']['all']:,} evaluation points")
    _finish(fig, out_path)
    _write_record(Path(out_path).with_suffix(".json"), runs, rec)
    return rec


def twin_error(eta, shells, scores, twin_dlnp):
    """The numbers of `plot_twin_error`.

    `twin_dlnp` is (n_flows, n_points, 6): each noise-free flow's score at the evaluation
    points. `error[name][k]` is chain `name`'s iteration k against the twins' mean; `floor`
    the median over twins of one twin against the mean of the others; `ratio` the first
    over the second, per point set and component.
    """
    from deeppot.denoising import metrics
    twin = np.asarray(twin_dlnp, dtype=np.float64)
    if len(twin) < 2:
        raise ValueError("the floor needs at least two noise-free flows")
    mean = twin.mean(axis=0)
    sets = _point_sets(eta, shells)
    floor = {}
    for s, m in sets.items():
        per = [metrics.gradient_difference(eta[m], twin[i][m],
                                           np.delete(twin, i, axis=0).mean(axis=0)[m])
               for i in range(len(twin))]
        floor[s] = {c: float(np.median([p[c] for p in per])) for c in metrics.GRADIENT_COMPONENTS}
    error = {n: {k: {s: metrics.gradient_difference(eta[m], g[k][m], mean[m]) for s, m in sets.items()}
                 for k in sorted(g)} for n, g in scores.items()}
    ratio = {n: {k: {s: {c: e[s][c] / max(floor[s][c], 1e-30) for c in e[s]} for s in e}
                 for k, e in ek.items()} for n, ek in error.items()}
    for ek in ratio.values():
        for e in ek.values():
            for s in e:
                e[s]["mean_of_6"] = float(np.mean([e[s][c] for c in metrics.GRADIENT_COMPONENTS]))
    return {"point_sets": {s: int(m.sum()) for s, m in sets.items()}, "n_twins": len(twin),
            "floor": floor, "error": error, "ratio": ratio}


def plot_twin_error(runs, twin_scores, out_path, chain="full"):
    """On a mock: how close each iteration's gradients come to those of a noise-free fit.

    The twin is the same stars at their true coordinates, fitted with the same flows,
    scored at the run's evaluation points by `dpot-denoise twin-scores`. It is the ceiling of what EM can recover from the noisy
    catalogue. Each line is one chain's median |Δ ∂ln p| to the twins' mean, divided by the
    same for one twin against the mean of the others. So 1 is "as close as one noise-free
    flow", and iteration 0, the fit to the noisy catalogue, is where denoising starts. With
    N twins the two noise terms differ by a factor N/(N-1) against 1 + 1/N on the variance
    (1.33 against 1.25 for N = 4), which is small next to what denoising moves.

    The quantity is the one the potential fit consumes, so this is what the truth panel of
    `history.png` would show if the mock had an analytic DF. Dashed: the outer distance
    shell. The mean over the six components, `mean_of_6`, is in the JSON beside the figure.
    """
    eta, shells, scores = chain_scores(runs, chain)
    z = np.load(twin_scores)
    if not np.array_equal(z["eta"], eta):
        raise ValueError(f"{twin_scores} was scored at other points than {next(iter(runs.values()))}")
    rec = twin_error(eta, shells, scores, z["dlnp"])
    sets = list(rec["point_sets"])
    fig, axs = _component_axes("error / one noise-free flow")
    for ax, c in zip(axs.flat, VIEW_COMPONENTS):
        for (n, ek), col in zip(rec["ratio"].items(), CHAIN_COLORS):
            ks = sorted(ek)
            for s in _shown_sets(sets):
                ax.plot(ks, [ek[k][s][c] for k in ks], "-" if s == "all" else "--", color=col,
                        marker="o" if s == "all" else None, ms=3,
                        label=f"chain {n}" + ("" if s == "all" else f" ({s})"))
        ax.axhline(1.0, color=C_GUIDE, lw=1.0, ls=":")
        ax.set_ylim(bottom=0)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle(f"Gradient error against {rec['n_twins']} noise-free twin flows "
                 f"(dotted: one twin against the others)")
    _finish(fig, out_path)
    _write_record(Path(out_path).with_suffix(".json"), runs, rec, twin_scores=str(twin_scores))
    return rec


def _write_record(path, runs, rec, **extra):
    def keys(d):            # JSON keys must be strings; the iterations are ints
        return {str(k): keys(v) for k, v in d.items()} if isinstance(d, dict) else d
    utils.write_metadata({"runs": {n: str(r) for n, r in runs.items()}, **extra, **keys(rec)}, path)
