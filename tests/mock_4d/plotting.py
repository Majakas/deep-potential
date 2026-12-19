"""Diagnostic plots for the 4D mock denoising experiment."""
import os
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import jax
import jax.numpy as jnp

import mock_data as md


def _sample(model, n, seed):
    return np.asarray(model.sample(jax.random.key(seed), n))


def _safe(fn, name):
    try:
        fn()
    except Exception as e:  # keep producing the other plots if one fails
        print(f"[plotting] {name} failed: {e}")


def plot_density(outdir, name, getters, xlabel, ylabel, xlim, ylim, bins=120):
    """2D density comparison, one panel per entry in `getters`, all sharing a common color
    scale (so over-/under-concentration is directly comparable across panels)."""
    # Histogram every panel first to set a shared vmax (robust to a few hot pixels).
    hists = {}
    for title, (xs, ys) in getters.items():
        h, _, _ = np.histogram2d(np.asarray(xs), np.asarray(ys), bins=bins,
                                 range=[list(xlim), list(ylim)], density=True)
        hists[title] = h.T
    allpix = np.concatenate([h[h > 0].ravel() for h in hists.values()])
    vmax = float(np.percentile(allpix, 99.0))

    npan = len(getters)
    fig, axs = plt.subplots(1, npan, figsize=(4 * npan, 4.2), dpi=200, layout='compressed',
                            sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    im = None
    for ax, (title, h) in zip(axs, hists.items()):
        im = ax.imshow(h, origin='lower', extent=list(xlim) + list(ylim), aspect='auto',
                       cmap='viridis', vmin=0, vmax=vmax, interpolation='nearest', rasterized=True)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    axs[0].set_ylabel(ylabel)
    fig.colorbar(im, ax=list(axs), fraction=0.012, pad=0.01, label='density (shared scale)')
    fig.savefig(os.path.join(outdir, name), bbox_inches='tight')
    plt.close(fig)


def make_all_plots(outdir, cfg, truth_test, test_eta, warm_model, denoised_model,
                   obs_train, estep, hist, noisy_test_ll, truth_test_ll, sub_batch,
                   clean_model=None, clean_test_ll=None, noisy_data_eta=None):
    n = test_eta.shape[0]
    noisy_eta = _sample(warm_model, n, seed=11)
    den_eta = _sample(denoised_model, n, seed=12)

    d_t, _, vr_t, _ = (np.asarray(a) for a in md.cartesian_to_polar(test_eta))
    d_n, _, vr_n, _ = (np.asarray(a) for a in md.cartesian_to_polar(noisy_eta))
    d_d, _, vr_d, _ = (np.asarray(a) for a in md.cartesian_to_polar(den_eta))

    clean_eta = d_c = vr_c = None
    if clean_model is not None:
        clean_eta = _sample(clean_model, n, seed=13)
        d_c, _, vr_c, _ = (np.asarray(a) for a in md.cartesian_to_polar(clean_eta))

    # Observed noisy data actually fed to the warm-start (noisy) model -- a verification
    # panel: the "noisy model" samples should reproduce this "noisy data".
    obs_eta = d_obs = vr_obs = None
    if noisy_data_eta is not None:
        obs_eta = np.asarray(noisy_data_eta)
        if obs_eta.shape[0] > n:   # subsample to the same count as the model panels (fair shot noise)
            obs_eta = obs_eta[np.random.default_rng(0).choice(obs_eta.shape[0], n, replace=False)]
        d_obs, _, vr_obs, _ = (np.asarray(a) for a in md.cartesian_to_polar(obs_eta))

    # Model series for the marginal / slice comparison plots: (label, color, eta, d, v_r).
    series = []
    if clean_model is not None:
        series.append(('clean FM', 'C2', clean_eta, d_c, vr_c))
    series.append(('noisy', 'C3', noisy_eta, d_n, vr_n))
    series.append(('denoised', 'C0', den_eta, d_d, vr_d))

    # --- (1) (d, v_r) density. Order: truth | [noisy data] | noisy model | denoised | [clean] ---
    def _f1():
        getters = {'ground truth': (d_t, vr_t)}
        if obs_eta is not None:
            getters['noisy data'] = (d_obs, vr_obs)
        getters['noisy model'] = (d_n, vr_n)
        getters['denoised model'] = (d_d, vr_d)
        if clean_model is not None:
            getters['clean FM'] = (d_c, vr_c)
        plot_density(outdir, 'density_d_vr.png', getters, r'$d$ (kpc)', r'$v_r$ (km/s)',
                     xlim=(0, 6), ylim=(-80, 80))
    _safe(_f1, 'density_d_vr')

    # --- (2) (x, y) density ---
    def _f2():
        getters = {'ground truth': (test_eta[:, 0], test_eta[:, 1])}
        if obs_eta is not None:
            getters['noisy data'] = (obs_eta[:, 0], obs_eta[:, 1])
        getters['noisy model'] = (noisy_eta[:, 0], noisy_eta[:, 1])
        getters['denoised model'] = (den_eta[:, 0], den_eta[:, 1])
        if clean_model is not None:
            getters['clean FM'] = (clean_eta[:, 0], clean_eta[:, 1])
        plot_density(outdir, 'density_xy.png', getters, r'$x$ (kpc)', r'$y$ (kpc)',
                     xlim=(-6, 6), ylim=(-6, 6))
    _safe(_f2, 'density_xy')

    # --- (3) 1D marginals of d and v_r ---
    def _f3():
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), dpi=200, layout='compressed')
        for ax, truth_v, si, label, rng in [
            (axs[0], d_t, 3, r'$d$ (kpc)', (0, 6)),
            (axs[1], vr_t, 4, r'$v_r$ (km/s)', (-80, 80))]:
            b = np.linspace(*rng, 80)
            ax.hist(truth_v, bins=b, histtype='step', density=True, color='k', label='truth', lw=2)
            for s in series:
                ax.hist(s[si], bins=b, histtype='step', density=True, color=s[1], label=s[0])
            ax.set_xlabel(label)
            ax.legend()
        fig.savefig(os.path.join(outdir, 'marginals.png'), bbox_inches='tight')
        plt.close(fig)
    _safe(_f3, 'marginals')

    # --- (4) test LL vs EM iteration ---
    def _f4():
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200, layout='compressed')
        it = np.arange(1, len(hist['test_ll']) + 1)
        ax.plot(it, hist['test_ll'], 'o-', color='C0', label='denoised model')
        ax.axhline(noisy_test_ll, color='C3', ls='--', label='noisy baseline')
        if clean_test_ll is not None:
            ax.axhline(clean_test_ll, color='C2', ls='-.', label='clean FM (oracle)')
        ax.axhline(truth_test_ll, color='k', ls=':', label='ground-truth benchmark')
        ax.set_xlabel('EM iteration'); ax.set_ylabel('test log-likelihood')
        ax.legend()
        fig.savefig(os.path.join(outdir, 'test_ll.png'), bbox_inches='tight')
        plt.close(fig)
    _safe(_f4, 'test_ll')

    # --- (5) convergence: L_k and val loss ---
    def _f5():
        fig, ax1 = plt.subplots(figsize=(7, 4.5), dpi=200, layout='compressed')
        it = np.arange(1, len(hist['L_k']) + 1)
        ax1.plot(it, hist['L_k'], 'o-', color='C0', label=r'marginal LL $L_k$')
        ax1.set_xlabel('EM iteration'); ax1.set_ylabel(r'$L_k$', color='C0')
        ax2 = ax1.twinx()
        ax2.plot(np.arange(1, len(hist['val_loss']) + 1), hist['val_loss'], 's--', color='C1', label='val FM loss')
        ax2.set_ylabel('validation FM loss', color='C1')
        fig.savefig(os.path.join(outdir, 'convergence.png'), bbox_inches='tight')
        plt.close(fig)
    _safe(_f5, 'convergence')

    # --- (6) ESS statistics vs iteration ---
    def _f6():
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200, layout='compressed')
        it = np.arange(1, len(hist['ess_mean']) + 1)
        ax.plot(it, hist['ess_mean'], 'o-', label='mean')
        ax.plot(it, hist['ess_median'], 's-', label='median')
        ax.plot(it, hist['ess_p10'], '^-', label='10th pct')
        ax.axhline(cfg['em']['ess_min'], color='grey', ls=':', label='ess_min')
        ax.set_xlabel('EM iteration'); ax.set_ylabel('ESS'); ax.legend()
        fig.savefig(os.path.join(outdir, 'ess_stats.png'), bbox_inches='tight')
        plt.close(fig)
    _safe(_f6, 'ess_stats')

    # --- (7) ESS vs relative parallax error ---
    def _f7():
        rel = np.asarray(obs_train['sigma_varpi'] / np.abs(obs_train['varpi_obs']))
        ess = estep['ess_final']
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200, layout='compressed')
        ax.scatter(rel, ess, s=3, alpha=0.2)
        ax.axhline(cfg['em']['ess_min'], color='grey', ls=':')
        ax.set_xlabel(r'$\sigma_\varpi / \varpi$'); ax.set_ylabel('ESS')
        ax.set_xscale('log')
        fig.savefig(os.path.join(outdir, 'ess_vs_error.png'), bbox_inches='tight')
        plt.close(fig)
    _safe(_f7, 'ess_vs_error')

    # --- (8) conditional v_r slices at fixed d ---
    def _f8():
        targets = [1.5, 3.0, 4.5]
        tol = 0.25
        b = np.linspace(-80, 80, 70)
        fig, axs = plt.subplots(1, 3, figsize=(13, 4), dpi=200, layout='compressed', sharey=True)
        slice_series = [(d_t, vr_t, 'k', 'truth')] + [(s[3], s[4], s[1], s[0]) for s in series]
        for ax, d0 in zip(axs, targets):
            for d_arr, vr_arr, c, lbl in slice_series:
                m = np.abs(d_arr - d0) < tol
                if m.sum() > 10:
                    ax.hist(vr_arr[m], bins=b, density=True, histtype='step', color=c, label=lbl)
            # truth conditional gaussian
            xs = np.linspace(-80, 80, 200)
            mu, sig = float(md.vr_mean(d0)), float(md.vr_std(d0))
            ax.plot(xs, np.exp(-0.5 * ((xs - mu) / sig) ** 2) / (sig * np.sqrt(2 * np.pi)),
                    'k:', lw=1, label='true cond.')
            ax.set_title(f'd = {d0} kpc'); ax.set_xlabel(r'$v_r$ (km/s)')
        axs[0].legend(fontsize=8)
        fig.savefig(os.path.join(outdir, 'vr_slices.png'), bbox_inches='tight')
        plt.close(fig)
    _safe(_f8, 'vr_slices')

    # --- (9) DF value + gradient (score) validation vs the exact analytic DF ---
    _safe(lambda: plot_df_validation(outdir, test_eta, warm_model, denoised_model, sub_batch,
                                     clean_model=clean_model), 'df_validation')

    # --- (10) per-component n(x) / p(v|x) validation + p(v|x) spatial recovery ---
    _safe(lambda: plot_component_validation(outdir, test_eta, warm_model, denoised_model, sub_batch,
                                            clean_model=clean_model), 'component_validation')


# ----------------------------------------------------------------------------------------
# DF value and gradient (score) validation against the exact analytic DF
# ----------------------------------------------------------------------------------------
def _batched_val_grad(fn, eta, sub_batch=4096):
    """Return (log f, d log f / d eta) for a scalar log-density fn over eta (B, 4)."""
    vg = jax.jit(jax.vmap(jax.value_and_grad(fn)))
    vals, grads = [], []
    for i in range(0, eta.shape[0], sub_batch):
        v, g = vg(jnp.asarray(eta[i:i + sub_batch]))
        vals.append(np.asarray(v))
        grads.append(np.asarray(g))
    return np.concatenate(vals), np.concatenate(grads)


def plot_df_validation(outdir, test_eta, warm_model, denoised_model, sub_batch=4096, clean_model=None):
    """Validate the *value* and *gradient* (score) of the learned DF against the exact
    analytic DF, comparing noisy (warm-start), denoised, and -- if provided -- the clean
    "oracle" FM (trained on noise-free data, showing the irreducible FM model bias).

    The score d log f / d eta is the quantity the downstream dynamics/potential inference
    consumes, so its accuracy matters as much as the density value itself.
    """
    eta = np.asarray(test_eta)
    lf_t, g_t = _batched_val_grad(md.truth_log_prob, eta, sub_batch)

    def stats(lf, g):
        r = lf - lf_t
        cos = np.sum(g * g_t, axis=1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(g_t, axis=1) + 1e-12)
        return {
            'logf_rmse': float(np.sqrt(np.mean(r ** 2))),
            'logf_bias': float(np.mean(r)),
            'logf_corr': float(np.corrcoef(lf, lf_t)[0, 1]),
            'grad_comp_rmse': np.sqrt(np.mean((g - g_t) ** 2, axis=0)).tolist(),
            'grad_relL2': float(np.mean(np.linalg.norm(g - g_t, axis=1)) / np.mean(np.linalg.norm(g_t, axis=1))),
            'grad_cos_median': float(np.median(cos)),
            '_lf': lf, '_g': g, '_cos': cos,
        }

    # Build the series: (label, color, stats). Clean FM first (reference) if present.
    runs = []
    if clean_model is not None:
        lf_c, g_c = _batched_val_grad(clean_model.log_prob, eta, sub_batch)
        runs.append(('clean FM', 'C2', stats(lf_c, g_c)))
    lf_n, g_n = _batched_val_grad(warm_model.log_prob, eta, sub_batch)
    lf_d, g_d = _batched_val_grad(denoised_model.log_prob, eta, sub_batch)
    runs.append(('noisy', 'C3', stats(lf_n, g_n)))
    runs.append(('denoised', 'C0', stats(lf_d, g_d)))

    metrics = {lbl: {k: v for k, v in s.items() if not k.startswith('_')} for lbl, _c, s in runs}
    with open(os.path.join(outdir, 'df_validation_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    idx = np.random.default_rng(0).choice(eta.shape[0], size=min(4000, eta.shape[0]), replace=False)

    # --- Figure A: DF value ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200, layout='compressed')
    lo, hi = np.percentile(lf_t, [0.5, 99.5])
    ax[0].plot([lo, hi], [lo, hi], 'k-', lw=1, zorder=3)
    for lbl, col, s in runs:
        ax[0].scatter(lf_t[idx], s['_lf'][idx], s=4, alpha=0.25, c=col, label=f"{lbl} (RMSE {s['logf_rmse']:.3f})")
    ax[0].set_xlabel('true log f'); ax[0].set_ylabel('model log f'); ax[0].set_title('DF value')
    ax[0].legend(markerscale=3, fontsize=8)
    resid = [s['_lf'] - lf_t for _l, _c, s in runs]
    b = np.linspace(*np.percentile(np.concatenate(resid), [0.5, 99.5]), 60)
    for (lbl, col, s), rr in zip(runs, resid):
        ax[1].hist(rr, bins=b, histtype='step', color=col, density=True, label=f"{lbl} (bias {s['logf_bias']:+.3f})")
    ax[1].axvline(0, color='k', lw=0.8); ax[1].set_xlabel(r'$\log f_{\rm model} - \log f_{\rm true}$')
    ax[1].set_title('DF value residual'); ax[1].legend(fontsize=8)
    fig.savefig(os.path.join(outdir, 'df_value_validation.png'), bbox_inches='tight'); plt.close(fig)

    # --- Figure B: DF gradient (score) ---
    comp = [r'$\partial_x \log f$', r'$\partial_y \log f$', r'$\partial_{v_x} \log f$', r'$\partial_{v_y} \log f$']
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5), dpi=200, layout='compressed')
    for c, (rr, cc) in enumerate([(0, 0), (0, 1), (0, 2), (1, 0)]):
        ax = axs[rr, cc]
        lo, hi = np.percentile(g_t[:, c], [1, 99])
        ax.plot([lo, hi], [lo, hi], 'k-', lw=1, zorder=3)
        for lbl, col, s in runs:
            ax.scatter(g_t[idx, c], s['_g'][idx, c], s=4, alpha=0.25, c=col)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        title = "  ".join(f"{lbl[:4]} {s['grad_comp_rmse'][c]:.3f}" for lbl, _c, s in runs)
        ax.set_title(f"{comp[c]}\nRMSE: {title}", fontsize=9)
        ax.set_xlabel('true'); ax.set_ylabel('model')
    ax = axs[1, 1]
    b = np.linspace(-1, 1, 60)
    for lbl, col, s in runs:
        ax.hist(s['_cos'], bins=b, histtype='step', color=col, density=True, label=f"{lbl} (med {s['grad_cos_median']:.3f})")
    ax.set_xlabel(r'$\cos(\nabla\log f_{\rm model},\, \nabla\log f_{\rm true})$')
    ax.set_title('score direction agreement'); ax.legend(fontsize=8)
    ax = axs[1, 2]
    xp = np.arange(4)
    w = 0.8 / len(runs)
    for i, (lbl, col, s) in enumerate(runs):
        off = (i - (len(runs) - 1) / 2) * w
        ax.bar(xp + off, s['grad_comp_rmse'], w, color=col, label=f"{lbl} (rel-L2 {s['grad_relL2']:.2f})")
    ax.set_xticks(xp); ax.set_xticklabels(['x', 'y', 'vx', 'vy']); ax.set_ylabel('score RMSE')
    ax.set_title('per-component score error'); ax.legend(fontsize=8)
    fig.savefig(os.path.join(outdir, 'df_gradient_validation.png'), bbox_inches='tight'); plt.close(fig)

    return metrics


# ----------------------------------------------------------------------------------------
# Per-component validation: n(x) and p(v|x), plus the spatial recovery of p(v|x)
# ----------------------------------------------------------------------------------------
def _batched_scalar(fn, arr, sub_batch=4096):
    """Evaluate a scalar fn(eta_vec) over arr (B, 4) in sub-batches."""
    f = jax.jit(jax.vmap(fn))
    out = []
    for i in range(0, arr.shape[0], sub_batch):
        out.append(np.asarray(f(jnp.asarray(arr[i:i + sub_batch]))))
    return np.concatenate(out)


def _value_panel(ax_sc, ax_hist, true_lp, runs, title):
    """Scatter (model vs true) + residual histogram for one log-density component.

    `runs` is a list of (label, color, model_logprob_array).
    """
    idx = np.random.default_rng(0).choice(true_lp.shape[0], size=min(4000, true_lp.shape[0]), replace=False)
    lo, hi = np.percentile(true_lp, [0.5, 99.5])
    rmse = lambda a: float(np.sqrt(np.mean((a - true_lp) ** 2)))
    ax_sc.plot([lo, hi], [lo, hi], 'k-', lw=1, zorder=3)
    for lbl, col, lp in runs:
        ax_sc.scatter(true_lp[idx], lp[idx], s=4, alpha=0.25, c=col, label=f'{lbl} (RMSE {rmse(lp):.3f})')
    ax_sc.set_xlim(lo, hi); ax_sc.set_ylim(lo, hi)
    ax_sc.set_xlabel(f'true {title}'); ax_sc.set_ylabel(f'model {title}'); ax_sc.set_title(title)
    ax_sc.legend(markerscale=3, fontsize=8)
    b = np.linspace(*np.percentile(np.concatenate([lp - true_lp for _l, _c, lp in runs]), [0.5, 99.5]), 60)
    for lbl, col, lp in runs:
        ax_hist.hist(lp - true_lp, bins=b, histtype='step', color=col, density=True,
                     label=f'{lbl} (bias {np.mean(lp - true_lp):+.3f})')
    ax_hist.axvline(0, color='k', lw=0.8)
    ax_hist.set_xlabel(f'{title} residual'); ax_hist.set_title(f'{title} residual'); ax_hist.legend(fontsize=8)
    return {lbl: {'rmse': rmse(lp), 'bias': float(np.mean(lp - true_lp))} for lbl, _c, lp in runs}


def _binned_moment(d, v, edges, stat, min_count=30):
    idx = np.digitize(d, edges)
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(out)):
        sel = v[idx == i + 1]
        if sel.size >= min_count:
            out[i] = stat(sel)
    return out


def plot_component_validation(outdir, test_eta, warm_model, denoised_model, sub_batch=4096, clean_model=None):
    """Split the DF-value validation into n(x) and p(v|x), and show the spatial recovery of
    p(v|x) as conditional velocity moments vs distance. Compares noisy, denoised, and the
    clean "oracle" FM (if provided) against the exact truth."""
    eta = np.asarray(test_eta)

    n_true = _batched_scalar(md.truth_log_n, eta, sub_batch)
    pv_true = _batched_scalar(md.truth_log_pv_given_x, eta, sub_batch)

    def comp_logp(model):
        ln = _batched_scalar(lambda e: model.log_prob_position(e[:2]), eta, sub_batch)
        lpv = _batched_scalar(lambda e: model.log_prob_velocity_given_position(e[2:], e[:2]), eta, sub_batch)
        return ln, lpv

    # (label, color, model, sample_seed); clean FM first (reference) if present.
    model_defs = []
    if clean_model is not None:
        model_defs.append(('clean FM', 'C2', clean_model, 23))
    model_defs += [('noisy', 'C3', warm_model, 21), ('denoised', 'C0', denoised_model, 22)]

    n_runs, pv_runs = [], []
    for lbl, col, model, _seed in model_defs:
        ln, lpv = comp_logp(model)
        n_runs.append((lbl, col, ln))
        pv_runs.append((lbl, col, lpv))

    fig, axs = plt.subplots(2, 2, figsize=(11, 9), dpi=200, layout='compressed')
    m_n = _value_panel(axs[0, 0], axs[0, 1], n_true, n_runs, r'$\log n(x)$')
    m_pv = _value_panel(axs[1, 0], axs[1, 1], pv_true, pv_runs, r'$\log p(v|x)$')
    fig.savefig(os.path.join(outdir, 'component_value_validation.png'), bbox_inches='tight'); plt.close(fig)

    # --- spatial recovery of p(v|x): conditional velocity moments vs d ---
    # Sample from each model and bin velocities by d (within-bin velocities are p(v|x)).
    def polar(model, seed):
        e = np.asarray(model.sample(jax.random.key(seed), eta.shape[0]))
        d, _, vr, vt = (np.asarray(a) for a in md.cartesian_to_polar(e))
        return d, vr, vt
    dt, _, vrt, vtt = (np.asarray(a) for a in md.cartesian_to_polar(test_eta))
    moment_runs = [(lbl, col, *polar(model, seed)) for lbl, col, model, seed in model_defs]

    edges = np.linspace(0.3, 5.2, 26)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    dgrid = np.linspace(0.3, 5.2, 200)

    fig, axs = plt.subplots(2, 2, figsize=(12, 9), dpi=200, layout='compressed')
    # which polar component (vr=index 3, vt=index 4 in the moment_runs tuple) and stat
    specs = [
        (axs[0, 0], 3, np.mean, r'$\langle v_r \rangle$ (km/s)', md.vr_mean(dgrid), vrt),
        (axs[0, 1], 3, np.std, r'$\sigma_{v_r}$ (km/s)', md.vr_std(dgrid), vrt),
        (axs[1, 0], 4, np.mean, r'$\langle v_t \rangle$ (km/s)', 0.0 * dgrid, vtt),
        (axs[1, 1], 4, np.std, r'$\sigma_{v_t}$ (km/s)', md.vt_std(dgrid), vtt),
    ]
    for ax, vi, stat, ylabel, truth_curve, truth_v in specs:
        ax.plot(dgrid, np.asarray(truth_curve), 'k-', lw=2, label='truth (analytic)')
        ax.plot(ctr, _binned_moment(dt, truth_v, edges, stat), 'ks', ms=4, alpha=0.5, label='truth (sampled)')
        for lbl, col, dr, vr_, vt_ in moment_runs:
            v = vr_ if vi == 3 else vt_
            ax.plot(ctr, _binned_moment(dr, v, edges, stat), 'o-', color=col, ms=4, label=lbl)
        ax.set_xlabel(r'$d$ (kpc)'); ax.set_ylabel(ylabel); ax.legend(fontsize=8)
    fig.suptitle(r'Spatial recovery of $p(v|x)$: conditional velocity moments vs distance')
    fig.savefig(os.path.join(outdir, 'pv_spatial_recovery.png'), bbox_inches='tight'); plt.close(fig)

    metrics = {'log_n': m_n, 'log_pv_given_x': m_pv}
    with open(os.path.join(outdir, 'component_validation_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    return metrics
