from tqdm.auto import tqdm
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import matplotlib.colors as colors
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
from pathlib import Path
import json

from deeppot import utils
from deeppot.flow_vector_fields import with_solver_limits


def plot_simple_1d_marginal(coords_sample, coords_train, weights_train, *dims, lims=None, n_rows=1, fig_dir=None, fname=None, fig_fmt=('png',), is_gaia=True):
    """
    Plots 1D marginal distributions for a given set of dimensions, including a z-score (pull) plot
    for each marginal to compare the 'data' and 'flow' distributions.

    Args:
        coords_sample (dict): Dictionary of coordinate arrays for the sampled data (the "flow").
        coords_train (dict): Dictionary of coordinate arrays for the training data (the "data").
        weights_train (array): Weights corresponding to the training data.
        *dims (str): Variable number of dimension keys to plot (e.g., 'x', 'vy').
        lims (list of tuples, optional): A list of (min, max) tuples for the x-axis of each plot.
                                         If None, limits are determined automatically. Defaults to None.
        n_rows (int, optional): The number of rows to arrange the plots in. Defaults to 1.
    """
    labels = [
        '$R\mathrm{\ (kpc)}$', '$z\mathrm{\ (kpc)}$', r'cylindrical $\phi$ (deg)', '$v_R\mathrm{\ (km/s)}$', '$v_z\mathrm{\ (km/s)}$', r'$-v_{\phi}\mathrm{\ (km/s)}$',
        '$x\mathrm{\ (kpc)}$', '$y\mathrm{\ (kpc)}$', '$z\mathrm{\ (kpc)}$', '$v_x\mathrm{\ (km/s)}$', '$v_y\mathrm{\ (km/s)}$', '$v_z\mathrm{\ (km/s)}$',
        '$r\mathrm{\ (kpc)}$', r'$\ell\mathrm{\ (deg)}$', r'$\cos \theta$', '$v_r\mathrm{\ (km/s)}$', r'$v_{\theta}\mathrm{\ (km/s)}$', r'$v_{\ell}\mathrm{\ (km/s)}$'
    ]
    keys = [
        'cylR', 'cylz', 'cylphi', 'cylvR', 'cylvz', 'cylvT',
        'x', 'y', 'z', 'vx', 'vy', 'vz',
        'r', 'phi', 'cth', 'vr', 'vth', 'vT'
    ]
    if not is_gaia:
        labels = [s.replace(r'\mathrm{\ (kpc)}', '').replace(r'\mathrm{\ (km/s)}', '') for s in labels]
    labels = {k:l for k,l in zip(keys,labels)}
    n_cols = -(-len(dims) // n_rows)  # Ceiling division to get number of columns

    # Create a figure with a main plot and a pull plot for each dimension.
    fig, axs = plt.subplots(
        2 * n_rows, n_cols,
        figsize=(3 * n_cols, 3.5 * n_rows),
        dpi=200,
        layout='compressed',
        gridspec_kw={'height_ratios': [1, 0.4] * n_rows}
    )

    # Ensure axs is always a 2D array for consistent indexing
    if n_rows == 1 and n_cols == 1:
        axs = np.array(axs).reshape(2, 1)
    elif n_rows == 1:
        axs = axs.reshape(2, n_cols)
    elif n_cols == 1:
        axs = axs.reshape(2 * n_rows, 1)

    # --- Data Extraction and Preparation ---
    def extract_dim(dim):
        # Apply scaling coefficients for velocities and angle conversions
        coef = 1
        if dim in ['cylvR', 'cylvz', 'cylvT', 'vx', 'vy', 'vz', 'vr', 'vth', 'vT']:
            coef = 100 if is_gaia else 1
        if dim in ['phi', 'cylphi']:
            coef = 180 / np.pi
        if dim in ['cylvT']:
            coef *= -1
        return coef * coords_train[dim], coef * coords_sample[dim]

    x_trains = []
    x_samples = []
    for dim in dims:
        x_train, x_sample = extract_dim(dim)
        x_trains.append(x_train)
        x_samples.append(x_sample)

    # --- Automatic Limit Calculation ---
    if lims is None:
        lims = []
        for dim, x_train in zip(dims, x_trains):
            low, high = np.percentile(x_train, [1, 99])
            width = np.abs(high - low) * 0.2
            lim = [low - width, high + width]
            # Override with default limits for specific dimensions
            if dim == 'phi':
                lim = [180, -180]
            if dim == 'cth':
                lim = [-1, 1]
            if dim == 'cylR':
                lim[0] = max(0, lim[0]) # Radius cannot be negative
            if dim == 'r':
                # We typically have radius from the center of the Sun.
                # Hence we set r = 0 but this can be changed.
                lim[0] = 0
            lims.append(lim)
    lims_ordered = [[np.min(lim), np.max(lim)] for lim in lims]

    main_axs_flat = [] # To store main axes for the return value

    # --- Plotting Loop ---
    main_ylims = [[] for _ in range(n_rows)] 
    for i, (dim, x_train, x_sample) in enumerate(zip(dims, x_trains, x_samples)):
        row, col = (i // n_cols), (i % n_cols)

        # Select the main axis and the pull axis
        ax = axs[2 * row, col]
        ax_pull = axs[2 * row + 1, col]
        main_axs_flat.append(ax)

        current_lim = lims_ordered[i]
        bins = np.linspace(current_lim[0], current_lim[1], 65)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        bin_width = bins[1] - bins[0]

        # Calculate total counts/weights for normalization
        N_sample = len(x_sample)
        N_train = len(x_train) if weights_train is None else np.sum(weights_train)

        # Create histograms and normalize to get fractions per bin
        n_train_counts, _ = np.histogram(x_train, bins=bins, weights=weights_train)
        n_sample_counts, _ = np.histogram(x_sample, bins=bins)

        n_train_frac = n_train_counts / N_train
        n_sample_frac = n_sample_counts / N_sample

        # Convert fractions to density
        density_train = n_train_frac / np.max(n_train_frac)
        density_sample = n_sample_frac / np.max(n_sample_frac)

        # Plot main histograms
        ax.step(bin_centers, density_train, where='mid', color='C0', alpha=0.8, label='data')
        ax.step(bin_centers, density_sample, where='mid', color='C1', label='flow')

        # Calculate z-score (pull)
        with np.errstate(divide='ignore', invalid='ignore'):
            # Difference in fractions
            n_diff = n_sample_frac - n_train_frac
            # Uncertainty on the difference (using Poisson error approximation for fractions)
            n_diff_sigma = np.sqrt(n_sample_frac / N_sample + n_train_frac / N_train)
            z_score = n_diff / n_diff_sigma
            z_score = np.nan_to_num(z_score) # Replace NaN/inf with 0

        # Plot pull
        ax_pull.axhline(0, color='grey', lw=0.5)
        ax_pull.scatter(bin_centers, z_score, s=1.5, marker='o', color='C1')

        # --- Axis Styling and Labeling ---
        #ax.set_yscale('log')
        #main_ylims[row].append(ax.get_ylim())
        ax.set_ylim(0, 1.05)
        ax.set_xlim(lims[i])
        ax_pull.set_xlim(lims[i])
        ax_pull.set_ylim(-5, 5) # Set a standard range for z-score

        ax.set_xticklabels([]) # Remove x-labels from main plot
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax_pull.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax_pull.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax_pull.set_xlabel(labels[dim], labelpad=0, fontsize=10)

        # Special tick locator for phi angle
        if dim == 'phi':
            ax_pull.xaxis.set_major_locator(ticker.MultipleLocator(90))
        # Set y-labels only on the leftmost column
        if col == 0:
            ax.set_ylabel('Normalized count', labelpad=2, fontsize=10)
            ax_pull.set_ylabel('Poisson significance', labelpad=2, fontsize=10)
        else:
            ax.set_yticklabels([])
            ax_pull.set_yticklabels([])

        if i == 0:
            ax.legend(fontsize=8)
    # # Set consistent y-limits for main plots in the same row
    # for row in range(n_rows):
    #     if main_ylims[row]:
    #         common_ylim = [min(ylim[0] for ylim in main_ylims[row]), max(ylim[1] for ylim in main_ylims[row])]
    #         for col in range(n_cols):
    #             axs[2 * row, col].set_ylim(common_ylim)

    # Hide any unused axes in the grid
    for j in range(len(dims), n_rows * n_cols):
        row, col = (j // n_cols), (j % n_cols)
        axs[2 * row, col].set_axis_off()
        axs[2 * row + 1, col].set_axis_off()

    if fig_dir is not None:
        for fmt in fig_fmt:
            fig.savefig(fig_dir / f'{fname}.{fmt}', dpi=200, bbox_inches='tight')
        plt.close(fig)


# Geometry of `plot_simple_2d_marginal(fixed_layout=True)`, in inches. Taken from what the
# compressed layout produced across all eight projections, with the left margin set by the
# widest y tick labels among them. Every figure then has the same canvas and the same panel
# positions, so figures can be flipped through or animated without the panels jumping.
FIXED_LAYOUT = dict(width=8.2, left=0.85, right=0.25, bottom=0.55, gap=0.2,
                    cbar_gap=0.11, cbar_height=0.08, top=0.56, title=0.3)


def _fixed_marginal_axes(title):
    g = FIXED_LAYOUT
    panel = (g['width'] - g['left'] - g['right'] - 2 * g['gap']) / 3
    height = (g['bottom'] + panel + g['cbar_gap'] + g['cbar_height'] + g['top']
              + (g['title'] if title else 0.0))
    fig = plt.figure(figsize=(g['width'], height), dpi=200)
    axs, caxs = [], []
    for i in range(3):
        x0 = (g['left'] + i * (panel + g['gap'])) / g['width']
        axs.append(fig.add_axes([x0, g['bottom'] / height, panel / g['width'], panel / height]))
        caxs.append(fig.add_axes([x0, (g['bottom'] + panel + g['cbar_gap']) / height,
                                  panel / g['width'], g['cbar_height'] / height]))
    if title:
        fig.text(0.5, 1 - 0.5 * g['title'] / height, title, ha='center', va='center',
                 fontsize=11)
    return fig, axs, caxs


def plot_simple_2d_marginal(
        coords_sample, coords_train, weights_train, dim1, dim2,
        lims=None, cmap='viridis', logscale=False, fig_dir=None, fig_fmt=('png',),
        dont_overwrite_skymap_lims=False, fixed_layout=False, title=None, is_gaia=True,
        panel_titles=None, diff_cmap='coolwarm_r',
    ):
    """Reference density, sample density and their Poisson significance, side by side.

    `fixed_layout=True` places the panels at fixed positions (`FIXED_LAYOUT`) instead of
    letting matplotlib fit them to the tick labels, and saves the whole canvas instead of a
    tight crop. The default layout moves panels by a few pixels whenever the labels change
    width, which is invisible in one figure and a jitter across a series. `title` adds a
    line above the colorbars; it is only drawn with the fixed layout. `panel_titles`, three
    strings, replace the default headings (true density, flow, significance) when the two
    samples are something else. The third panel is sample - reference in Poisson sigma; the
    default `diff_cmap` draws an excess in blue, `'coolwarm'` in red.
    """
    labels = [
        '$R\mathrm{\ (kpc)}$', '$z\mathrm{\ (kpc)}$', r'cylindrical $\phi$ (deg)', '$v_R\mathrm{\ (km/s)}$', '$v_z\mathrm{\ (km/s)}$', r'$-v_{\phi}\mathrm{\ (km/s)}$',
        '$x\mathrm{\ (kpc)}$', '$y\mathrm{\ (kpc)}$', '$z\mathrm{\ (kpc)}$', '$v_x\mathrm{\ (km/s)}$', '$v_y\mathrm{\ (km/s)}$', '$v_z\mathrm{\ (km/s)}$',
        '$r\mathrm{\ (kpc)}$', r'$\ell\mathrm{\ (deg)}$', r'$\cos \theta$', '$v_r\mathrm{\ (km/s)}$', r'$v_{\theta}\mathrm{\ (km/s)}$', r'$v_{\ell}\mathrm{\ (km/s)}$'
    ]
    keys = [
        'cylR', 'cylz', 'cylphi', 'cylvR', 'cylvz', 'cylvT',
        'x', 'y', 'z', 'vx', 'vy', 'vz',
        'r', 'phi', 'cth', 'vr', 'vth', 'vT'
    ]

    if fixed_layout:
        fig, axs, caxs = _fixed_marginal_axes(title)
    else:
        fig, all_axs = plt.subplots(
            2, 3,
            figsize=(8, 5),
            dpi=200,
            gridspec_kw=dict(width_ratios=[1,1,1], height_ratios=[0.1,3]),
            layout='compressed'
        )
        axs = all_axs[1,:]
        caxs = all_axs[0,:]

    def extract_dims(dim):
        coef = 100 if is_gaia and dim in [
            'cylvR', 'cylvz', 'cylvT', 'vx', 'vy', 'vz', 'vr', 'vth', 'vT',
        ] else 1
        if dim in ['phi']:
            coef = 180/np.pi
        if dim in ['cylvT']:
            coef *= -1

        return coef*coords_train[dim], coef*coords_sample[dim]

    x_train, x_sample = extract_dims(dim1)
    y_train, y_sample = extract_dims(dim2)
    if not is_gaia:
        labels = [s.replace(r'\mathrm{\ (kpc)}', '').replace(r'\mathrm{\ (km/s)}', '') for s in labels]
    labels = {k:l for k,l in zip(keys,labels)}

    if lims is None:
        # Take the 1th and 99th percentile
        lims = [
            [np.percentile(x_train, 1), np.percentile(x_train, 99)],
            [np.percentile(y_train, 1), np.percentile(y_train, 99)]
        ]
        k = 0.2
        for lim in lims:
            w = np.abs(lim[1] - lim[0]) * k
            lim[0] -= w
            lim[1] += w
        # Flip the x-axis if it's phi
        if not dont_overwrite_skymap_lims:
            if dim1 == 'phi':
                lims[0] = [-180, 180]
            if dim2 == 'cth':
                lims[1] = [-1, 1]
        else:
            # Flip the x-axis if it's phi
            if dim1 == 'phi':
                lims[0] = lims[0][::-1]
    lims_ordered = [[np.min(lims[0]), np.max(lims[0])], [np.min(lims[1]), np.max(lims[1])]]
    kw = dict(range=lims_ordered, bins=64)

    n_train = len(x_train) if weights_train is None else np.sum(weights_train)
    n_sample = len(x_sample)

    if logscale:
        kw_col = dict(cmap=cmap, norm=colors.LogNorm(vmin=1, vmax=3000))
    else:
        kw_col = dict(cmap=cmap)

    #vmax = np.max(np.histogram2d(x_train, y_train, **kw)[0])
    vmax = None
    kw['rasterized'] = True
    nt, _, _, im = axs[0].hist2d(x_train, y_train, weights=weights_train, **kw, **kw_col, vmax=vmax, vmin=0)
    cb = fig.colorbar(im, cax=caxs[0], orientation='horizontal')
    cb.ax.xaxis.set_ticks_position('top')

    ns,_,_,im = axs[1].hist2d(x_sample, y_sample, **kw, **kw_col, weights=np.full(len(x_sample), n_train/n_sample), vmax=vmax, vmin=0)
    ns *= n_sample/n_train
    cb = fig.colorbar(im, cax=caxs[1], orientation='horizontal')
    cb.ax.xaxis.set_ticks_position('top')

    dn = ns/n_sample - nt/n_train
    # Poisson noise of both samples, from their pooled rate. The flow's histogram is a
    # finite sample too: leaving its noise out overstates |dn| by sqrt(1 + n_train/n_sample).
    rate = (ns + nt) / (n_sample + n_train)
    with np.errstate(divide='ignore', invalid='ignore'):
        dn /= np.sqrt(rate * (1/n_sample + 1/n_train))
    vmax = 5.

    im = axs[2].imshow(
        dn.T,
        extent=lims_ordered[0]+lims_ordered[1],
        cmap=diff_cmap,
        vmin=-vmax, vmax=vmax,
        origin='lower', aspect='auto',
        rasterized=True,
        interpolation='none'
    )
    cb = fig.colorbar(
        im, cax=caxs[2],
        orientation='horizontal'
    )
    cb.set_ticks([-5, -2.5, 0, 2.5, 5])
    cb.ax.xaxis.set_ticks_position('top')

    axs[1].set_yticklabels([])
    axs[2].set_yticklabels([])

    for ax in axs:
        ax.set_xlabel(labels[dim1], labelpad=0, fontsize=10)
        # 90-degree ticks suit a full-sky range. A narrow footprint (e.g. a 6-degree cone)
        # would get no tick at all, so keep matplotlib's automatic ticks there.
        if dim1 == 'phi' and abs(lims_ordered[0][1] - lims_ordered[0][0]) >= 180:
            ax.xaxis.set_major_locator(ticker.MultipleLocator(90))
        ax.set_box_aspect(1)

    axs[0].set_ylabel(labels[dim2], labelpad=2, fontsize=10)

    for cax, t in zip(caxs, panel_titles or (
            r'$\mathrm{True\ Stellar\ Density}$', r'$\mathrm{Normalizing\ Flow}$',
            r'$\mathrm{Poisson\ significance} \ \left( \sigma \right)$')):
        cax.set_title(t, fontsize=10)

    if lims[0][0] > lims[0][1]:
        for ax in axs:
            ax.invert_xaxis()

    if fig_dir is not None:
        for fmt in fig_fmt:
            fig.savefig(fig_dir / f'sample_density_{dim1}_{dim2}.{fmt}', dpi=200,
                        bbox_inches=None if fixed_layout else 'tight')
        plt.close(fig)


@eqx.filter_jit
def _log_prob_rows(model, which, eta, theta=None):
    """ln of one component at each row: "full", "spatial" (n(x), from eta[:, :3]), "velocity"
    (p(v | x)) or "theta" (g(θ))."""
    th = () if theta is None else (theta,)
    if which == "spatial":
        return model.log_prob_position(eta[:, :3], *th)
    if which == "velocity":
        return model.log_prob_velocity_given_position(eta, *th)
    if which == "theta":
        return model.log_prob_theta(theta)
    return model.log_prob(eta, *th)


def row_log_probs(flow_model, part, batch_size):
    """ln of each component of `flow_model` at every row of `part`, as float64 arrays.

    The keys are "full" and, for a conditional flow, "spatial", "velocity" and, with θ,
    "theta"; "full" is then their sum. Each is solved with `utils.two_pass_logp`, so a star
    whose ODE solve does not finish within the flow's own step cap is NaN, not an error.
    """
    theta_dim = getattr(flow_model, "theta_dim", 0)
    eta = np.asarray(part["eta"])
    n_eta = eta.shape[1]
    rows = np.concatenate([eta, np.asarray(part["theta"], dtype=eta.dtype)], axis=1) if theta_dim else eta
    if hasattr(flow_model, "log_prob_position"):
        names = ["spatial", "velocity"] + (["theta"] if theta_dim else [])
    else:
        names = ["full"]
    capped = {}

    def model_at(cap):
        if cap not in capped:
            capped[cap] = with_solver_limits(flow_model, cap, throw=False)
        return capped[cap]

    out = {}
    for name in names:
        def evaluate(cap, xb, name=name):
            th = jnp.asarray(xb[:, n_eta:]) if theta_dim else None
            return _log_prob_rows(model_at(cap), name, jnp.asarray(xb[:, :n_eta]), th)
        out[name] = utils.two_pass_logp(evaluate, rows, batch_size)[0]
    if "full" not in out:
        out["full"] = sum(out[name] for name in names)
    return out


def value_and_grad_fn(model, eta_batch, theta_batch=None):
    if theta_batch is None:
        return jax.vmap(eqx.filter_value_and_grad(model.log_prob))(eta_batch)
    # d/d eta at fixed θ: the gradient the CBE uses
    return jax.vmap(eqx.filter_value_and_grad(model.log_prob))(eta_batch, theta_batch)


def plot_theta_marginals(theta_sample, theta_train, weights_train, names, fig_dir, fig_fmt=('png',)):
    """1D histograms of each θ column: the flow's samples against the training data."""
    d = theta_train.shape[1]
    fig, axs = plt.subplots(1, d, figsize=(3 * d, 2.6), dpi=140, squeeze=False, layout='compressed')
    for i, ax in enumerate(axs[0]):
        lo, hi = np.percentile(theta_train[:, i], [0.5, 99.5])
        bins = np.linspace(lo, hi, 61)
        ax.hist(theta_train[:, i], bins=bins, weights=weights_train, density=True, histtype='step',
                color='k', label='train')
        ax.hist(theta_sample[:, i], bins=bins, density=True, histtype='step', color='C1', label='flow')
        ax.set_xlabel(names[i] if i < len(names) else f'theta{i}')
        ax.set_yticks([])
    axs[0][0].legend(fontsize=7, frameon=False)
    for fmt in fig_fmt:
        fig.savefig(Path(fig_dir) / f'1d_sample_density_theta.{fmt}', dpi=200, bbox_inches='tight')
    plt.close(fig)


# Catalogue quantiles of a label that bound the rows of `plot_theta_slices`. The thin tails
# get rows of their own: on the barred mock the lowest 3% of Fe/H is the halo and the next
# 12% mostly the thick disk, which equal-count terciles would merge with the thin disk.
THETA_SLICE_QUANTILES = (0.0, 0.03, 0.15, 0.5, 0.85, 1.0)
THETA_LABELS = {'feh': '[Fe/H]', 'M_abs': '$M_G$', 'absmag': '$M_G$'}
SLICE_DIMS = {'cylR': '$R$ (kpc)', 'cylz': '$z$ (kpc)', 'cylvR': '$v_R$ (km/s)',
              'cylvT': r'$-v_\phi$ (km/s)', 'cylvz': '$v_z$ (km/s)'}


def _slice_values(coords, dim, is_gaia=True):
    """A coordinate in the units of the other basic plots (km/s, and cylvT as -v_phi, positive for rotation)."""
    v = np.asarray(coords[dim], dtype=np.float64)
    if dim.startswith('cylv'):
        v = v * (100. if is_gaia else 1.)
    return -v if dim == 'cylvT' else v


def _weighted_quantiles(x, w, q):
    order = np.argsort(x)
    cw = np.cumsum(np.asarray(w, dtype=np.float64)[order])
    return np.interp(np.asarray(q) * cw[-1], cw, np.asarray(x)[order])


def _moments(x, w):
    """Weighted mean, standard deviation, and the standard errors of both."""
    w = np.asarray(w, dtype=np.float64)
    mean = np.sum(w * x) / np.sum(w)
    std = np.sqrt(np.sum(w * (x - mean) ** 2) / np.sum(w))
    n_eff = np.sum(w) ** 2 / np.sum(w ** 2)
    return mean, std, std / np.sqrt(n_eff), std / np.sqrt(2 * n_eff)


def plot_theta_slices(coords_sample, theta_sample, coords_train, theta_train, weights_train, names, fig_dir,
                      fig_fmt=('png',), is_gaia=True, n_profile_bins=24, min_count=50):
    """Flow against catalogue at fixed label, two figures per θ column:

    theta_slices_<name>: rows are catalogue quantile bins of the label (THETA_SLICE_QUANTILES),
        columns the 1D distributions of R, z, v_R, v_phi, v_z within that bin. Each row is
        normalised on its own, so a thin population's shape is visible beside a thick one's.
    theta_profiles_<name>: mean and dispersion of the same coordinates in equal-width label
        bins between the catalogue's 0.5 and 99.5 percentiles, with standard errors. A flow
        that ignored θ would draw flat lines here.

    Both compare like with like only when the flow's labels follow the catalogue's: θ drawn
    from the catalogue, or from a trained g(θ).
    """
    theta_sample, theta_train = np.asarray(theta_sample), np.asarray(theta_train)
    w_train = np.asarray(weights_train, dtype=np.float64)
    dims = list(SLICE_DIMS)
    train = {d: _slice_values(coords_train, d, is_gaia) for d in dims}
    sample = {d: _slice_values(coords_sample, d, is_gaia) for d in dims}
    ranges = {}
    for d in dims:
        lo, hi = _weighted_quantiles(train[d], w_train, [0.005, 0.995])
        pad = 0.05 * (hi - lo)
        ranges[d] = (max(lo - pad, 0.) if d == 'cylR' else lo - pad, hi + pad)
    records = {}
    for i in range(theta_train.shape[1]):
        name = names[i] if i < len(names) else f'theta{i}'
        label = THETA_LABELS.get(name, name)
        t_train, t_sample = theta_train[:, i], theta_sample[:, i]

        quantile_edges = _weighted_quantiles(t_train, w_train, THETA_SLICE_QUANTILES)
        edges = quantile_edges.copy()
        edges[0], edges[-1] = -np.inf, np.inf     # the flow's labels may fall outside the catalogue's
        n_rows = len(edges) - 1
        fig, axs = plt.subplots(n_rows, len(dims), figsize=(2.6 * len(dims), 1.7 * n_rows), dpi=140,
                                layout='compressed', squeeze=False)
        rows = []
        for r in range(n_rows):
            in_train = (t_train >= edges[r]) & (t_train < edges[r + 1])
            in_sample = (t_sample >= edges[r]) & (t_sample < edges[r + 1])
            lo_q, hi_q = THETA_SLICE_QUANTILES[r], THETA_SLICE_QUANTILES[r + 1]
            lo_s = '' if r == 0 else f'{edges[r]:.2f} ≤ '
            hi_s = '' if r == n_rows - 1 else f' < {edges[r + 1]:.2f}'
            rows.append(dict(quantiles=[lo_q, hi_q],
                             edges=[float(quantile_edges[r]), float(quantile_edges[r + 1])],
                             n_train=int(in_train.sum()), n_sample=int(in_sample.sum())))
            for c, d in enumerate(dims):
                ax = axs[r, c]
                bins = np.linspace(*ranges[d], 51)
                if in_train.sum():
                    ax.hist(train[d][in_train], bins=bins, weights=w_train[in_train], density=True,
                            histtype='step', color='k', label='catalogue')
                if in_sample.sum():
                    ax.hist(sample[d][in_sample], bins=bins, density=True, histtype='step', color='C1',
                            label='flow')
                ax.set_yticks([])
                if r == n_rows - 1:
                    ax.set_xlabel(SLICE_DIMS[d])
                else:
                    ax.set_xticklabels([])
            axs[r, 0].set_ylabel(f'{lo_s}{label}{hi_s}\n{lo_q:.0%}–{hi_q:.0%}\n'
                                 f'{in_train.sum()} / {in_sample.sum()}', fontsize=7)
        axs[0, 0].legend(fontsize=6, frameon=False)
        fig.suptitle(f'Distributions in {label} bins (catalogue quantiles); row labels give the '
                     'catalogue / flow counts', fontsize=9, x=0.01, ha='left')
        for fmt in fig_fmt:
            fig.savefig(Path(fig_dir) / f'theta_slices_{name}.{fmt}', dpi=200, bbox_inches='tight')
        plt.close(fig)

        lo, hi = _weighted_quantiles(t_train, w_train, [0.005, 0.995])
        pbins = np.linspace(lo, hi, n_profile_bins + 1)
        centres = 0.5 * (pbins[1:] + pbins[:-1])
        panels = [('cylvT', 0, r'$\langle -v_\phi \rangle$ (km/s)'), ('cylvR', 1, r'$\sigma_{v_R}$ (km/s)'),
                  ('cylvT', 1, r'$\sigma_{v_\phi}$ (km/s)'), ('cylvz', 1, r'$\sigma_{v_z}$ (km/s)'),
                  ('cylz', 1, r'$\sigma_z$ (kpc)'), ('cylR', 0, r'$\langle R \rangle$ (kpc)')]
        fig, axs = plt.subplots(2, 3, figsize=(10, 5.4), dpi=140, layout='compressed')
        for ax, (d, moment, ylabel) in zip(axs.flat, panels):
            for vals, t, w, color, lab in ((train[d], t_train, w_train, 'k', 'catalogue'),
                                           (sample[d], t_sample, np.ones(len(t_sample)), 'C1', 'flow')):
                y, e = np.full(n_profile_bins, np.nan), np.full(n_profile_bins, np.nan)
                for b in range(n_profile_bins):
                    m = (t >= pbins[b]) & (t < pbins[b + 1])
                    if m.sum() >= min_count:
                        mean, std, se_mean, se_std = _moments(vals[m], w[m])
                        y[b], e[b] = (mean, se_mean) if moment == 0 else (std, se_std)
                ax.plot(centres, y, color=color, lw=1.2, label=lab)
                ax.fill_between(centres, y - e, y + e, color=color, alpha=0.25, lw=0)
            ax.set_xlabel(label)
            ax.set_ylabel(ylabel)
        axs[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle(f'Moments against {label} (bands are ±1 standard error; bins with fewer than '
                     f'{min_count} stars in either set are blank)', fontsize=9, x=0.01, ha='left')
        for fmt in fig_fmt:
            fig.savefig(Path(fig_dir) / f'theta_profiles_{name}.{fmt}', dpi=200, bbox_inches='tight')
        plt.close(fig)
        records[name] = dict(slices=rows, profile_edges=[float(lo), float(hi)], n_profile_bins=n_profile_bins)
    return records


def do_plots(coords_sample, coords_train, weights_train, fig_dir, fig_fmt=('png',), dont_overwrite_skymap_lims=False, is_gaia=True):
    # Cartesian projections
    plot_simple_1d_marginal(
        coords_sample, coords_train, weights_train,
        'x', 'y', 'z', 'vx', 'vy', 'vz',
        n_rows=2, fig_dir=fig_dir, fname='1d_sample_density_cartesian', fig_fmt=fig_fmt, is_gaia=is_gaia
    )

    # Spherical projections
    plot_simple_1d_marginal(
        coords_sample, coords_train, weights_train,
        'r', 'phi', 'cth', 'vr', 'vT', 'vth',
        n_rows=2, fig_dir=fig_dir, fname='1d_sample_density_spherical', fig_fmt=fig_fmt, is_gaia=is_gaia
    )

    # Cylindrical projections
    plot_simple_1d_marginal(
        coords_sample, coords_train, weights_train,
        'cylR', 'cylz', 'cylphi', 'cylvR', 'cylvz', 'cylvT',
        n_rows=2, fig_dir=fig_dir, fname='1d_sample_density_cylindrical', fig_fmt=fig_fmt, is_gaia=is_gaia
    )

    print("Saved 1d sample density plots")

    # Cartesian projections
    for dim1, dim2 in [
            ('x', 'y'), ('vx', 'vy'), ('z', 'vz'),
            ('phi', 'cth'), ('r', 'vr'), ('r', 'phi'),
            ('cylR', 'cylz'), ('cylvz', 'cylvT')
    ]:
        plot_simple_2d_marginal(
            coords_sample, coords_train, weights_train,
            dim1=dim1, dim2=dim2, cmap='viridis', fig_dir=fig_dir, fig_fmt=fig_fmt, is_gaia=is_gaia,
            dont_overwrite_skymap_lims=dont_overwrite_skymap_lims
        )

    print("Saved 2d sample density plots")


def benchmark(
    flow_model, key, time_logger, train_data, val_data, loss_history, spherical_origin=(0.0, 0.0, 0.0),
    cylindrical_origin=(8.277, 0.0, -utils.DEFAULT_Z_SUN), fig_fmt=('png',), n_samples=100000, skip_loss_calculation=False,
    valid_points=None, theta_source='auto', *, save_dir,
):
    """
    For benchmarking we do the following, while keeping track how much time each
    thing takes:
    * Compute the loss on val set
    * Compute the loss on train set
    * Draw n_samples number of samples and plot them in a couple of basic projections
      (x-y, vx-vy, z-vz, and phi-cth)
    * Calculate gradients for the first n_samples // 100 samples
    The figures go into `save_dir`, by convention `<stage>/members/flow_<i>/` of the run's plot tree.

    For a flow conditioned on θ, `theta_source` says where the samples' labels come from:
    "flow" draws θ ~ g(θ), "catalogue" resamples the training split's labels (by weight),
    and "auto" takes "flow" only when the loss history shows g was trained. A search trial
    trains one component, so a stitched trial pair carries an untrained g: its θ must come
    from the catalogue. Either way x ~ n(x | θ) and v ~ p(v | x, θ). Catalogue labels go to
    `save_dir/theta_catalogue/`, so they never mix with draws from g.
    """
    theta_dim = getattr(flow_model, 'theta_dim', 0)
    if theta_source not in ('auto', 'flow', 'catalogue'):
        raise ValueError(f"theta_source must be auto, flow or catalogue, not {theta_source!r}")
    if not theta_dim:
        theta_source = None
    elif theta_source == 'auto':
        theta_source = 'flow' if loss_history is not None and 'train_theta' in loss_history else 'catalogue'
        print(f"θ for the samples: {theta_source} "
              + ("(g(θ) was trained)" if theta_source == 'flow'
                 else "(no g(θ) training history, e.g. a stitched search trial)"), flush=True)
    save_dir = Path(save_dir) / ('theta_catalogue' if theta_source == 'catalogue' else '')
    save_dir.mkdir(parents=True, exist_ok=True)

    # Plot the loss
    if loss_history is not None:
        if 'train_pos' in loss_history and 'val_pos' in loss_history:
            lh = {'train': loss_history['train_pos'], 'val': loss_history['val_pos'], 'lr': loss_history['lr_pos']}
            utils.plot_loss(lh, save_dir / f'flow-pos-{flow_model.checkpoint_index}_loss.png')
            lh = {'train': loss_history['train_vel'], 'val': loss_history['val_vel'], 'lr': loss_history['lr_vel']}
            utils.plot_loss(lh, save_dir / f'flow-vel-{flow_model.checkpoint_index}_loss.png')
            if 'train_theta' in loss_history:
                lh = {'train': loss_history['train_theta'], 'val': loss_history['val_theta'], 'lr': loss_history['lr_theta']}
                utils.plot_loss(lh, save_dir / f'flow-theta-{flow_model.checkpoint_index}_loss.png')
        else:
            utils.plot_loss(loss_history, save_dir / f'flow-{flow_model.checkpoint_index}_loss.png')

    batch_size = 4096
    grad_batch_size = 500
    # Labels θ: the losses are of ln g + ln n + ln p, with the θ part reported on its own.
    if theta_dim:
        for part in (train_data, val_data):
            if part is not None and "theta" not in part:
                raise ValueError(f"the flow is conditioned on {flow_model.theta_names}; the data must carry theta")

    performance_data = {}
    fname_performance = save_dir / "performance.json"
    splits = (("val", "validation", "Validation", val_data), ("train", "train", "Train", train_data))
    for split, name, label, part in splits:
        if part is None or skip_loss_calculation:
            continue
        n_batches = (part["eta"].shape[0] + batch_size - 1) // batch_size
        print(f"Calculating final {name} loss in batches of {batch_size}... (n_batches = {n_batches})")
        timer = f"Benchmarking | {label} Loss Calculation"
        time_logger.start(timer)
        lp = row_log_probs(flow_model, part, batch_size)
        time_logger.stop(timer)
        # A star whose ODE solve stalled has no log p; the losses are over the others.
        ok = np.all([np.isfinite(v) for v in lp.values()], axis=0)
        n_stalled = int((~ok).sum())
        if n_stalled:
            print(f"WARNING: {n_stalled} of {len(ok)} {name} stars need more than {utils.FULL_MAX_STEPS} "
                  "ODE steps; the losses below leave them out.")
        w = np.asarray(part["weights"], dtype=np.float64)[ok]
        loss = {k: -float(np.sum(w * v[ok]) / np.sum(w)) for k, v in lp.items()}
        if "spatial" in loss:
            print(f"Final spatial loss on entire {name} set: {loss['spatial']:.6f}")
        print(f"Final loss on entire {name} set: {loss['full']:.6f}  (duration: {time_logger.get_duration(timer):.2f} s)")

        performance_data[f"final_{split}_loss"] = round(loss["full"], 6)
        for k in ("theta", "spatial", "velocity"):
            if k in loss:
                performance_data[f"final_{split}_loss_{k}"] = round(loss[k], 6)
        performance_data[f"n_stalled_{split}"] = n_stalled
        with open(fname_performance, "w") as f:
            json.dump(performance_data, f, indent=4)

    n_batches = n_samples // batch_size
    key, sample_key = jax.random.split(key)
    sample_keys = jax.random.split(sample_key, n_batches)
    print(f"Generating {n_samples} samples in {n_batches} batches of {batch_size}...")
    fname = save_dir / 'flow_samples.npz'
    if fname.exists():
        print(f"Samples file {fname} already exists, skipping sampling.")
        loaded = np.load(fname)
        samples = loaded['samples'][:n_samples]
        theta_samples = loaded['theta'][:n_samples] if theta_dim else None
    else:
        time_logger.start("Benchmarking | Sampling")
        samples, theta_samples = [], []
        if theta_source == 'catalogue':
            w = np.asarray(train_data['weights'], dtype=np.float64)
            pick = np.random.default_rng(0).choice(len(w), n_batches * batch_size, p=w / w.sum())
            theta_pool = np.asarray(train_data['theta'], dtype=np.float32)[pick]
        for i in tqdm(range(n_batches)):
            if theta_source == 'catalogue':
                th_i = jnp.asarray(theta_pool[i * batch_size:(i + 1) * batch_size])
                theta_samples.append(th_i)
                samples.append(flow_model.sample(sample_keys[i], batch_size, th_i))
            elif theta_dim:
                # θ ~ g, then x ~ n(x | θ) and v ~ p(v | x, θ)
                eta_i, th_i = flow_model.sample_with_theta(sample_keys[i], batch_size)
                theta_samples.append(th_i)
                samples.append(eta_i)
            else:
                samples.append(flow_model.sample(sample_keys[i], batch_size))
        samples = jnp.concatenate(samples)
        theta_samples = jnp.concatenate(theta_samples) if theta_dim else None
        time_logger.stop("Benchmarking | Sampling")
        print(f"Sampling {n_samples} points took: {time_logger.get_duration('Benchmarking | Sampling'):.4f} s")
        print(f"Saving samples to {save_dir / 'flow_samples.npz'}")
        extra = {} if theta_samples is None else {'theta': np.array(theta_samples)}
        np.savez(save_dir / 'flow_samples.npz', samples=np.array(samples), **extra)

    sample_ok = slice(None)
    train_ok = slice(None)
    if valid_points is not None:
        sample_ok = valid_points(np.asarray(samples))
        train_ok = valid_points(train_data['eta'])
        if not sample_ok.any() or not train_ok.any():
            raise ValueError('The benchmark spatial cut must retain both flow draws and catalogue stars')
        print(f'Matched spatial selection: DF {sample_ok.sum()}/{len(sample_ok)}, '
              f'catalogue {train_ok.sum()}/{len(train_ok)}', flush=True)

    coords_sample = utils.plot_coords(samples[sample_ok], spherical_origin, cylindrical_origin)
    coords_train = utils.plot_coords(train_data["eta"][train_ok], spherical_origin, cylindrical_origin)

    weights = train_data["weights"][train_ok]
    do_plots(coords_sample, coords_train, weights, save_dir, fig_fmt)
    if theta_dim:
        theta_ok = np.asarray(theta_samples)[sample_ok]
        plot_theta_marginals(theta_ok, train_data["theta"][train_ok], weights,
                             flow_model.theta_names, save_dir, fig_fmt)
        performance_data["theta_source"] = theta_source
        performance_data["theta_slices"] = plot_theta_slices(
            coords_sample, theta_ok, coords_train, train_data["theta"][train_ok], weights,
            flow_model.theta_names, save_dir, fig_fmt)
        print(f"Saved θ slice and profile plots ({theta_source} labels)", flush=True)

    # Calculating gradients
    n_samples = 1000
    n_batches = n_samples // grad_batch_size
    print(f"Calculating gradients in {n_batches} batches of {grad_batch_size}...")
    time_logger.start("Benchmarking | Gradient Calculation")
    for i in tqdm(range(n_batches)):
        eta_batch = samples[i * grad_batch_size: (i + 1) * grad_batch_size]
        th_batch = None if theta_samples is None else theta_samples[i * grad_batch_size: (i + 1) * grad_batch_size]
        logp_batch, dlogp_deta_batch = value_and_grad_fn(flow_model, eta_batch, th_batch)
    time_logger.stop("Benchmarking | Gradient Calculation")
    dt = time_logger.get_duration("Benchmarking | Gradient Calculation")
    print(f"Gradient calculation took: {dt:.4f} s")

    # Save final losses and how much time everything took
    performance_data["training_time"] = time_logger.get_duration("Flow training", 1e-9)
    # Add extra timings for subcategories of Training
    for key in time_logger.times.keys():
        if key.startswith("Training | ") or key.startswith('Benchmarking | '):
            performance_data[key] = round(time_logger.get_duration(key), 3)
    # for key in time_logger.times.keys():
    #     if key.startswith("Training | "):
    #         performance_data[f'{key} %'] = performance_data[key] / training_time * 100 if training_time > 0 else 0
    # Save it as a json file
    with open(fname_performance, "w") as f:
        json.dump(performance_data, f, indent=4)
    print(f"Saved performance metrics to {fname_performance}")
