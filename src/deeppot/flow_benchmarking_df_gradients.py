from pathlib import Path
from urllib.parse import quote
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
import h5py


DF_CUBOID_GROUPS = {
    'data_reference': {1}, 'counts': {2, 3, 4}, 'lnp': {5, 6, 7},
    'scores': {8, 9, 10, 11}, 'gradient_scatter': {12, 13}, 'disagreement': {14, 15, 16},
    'pooled_moments': set(range(17, 23)), 'reference_offsets': {23, 24},
}


def cuboid_fields(eta, lnp, gradients, bins, geometry, selected=None, reference=None):
    """DF diagnostics from existing aligned arrays only; never load a flow.

    Member files contain values on a COMMON sample cloud. Counts and moments therefore
    have no member scatter. ln p maps describe saved sampled values, not marginal densities.
    Pointwise disagreement is reduced before binning, unlike the std of a bin median.
    """
    from deeppot import utils
    selected = {1, 5, 6, 7, 12, 13} if selected is None else set(selected)
    physical = geometry['physical_units']
    velocity_scale = 100. if physical else 1.
    g = np.asarray(gradients)
    fields = []

    def add(i, stem, values, projection, title, quantity, *, members=False,
            scale='linear', fractional=False, **kwargs):
        if i not in selected:
            return
        fields.append(dict(id=i, name=f'cuboids_{i}_{stem}',
                           **({'members': np.asarray(values)} if members else {'values': np.asarray(values)}),
                           projection=projection, title=title, quantity=quantity, scale=scale,
                           fractional=fractional, signed=scale == 'signed', **kwargs))

    add(2, 'count_x_y_df', bins['x_y'].statistic(kind='count'), 'x_y',
        'Saved DF samples per bin, central slab', 'count_df_xy')
    for i, proj in [(3, 'z_vz'), (4, 'vR_vphi')]:
        add(i, f'count_{proj}_df', bins[proj].statistic(kind='count'), proj,
            'Saved DF samples per bin', 'count_df_' + proj, scale='log' if i == 3 else 'linear')
    if selected & {5, 6, 7}:
        # Use the saved native velocity-density convention for ln p; std is
        # unchanged by a change of velocity units. Never divide std by ln p.
        for i, proj in [(5, 'x_y'), (6, 'z_vz'), (7, 'vR_vphi')]:
            if i in selected:
                values = [bins[proj].statistic(v) for v in lnp]
                add(i, f'lnp_{proj}_df', values, proj, r'Binned median $\ln p$',
                    'lnp', members=True, scale='linear', std_scale='linear')
    score_specs = [(8, 'dlnp_dz_z_vz_df', g[:, :, 2], 'z_vz', r'$\partial_z\ln p$', 'score_x'),
                   (9, 'dlnp_dvz_z_vz_df', g[:, :, 5]/velocity_scale, 'z_vz', r'$\partial_{v_z}\ln p$', 'score_v')]
    if selected & {10, 11}:
        radial, azimuthal = [], []
        for member in g:
            projected = utils.calc_coords(eta, cylindrical_origin=geometry['cylindrical_origin'],
                                          vector_field=member[:, 3:]/velocity_scale)
            radial.append(projected['cylR']); azimuthal.append(projected['cylphi'])
        score_specs += [(10, 'dlnp_dvR_vR_vphi_df', radial, 'vR_vphi', r'$\partial_{v_R}\ln p$', 'score_v'),
                        (11, 'dlnp_dvphi_vR_vphi_df', azimuthal, 'vR_vphi', r'$\partial_{v_\phi}\ln p$', 'score_v')]
    for i, stem, values, proj, title, quantity in score_specs:
        if i in selected:
            unit = (' (kpc$^{-1}$)' if quantity == 'score_x' else ' ((km/s)$^{-1}$)') if physical else ''
            add(i, stem, [bins[proj].statistic(v) for v in values], proj,
                'Binned median ' + title + unit, quantity, members=True, scale='signed', std_scale='log')
    if len(g) > 1:
        for i, part, components in [(12, 'gradx', slice(0, 3)), (13, 'gradv', slice(3, 6))]:
            if i in selected:
                relative = relative_gradient_scatter(lnp, g[:, :, components])
                # Mask a vanishing ensemble mean before binning. The statistic is
                # the median of pointwise relative vector scatter, not scatter of
                # a bin's mean gradient (whose directions can cancel).
                b = bins['x_y']
                finite_bins = utils.BinnedValues(np.where(np.isfinite(relative), b.labels, -1), b.shape, b.min_count)
                axis = 'x' if i == 12 else 'v'
                add(i, f'{part}_relative_std_x_y_df', finite_bins.statistic(relative), 'x_y',
                    rf'$\mathrm{{std}}(\nabla_{axis}p)/|\langle\nabla_{axis}p\rangle|$',
                    part+'_relative_std', scale='log')
    if len(g) > 1:
        for i, part, components, factor in [(14, 'gradx', slice(0, 3), 1.), (15, 'gradv', slice(3, 6), velocity_scale)]:
            if i in selected:
                variance = np.sum(np.var(g[:, :, components].astype(float), axis=0, ddof=1), axis=-1)/factor**2
                add(i, f'{part}_disagreement_x_y_df', np.sqrt(bins['x_y'].statistic(variance, 'mean')), 'x_y',
                    'RMS pointwise ensemble spread: ' + part, part + '_disagreement', scale='log')
        if 16 in selected:
            variance = np.var(np.asarray(lnp, dtype=float), axis=0, ddof=1)
            add(16, 'lnp_disagreement_x_y_df', np.sqrt(bins['x_y'].statistic(variance, 'mean')), 'x_y',
                'RMS pointwise ensemble spread: ln p', 'lnp_disagreement', scale='log')
    if selected & set(range(17, 23)):
        coords = utils.calc_coords(eta, cylindrical_origin=geometry['cylindrical_origin'],
                                  cylindrical_vel_origin=geometry['velocity_origin'])
        for k, (axis, key) in enumerate([('vR', 'cylvR'), ('vphi', 'cylvT'), ('vz', 'vz')]):
            v = velocity_scale * coords[key]
            mean = bins['x_y'].statistic(v, 'mean')
            sigma = np.sqrt(np.maximum(0., bins['x_y'].statistic(v*v, 'mean') - mean**2))
            add(17+k, f'mean_{axis}_x_y_df', mean, 'x_y', 'Pooled sample mean ' + axis, 'mean_' + axis, scale='signed')
            add(20+k, f'sigma_{axis}_x_y_df', sigma, 'x_y', 'Pooled sample dispersion ' + axis, 'sigma_' + axis, scale='log')
    if reference is not None:
        if 23 in selected:
            add(23, 'delta_lnp_x_y_df', [bins['x_y'].statistic(v-reference['lnp']) for v in lnp], 'x_y',
                'Binned median ln p minus saved combined ln p', 'delta_lnp', members=True, scale='signed', experimental=True)
        if 24 in selected:
            norms = np.linalg.norm((g[:, :, 3:]-reference['dlnp_deta'][None, :, 3:])/velocity_scale, axis=-1)
            add(24, 'delta_gradv_x_y_df', [bins['x_y'].statistic(v, 'rms') for v in norms], 'x_y',
                'RMS velocity score minus saved combined score', 'delta_gradv', members=True, scale='log', experimental=True)
    return fields


def relative_gradient_scatter(lnp, dlnp):
    r"""sqrt(sum_k Var_j(g_jk)) / |mean_j g_j|, g_j = p_j grad ln p_j.

    The j axis indexes flows at the SAME saved phase-space point. Subtracting
    mean(g) does not change this std. A common per-point rescaling of p avoids
    under/overflow and cancels in the ratio. Zero/cancelled mean vectors are blank.
    """
    lp, scores = np.asarray(lnp, float), np.asarray(dlnp, float)
    if len(lp) < 2:
        raise ValueError('Relative gradient scatter requires at least two flows')
    p_scaled = np.exp(lp - np.max(lp, axis=0, keepdims=True))
    g = p_scaled[:, :, None]*scores
    mean_norm = np.linalg.norm(np.mean(g, axis=0), axis=1)
    amplitude = np.sqrt(np.mean(np.sum(g*g, axis=2), axis=0))
    spread = np.sqrt(np.sum(np.var(g, axis=0, ddof=1), axis=1))
    out = np.full(len(mean_norm), np.nan)
    np.divide(spread, mean_norm, out=out, where=mean_norm > 1e-8*amplitude)
    return out


def plot_label_coverage(eta, theta, names, catalogue_path, output, origin, r_out,
                        valid_points, cell_size, min_count, physical_units):
    """Count catalogue and saved gradient rows in shared R-z cells and label tertiles."""
    from deeppot import utils

    if theta.shape != (len(eta), len(names)) or len(set(names)) != len(names):
        raise ValueError('Saved gradient labels must have unique names and align with eta')
    if not np.isfinite(cell_size) or cell_size <= 0 or min_count < 1:
        raise ValueError('Label coverage requires a positive cell size and min_count >= 1')
    with h5py.File(catalogue_path) as f:
        available = utils.theta_names_in(f)
        common = [name for name in names if name in available]
        skipped = {name: 'Label absent from catalogue' for name in names if name not in available}
        if not common:
            return [], skipped
        q = f['eta'][:, :3]
        labels = utils.read_theta(f, common)
    if len(labels) != len(q):
        raise ValueError('Catalogue labels must align with eta')
    inside = valid_points(q)
    labels = labels[inside]

    def coordinates(positions):
        x, y, z = (positions[:, :3] - origin).T
        return np.hypot(x, y), z

    def edges(lo, hi):
        return cell_size * np.arange(np.floor(lo / cell_size), np.ceil(hi / cell_size) + 1)

    r_sun = np.hypot(*origin[:2])
    r_edges = edges(max(0., r_sun - r_out), r_sun + r_out)
    z_edges = edges(-origin[2] - r_out, -origin[2] + r_out)
    r_data, z_data = coordinates(q[inside])
    r_df, z_df = coordinates(eta)

    records = []
    for name, values in zip(common, labels.T):
        finite = np.isfinite(values)
        if not finite.any():
            skipped[name] = 'No finite catalogue labels in the selected volume'
            continue
        lo, hi = np.quantile(values[finite], [1/3, 2/3])
        if lo == hi:
            skipped[name] = 'Catalogue tertile boundaries coincide'
            continue
        sample_values = theta[:, names.index(name)]
        good = np.isfinite(sample_values)
        bins = [[-np.inf, lo, hi, np.inf], z_edges, r_edges]
        data_counts = np.histogramdd((values[finite], z_data[finite], r_data[finite]), bins=bins)[0]
        df_counts = np.histogramdd((sample_values[good], z_df[good], r_df[good]), bins=bins)[0]
        vmax = max(data_counts.max(), df_counts.max(), 2 * min_count)
        norm = LogNorm(vmin=min_count, vmax=vmax)

        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6), sharex=True, sharey=True, layout='constrained')
        from deeppot.projections import LABEL_FAMILIES
        family = LABEL_FAMILIES.get(name.lower(), dict(text=name, unit=''))
        label, unit = family['text'], f" {family['unit']}" if family['unit'] else ''
        low, high = f'{lo:.3g}{unit}', f'{hi:.3g}{unit}'
        for ax, title in zip(axes[0], (f'{label} < {low}', f'{low} ≤ {label} < {high}', f'{label} ≥ {high}')):
            ax.set_title(title)
        for axs, counts, row_name in zip(axes, (data_counts, df_counts), ('Catalogue stars', 'Saved gradient rows')):
            axs[0].set_ylabel(row_name)
            for ax, band in zip(axs, counts):
                mesh = ax.pcolormesh(r_edges, z_edges, np.ma.masked_less(band, min_count), norm=norm)
                ax.set_aspect('equal')
        units = 'kpc' if physical_units else 'model units'
        fig.supxlabel(f'Galactocentric R [{units}]')
        fig.supylabel(f'Galactocentric z [{units}]')
        fig.colorbar(mesh, ax=axes, label='Rows per cell', fraction=.04, pad=.02)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f'{quote(name, safe="")}.png'
        fig.savefig(path, dpi=160)
        plt.close(fig)
        records.append(dict(name=name, file=str(path.relative_to(output.parent)),
            tertile_edges=[float(lo), float(hi)], cell_size=cell_size, min_count=min_count,
            limits=[min_count, float(vmax)], catalogue_counts=data_counts.sum(axis=(1, 2)).astype(int).tolist(),
            gradient_counts=df_counts.sum(axis=(1, 2)).astype(int).tolist()))
    return records, skipped


def plot_saved_basic(eta, lnp, gradients, reference, output, physical_units=True,
                     samples_path=None, catalogue_path=None, settings=None,
                     origin=None, velocity_origin=(0., 0., 0.),
                     valid_points=None, gradients_path=None, fraction_uniform=0.):
    """Use the original DF comparison plotters whenever their saved inputs exist.

    `auto` means use existing files only, never load/evaluate a model or sample a
    flow. Explicit True is strict; False disables a family. The catalogue is allowed
    here for the original sample comparisons; the DF cuboid catalogue reference
    remains only the raw x-y count map.
    A uniform-position component needs joint draws: the `projections_*` suites make them.
    """
    from deeppot import utils
    settings = settings or {}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if origin is None:
        origin = (8.277, 0., -utils.DEFAULT_Z_SUN if physical_units else 0.)
    skipped, used = {}, []
    available = samples_path and catalogue_path and Path(samples_path).is_file() and Path(catalogue_path).is_file()
    mode = settings.get('sample_comparisons', 'auto')
    if fraction_uniform > 0 and mode is not False:
        skipped['sample_comparisons'] = ('Potential samples include uniform-position draws. '
                                         'The projections_* suites compare a dedicated joint draw.')
        mode = False
    if mode is not False and samples_path and Path(samples_path).is_file():
        with h5py.File(samples_path) as f:
            stacked = 'population_rows' in f.attrs
        if stacked:
            skipped['sample_comparisons'] = ('Potential samples stack populations (deeppot.populations), each with its '
                                             'own number of rows, not in proportion to its stars. Each population run '
                                             'compares its own sample; the projections_* suites compare a draw in '
                                             'proportion to the stars.')
            mode = False
    if mode is True and not available:
        raise FileNotFoundError('DF sample comparisons need saved df_samples and training data')
    if mode is not False and available:
        from deeppot import flow_benchmarking as legacy
        with h5py.File(samples_path) as f:
            sample = f['eta'][:]
        with h5py.File(catalogue_path) as f:
            train = f['eta'][:]
            weights = f['weights'][:] if 'weights' in f else None
        def compare(sample, train, weights, directory):
            directory.mkdir(parents=True, exist_ok=True)
            coords_sample = utils.plot_coords(sample, cylindrical_origin=origin, cylindrical_vel_origin=velocity_origin)
            coords_train = utils.plot_coords(train, cylindrical_origin=origin, cylindrical_vel_origin=velocity_origin)
            legacy.do_plots(coords_sample, coords_train, weights, directory, is_gaia=physical_units)
        sample_ok = np.isfinite(sample).all(axis=1)
        train_ok = np.isfinite(train).all(axis=1)
        if valid_points is not None:
            sample_ok &= valid_points(sample)
            train_ok &= valid_points(train)
        print(f'Matched spatial selection: DF {sample_ok.sum()}/{len(sample)}, catalogue {train_ok.sum()}/{len(train)}', flush=True)
        compare(sample[sample_ok], train[train_ok], None if weights is None else weights[train_ok], output)
        # Absence of a provenance flag is not evidence of an uncut sample. Never
        # label a truncated saved sample 'uncut', even when no new mask is applied.
        uncut = False
        if gradients_path is not None:
            with h5py.File(gradients_path) as f:
                cut = f.attrs.get('spatial_cut_applied', f['eta'].attrs.get('spatial_cut_applied'))
                if cut is not None and not bool(cut):
                    raw = f['eta'][:]
                    uncut = True
            used.append(str(gradients_path))
        if uncut and settings.get('uncut_comparisons', 'auto') is not False:
            compare(raw[np.isfinite(raw).all(axis=1)], train[np.isfinite(train).all(axis=1)],
                None if weights is None else weights[np.isfinite(train).all(axis=1)], output/'uncut_comparison')
        elif settings.get('uncut_comparisons', 'auto') is not False:
            skipped['uncut_comparison'] = 'Raw gradient samples are spatially cut or lack proof of uncut provenance'
        used += [str(samples_path), str(catalogue_path)]
    elif mode is not False:
        skipped['sample_comparisons'] = 'Saved df_samples or training data is absent'
    mode = settings.get('gradient_comparison', 'auto')
    if mode is not False and len(lnp) > 1:
        data = [{'lnp': p, 'dlnp_deta': g} for p, g in zip(lnp, gradients)]
        plot_df_gradients_comparison(data, block_size=1, mode='reference',
                                    df_data_reference=reference, fig_dir=output, key='lnp')
    elif mode is not False:
        skipped['gradient_comparison'] = 'At least two saved flow members are needed'
    return skipped, used


def load_flow_samples(filename):
    with h5py.File(filename, 'r') as f:
        data = {key: f[key][:] for key in f.keys()}
    return data


def get_bins(data, n_bins=50):
    min_val, max_val = np.nanpercentile(data, [10, 90])
    return np.linspace(min_val, max_val, n_bins)


def std(x, axis=None):
    # return percentile based std
    return 0.5 * (np.nanpercentile(x, 84, axis=axis) - np.nanpercentile(x, 16, axis=axis))


def _block_average_df_data(df_datas, block_size, key='lnf'):
    """
    Average consecutive blocks of flow data.

    Args:
        df_datas: List of dictionaries containing `key` and `d<key>_deta` arrays
        block_size: Number of consecutive flows to average
        key: 'lnf' (the full DF) or 'lnp' (the conditional p(v|x) of a conditional flow)

    Returns:
        List of block-averaged dictionaries, under the keys 'lnf' and 'dlnf_deta' whichever
        `key` was read
    """
    df_datas_reduced = []
    for i in range(0, len(df_datas), block_size):
        # For lnf, average in linear space: log(mean(exp(lnf)))
        lnf_stack = np.stack([x[key] for x in df_datas[i:i + block_size]], axis=1)
        lnf_avg = np.log(np.mean(np.exp(lnf_stack), axis=1))
        # For dlnf_deta (= df_deta / f), average directly (not a log quantity)
        dlnf_deta_avg = np.mean(np.stack([x[f'd{key}_deta'] for x in df_datas[i:i + block_size]], axis=2), axis=2)
        df_datas_reduced.append({
            'lnf': lnf_avg,
            'dlnf_deta': dlnf_deta_avg,
        })
    return df_datas_reduced


def _compute_deltas(df_datas_reduced, mode='cyclic', df_data_reference=None):
    """
    Compute differences between flow data.

    Args:
        df_datas_reduced: Block-averaged flow data (with 'lnf' and 'dlnf_deta')
        mode: 'cyclic' for consecutive comparisons, 'reference' for reference-based
        df_data_reference: Reference data (required for 'reference' mode)

    Returns:
        List of delta dictionaries with relative differences
    """
    delta_f = []
    for i in range(len(df_datas_reduced)):
        x = df_datas_reduced[i]

        if mode == 'cyclic':
            i_n = (i + 1) % len(df_datas_reduced)
            x_ref = df_datas_reduced[i_n]
            delta_f.append({
                'lnf': x_ref['lnf'] - x['lnf'],
                'ln_dlnf_deta': np.log(np.abs(x_ref['dlnf_deta'])) - np.log(np.abs(x['dlnf_deta'])),
            })
        else:  # reference mode
            delta_f.append({
                'lnf': df_data_reference['lnf'] - x['lnf'],
                'ln_dlnf_deta': np.log(np.abs(x['dlnf_deta'])) - np.log(np.abs(df_data_reference['dlnf_deta'])),
            })
    return delta_f


def _plot_gradient_histograms(delta_f, df_datas_reduced, block_size, mode, fig_dir, fig_fmt, key='lnf'):
    """
    Create and save histogram plots of gradient differences.

    Args:
        delta_f: List of delta dictionaries
        df_datas_reduced: Block-averaged data (for loop count)
        block_size: Block size used for averaging
        mode: 'cyclic' or 'reference'
        fig_dir: Output directory
        fig_fmt: Tuple of output formats
        key: 'lnf' or 'lnp', for the axis labels
    """
    sym = key[2:]
    fig = plt.figure(figsize=(9, 9), layout='compressed')
    gs = GridSpec(3, 3, figure=fig)

    ax_top = fig.add_subplot(gs[0, :])
    axs = [ax_top] + [fig.add_subplot(gs[r, c]) for r in range(1, 3) for c in range(3)]

    # Plot for lnf
    delta_lnf = np.stack([x['lnf'] for x in delta_f], axis=-1)
    std_lnf = std(delta_lnf, axis=0)
    ax = axs[0]
    for i in range(delta_lnf.shape[1]):
        ax.hist(delta_lnf[:,i], bins=get_bins(delta_lnf.flatten()), histtype='step', density=True)
    ax.set_title(f'Mean Standard Deviation = {std_lnf.mean():.3f}')
    ax.set_xlabel(rf'$\Delta \ln {sym}$')

    # Plot for each dimension of ln_dlnf_deta
    labels = ['x', 'y', 'z', 'v_x', 'v_y', 'v_z']
    for j in range(6):
        ln_dlnf_deta_dim = np.stack([x['ln_dlnf_deta'][:,j] for x in delta_f], axis=1)
        std_ln_dlnf_deta_dim = std(ln_dlnf_deta_dim, axis=0)
        ax = axs[1 + j]
        for i in range(len(df_datas_reduced)):
            ax.hist(ln_dlnf_deta_dim[:,i], bins=get_bins(ln_dlnf_deta_dim.flatten()), histtype='step', density=True)
        ax.set_title(f'Mean Std Dev = {std_ln_dlnf_deta_dim.mean():.3f}')
        ax.set_xlabel(rf'$\Delta \ln |\partial \ln {sym} / \partial {labels[j]}|$')

    for ax in axs:
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax.grid(which='both', alpha=0.2)

    if mode == 'cyclic':
        plt.suptitle(f'Cyclic differences of gradients (averaged over k={block_size} flows)')
        fname_prefix = f'k={block_size}_cyclic'
    else:
        plt.suptitle(f'Difference between block-averaged gradients (averaged over k={block_size} flows) and reference flow')
        fname_prefix = f'k={block_size}_reference'

    if fig_dir is not None:
        for fmt in fig_fmt:
            fname = fig_dir / f'{fname_prefix}_df_gradients_comparison.{fmt}'
            fig.savefig(fname, dpi=200, bbox_inches='tight')
        plt.close(fig)


def plot_df_gradients_comparison(df_datas, block_size, fig_dir, fig_fmt=('png',),
                                 mode='reference', df_data_reference=None, key='lnf'):
    """
    Generates and saves a plot comparing gradients of the distribution function.

    Args:
        df_datas: List of dictionaries, each containing 'eta', `key` and `d<key>_deta` arrays
        block_size: Number of consecutive flows to average before computing differences
        fig_dir: Directory to save the output plot
        fig_fmt: Tuple of output formats (e.g., ('png',))
        mode: 'cyclic' for consecutive comparisons, 'reference' for reference-based
        df_data_reference: Reference data (required for 'reference' mode)
        key: 'lnf' (the full DF, the default) or 'lnp' (p(v|x): what a conditional flow's
            gradient files hold; their 'lnf' exists only in the FULL files)
    """
    if mode == 'reference' and df_data_reference is None:
        raise ValueError("df_data_reference is required when mode='reference'")

    df_datas_reduced = _block_average_df_data(df_datas, block_size, key)
    if df_data_reference is not None:
        df_data_reference = _block_average_df_data([df_data_reference], 1, key)[0]
    delta_f = _compute_deltas(df_datas_reduced, mode, df_data_reference)
    _plot_gradient_histograms(delta_f, df_datas_reduced, block_size, mode, fig_dir, fig_fmt, key)
