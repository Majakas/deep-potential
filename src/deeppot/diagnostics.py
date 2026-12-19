"""Named diagnostic suites from a run directory.

DF plots use saved, row-aligned HDF5 values only. The potential stage loads potential
checkpoints lazily. A stage writes ONE tree, `<output_dir>/<stage>/` with `<stage>` = `df` or `potential`:

    metadata.json          one compact manifest per stage: inputs, limits, files, what was skipped
    ensemble/<suite>/      the figures of the ensemble: basic, cuboids, label_coverage (df), projections_<n> (df),
                           clearpotential_projections, mw2022_comparison, tomography, feh / absmag / pop (potential)
    members/Phi_<i>/       one potential's own figures; only with `plots.member_plots` (default off)

The products of a stage (its `metadata.json`, the folder of each suite, the member folders asked for) must be fresh:
rerender into a new root instead of mixing old scatter images with a newly selected single member. A stage
directory may hold other things, such as the per-flow folders `fit_all --basic-flow-benchmarking-dir` writes into
`members/flow_<i>/`. Large scientific caches are opt-in.

The projection figures (suites `projections_spatial`, `projections_6d`, `projections_feh`, `projections_absmag`,
`projections_pop`; df stage, into
`ensemble/projections_<n>/<family>/`, <n> the draw's size as in `sample_label`, `data` without a draw) compare
the catalogue with the flow ensemble's own draw, `outputs/{source}/data/df_plot_samples*.h5` (rule `sample_for_plots`; `plots.paths.plot_samples` replaces it). Their settings are
`plots.projections`: `n_samples` (1048576) and `seed` (1) of the draw, `sources` (`[bestfit]`, or `all`: each source
needs a draw of its own), `data_split` (`train`, the rows after `df.validation_frac`, or `all`), `theta_names` (default
the catalogue's), `solar` (`z_sun`, `v_sun`, `v_c`), and what `projections.draw_figures` reads (`figures`,
`zoom_radius`, `zoom_flow`, `spread`, `linear_zoom`). Without the draw the figures show the catalogue alone.
Set `plots.z_sun` to the height of the observer above the plane. This is shared by the diagnostic suites and
defaults to 0.0208 kpc for physical data. Survey cuts still act on the original heliocentric coordinates.

`--em-projections` reads each chain's saved iteration draws (`plots.em_projections`) and writes GIFs under
`df/ensemble/em_projections_iter<first>-<last>/`, named for the iterations on disk. It can run independently of the ensemble figures and gradient files.
For an EM with `mstep.keep_weights` the catalogue is weighted to the population before the parallax edge, as the flow is (`em_parent_rows`).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import matplotlib
matplotlib.use('Agg')
import numpy as np
import yaml

from deeppot import utils, plotting
from deeppot.projections import gaia_preset_radius, is_gaia_preset


# The projection figures (deeppot.projections), one suite per family; each is a folder of the df stage's
# `ensemble/projections_<n>/`. They compare the catalogue with the dedicated draw `plot_samples`, not the master sample.
PROJECTION_SUITES = dict(projections_spatial='spatial', projections_6d='6d', projections_feh='feh',
                         projections_absmag='absmag', projections_pop='pop')
# The potential stage's animations of n(x | label) across a conditioning label (`tracer_density_feh`), one suite
# per label family of `projections.LABEL_FAMILIES`. Each is drawn on its own for an ensemble conditioned on it.
LABEL_SUITES = ('feh', 'absmag', 'pop')
SUITES = ('basic_plots', 'cuboids', 'label_coverage', 'gaia_4kpc', 'clearpotential_projections',
          'mw2022_comparison', 'tomography', *LABEL_SUITES, *PROJECTION_SUITES)
FOLDERS = dict(basic_plots='basic')      # the folder in `<stage>/ensemble/` of a suite, where it is not the suite's name


def conditions_on(theta_names, key):
    """Whether θ columns `theta_names` hold the label `key`: its column, or for a categorical label its one-hot
    columns (`utils.category_columns`)."""
    from deeppot.projections import LABEL_FAMILIES
    return key in theta_names or bool(LABEL_FAMILIES[key].get('categorical')
                                      and utils.category_columns(theta_names, key))


def suite_folder(output, suite):
    return Path(output)/'ensemble'/FOLDERS.get(suite, suite)


def source_paths(config, source='bestfit'):
    """Shared path resolution for the CLI and workflow, with independent ensemble sizes.

    `plots.paths` may replace any returned entry (samples, individuals, potentials, ...),
    so the suites can read an ensemble that was not laid out by the workflow.
    """
    kind = source.rsplit('_', 1)[0] if source != 'bestfit' else 'bestfit'
    if kind not in ('bestfit', 'bootstrap', 'resample', 'realization', 'x0v0'):
        raise ValueError(f'Unknown source {source!r}')
    flow_source = 'bestfit' if kind == 'x0v0' else source
    nf = int(config.get(f'n_flows_per_{kind}', config['n_flows']))
    npot = 1 if kind == 'x0v0' else int(config.get(f'n_potentials_per_{kind}', config['n_potentials']))
    if kind == 'x0v0':
        nf = int(config['n_flows'])
    suffix = '_' + config['suffix'] if config.get('suffix') else ''
    if kind in ('bestfit', 'x0v0'):
        data = config['input_data']
    else:
        subdir = config.get(f'{kind}_subdir', kind)
        data = f"{config['input_dir']}/{subdir}/{config['input_basename']}_{source}.h5"
    paths = dict(input_data=data, n_flows=nf, n_potentials=npot,
                # `gradients_file`: a parent run's combined gradients, which this run fits Phi on (workflow common.smk).
                combined=config.get('plots', {}).get('gradient_file', config.get('gradients_file') or f'outputs/{flow_source}/data/df_gradients{suffix}_n{nf}.h5').format(source=flow_source),
                # A fixed `samples_file` replaces the master sample (workflow common.smk): no df_samples file is drawn.
                samples=config.get('samples_file') or f'outputs/{flow_source}/data/df_samples{suffix}_n{nf}.h5',
                plot_samples=f'outputs/{flow_source}/data/df_plot_samples{suffix}_n{nf}.h5',
                individuals=[f'outputs/{flow_source}/data/df_gradients_individual{suffix}/df_gradients{i}.h5' for i in range(nf)],
                potentials=[f'outputs/{source}/models/Phi{suffix}_n{nf}/Phi_{i}' for i in range(npot)],
                options=f'outputs/{source}/options.json' if kind == 'x0v0' else config.get('params_file', f'options{suffix}.json'))
    overrides = config.get('plots', {}).get('paths', {})
    if set(overrides)-set(paths):
        raise ValueError(f'Unknown plots.paths keys: {set(overrides)-set(paths)}')
    paths.update(overrides)
    for key, count in (('individuals', 'n_flows'), ('potentials', 'n_potentials')):
        if len(paths[key]) != paths[count]:
            raise ValueError(f'plots.paths.{key} lists {len(paths[key])} entries for {count} = {paths[count]}')
    return paths


def wants_projections(config, source):
    """Whether the `projections_*` suites run for `source`: they are among the configured suites and the source is
    one of `plots.projections.sources` (default only `bestfit`, or `all`). Each source needs its own 1M-row
    draw of its flows (the `sample_for_plots` rule), 18 minutes of GPU, so a run with many bootstrap or
    resample members does not draw them for all by accident."""
    plots = config.get('plots', {})
    if not any(name in PROJECTION_SUITES for name in plots.get('suites', [])):
        return False
    sources = plots.get('projections', {}).get('sources', ['bestfit'])
    return sources == 'all' or source in sources


def select_members(value, count):
    if value is None or value == 'all':
        result = list(range(count))
    elif isinstance(value, str):
        result = [int(x) for x in value.split(',')]
    else:
        result = list(value)
    if not result or len(set(result)) != len(result) or any(not 0 <= i < count for i in result):
        raise ValueError(f'Members must be unique indices in [0, {count}); received {value!r}')
    return result


def load_saved_gradients(combined, individual_paths=(), max_samples=None, need_gradients=True):
    """Check ALL eta rows in chunks, then load an optional deterministic common subset."""
    with ExitStack() as stack:
        ref = stack.enter_context(h5py.File(combined, 'r'))
        files = [stack.enter_context(h5py.File(p, 'r')) for p in individual_paths]
        n = len(ref['eta'])
        if n == 0:
            raise ValueError('The gradient file is empty')
        rows = np.arange(n) if max_samples is None else np.unique(np.linspace(0, n-1, min(n, max_samples), dtype=int))
        for f in files:
            utils.check_aligned_h5_rows(ref, f, ("eta",))
        def read(f, key):
            # Contiguous reads avoid HDF5's expensive large fancy-index selections.
            if len(rows) == n:
                return f[key][:]
            chunks = []
            for start in range(0, n, 131072):
                selected = rows[(rows >= start) & (rows < start+131072)]-start
                if len(selected):
                    chunks.append(f[key][start:start+131072][selected])
            return np.concatenate(chunks)
        data = {'eta': read(ref, 'eta')}
        if need_gradients:
            for key in ('lnp', 'dlnp_deta', 'dlnf_deta', 'theta', 'force', 'lnn_obs', 'nobs', 'dlnn_obs_dq'):
                if key in ref:
                    data[key] = read(ref, key)
        lp = np.asarray([read(f, 'lnp') for f in files]) if files and need_gradients else None
        grads = np.asarray([read(f, 'dlnp_deta') for f in files]) if files and need_gradients else None
    valid = np.all(np.isfinite(data['eta']), axis=1)
    if need_gradients:
        for key in ('lnp', 'dlnp_deta', 'dlnf_deta'):
            if key in data:
                valid &= utils.finite_rows(data[key])
        if lp is not None:
            valid &= np.all(np.isfinite(lp), axis=0) & np.all(np.isfinite(grads), axis=(0, 2))
    info = dict(total_rows=n, selected_rows=len(rows), nonfinite_rows=int((~valid).sum()),
                alignment_checked_all_rows=bool(individual_paths))
    return ({k: v[valid] for k, v in data.items()}, lp[:, valid] if lp is not None else None,
            grads[:, valid] if grads is not None else None, rows[valid], info)


def validity(mask, attrs):
    """Load a distance mask once; all suites share its radial/spatial support."""
    if mask:
        max_distance, nside = utils.load_mask(mask)
        r_in = utils.mask_min_distance(mask)
        from astropy_healpix import HEALPix
        hp = HEALPix(nside=nside, order='nested')
    def valid(q):
        q = np.asarray(q)[:, :3]
        r = np.linalg.norm(q, axis=1)
        ok = np.all(np.isfinite(q), axis=1) & (r >= attrs.get('r_in', 0.)) & (r < attrs['r_out'])
        if mask:
            l = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
            b = np.degrees(np.arcsin(np.clip(np.divide(q[:, 2], r, out=np.zeros_like(r), where=r > 0), -1, 1)))
            ok &= utils.get_mask(l, b, r, max_distance, hp)[0] & (r > r_in)
        return ok
    return valid


def projection_samples(paths, options, settings, valid, physical, r0, families, max_rows=None):
    """(data, flow, record, inputs) for `projections.draw_figures`: the catalogue stars and the saved plot draw.

    Data: the catalogue's training split (the rows after the first `df.validation_frac`, as the flow
    benchmark's data column; `data_split: all` keeps every row), finite and inside the run's volume and
    mask, with the catalogue's weights, its θ (`theta_names`, default every θ column of the file: the figures
    use [Fe/H], the flows need not be conditioned on it) and astrometry when the file has them. Flow: the rows of
    `paths['plot_samples']`, selected by the same `valid`, each knowing which flow drew it. The draw is read,
    never made here. `max_rows` takes an even stride of both (preview).
    """
    from deeppot import projections as P
    split = settings.get('data_split', 'train')
    if split not in ('train', 'all'):
        raise ValueError(f"plots.projections.data_split must be train or all, not {split!r}")
    solar = {'z_sun': utils.DEFAULT_Z_SUN if physical else 0., **settings.get('solar', {})}
    solar = P.Solar(**{**solar, **({'v_sun': tuple(solar['v_sun'])} if 'v_sun' in solar else {})})
    draw = Path(paths['plot_samples'])
    flow_theta_names = utils.theta_names_in(draw) if draw.is_file() else []
    theta_names = list(settings.get('theta_names', utils.theta_names_in(paths['input_data'])))
    with h5py.File(paths['input_data']) as f:
        if split == 'train' and 'eta_train' in f:
            raise ValueError('This catalogue has its own train/validation split; set plots.projections.data_split: all')
        n_file = len(f['eta'])
        n_val = int(n_file * options.get('df', {}).get('validation_frac', 0.25)) if split == 'train' else 0
        eta = f['eta'][n_val:].astype('f4')
        weights = f['weights'][n_val:].astype('f4') if 'weights' in f else None
        theta = utils.read_theta(f, theta_names)[n_val:] if theta_names else None
        astrom = errors = None
        if 'spatial' in families or '6d' in families:
            if 'astrom' in f and 'astrom_errors' in f:
                astrom, errors = f['astrom'][n_val:], f['astrom_errors'][n_val:]
    keep = utils.finite_rows(eta) & valid(eta)
    stride = 1 if max_rows is None else max(1, int(np.ceil(keep.sum() / max_rows)))
    rows = np.flatnonzero(keep)[::stride]
    data = P.ProjectionSample(
        eta[rows], None if weights is None else weights[rows], theta=None if theta is None else theta[rows],
        theta_names=theta_names, astrom=None if astrom is None else astrom[rows],
        astrom_errors=None if errors is None else errors[rows], r0=r0, physical=physical, solar=solar)
    record = dict(data=dict(file=str(paths['input_data']), split=split, rows_in_file=n_file, validation_rows_dropped=n_val,
                            stars_shown=data.n, stride=stride, theta_names=theta_names))
    flow, inputs = None, []
    if draw.is_file():
        with h5py.File(draw) as f:
            if 'n_uniform' not in f.attrs or 'member_counts' not in f.attrs:
                raise ValueError(f'{draw} is not a plot draw: it lacks the n_uniform and member_counts attributes of '
                                 'flow_sampling --n-samples (the master sample does not mark its rows)')
            if int(f.attrs['n_uniform']) != 0:
                raise ValueError(f'{draw} has {int(f.attrs["n_uniform"])} uniform-position rows, which are not '
                                 'proportional to the DF; draw the plot sample with a uniform fraction of 0')
            counts = [int(c) for c in f.attrs['member_counts']]
            eta_flow = f['eta'][:].astype('f4')
            theta_flow = f['theta'][:].astype('f4') if 'theta' in f else None
        if sum(counts) != len(eta_flow):
            raise ValueError(f'{draw}: member_counts sum to {sum(counts)} for {len(eta_flow)} rows')
        member = P.member_of_rows(counts)
        ok = np.flatnonzero(utils.finite_rows(eta_flow) & valid(eta_flow))
        stride_flow = 1 if max_rows is None else max(1, int(np.ceil(len(ok) / max_rows)))
        ok = ok[::stride_flow]
        flow = P.ProjectionSample(eta_flow[ok], theta=None if theta_flow is None else theta_flow[ok],
                                  theta_names=flow_theta_names, member=member[ok], r0=r0, physical=physical, solar=solar)
        record['flow'] = dict(file=str(draw), rows_in_file=len(eta_flow), rows_shown=flow.n, stride=stride_flow,
                              member_counts=counts, theta_names=flow_theta_names)
        inputs.append(str(draw))
    return data, flow, record, inputs


def sample_label(n):
    """A size for a folder name, to two significant figures: 1048576 -> '1M', 262144 -> '260k', 600 -> '600'."""
    for scale, suffix in ((1e6, 'M'), (1e3, 'k')):
        if n >= scale:
            return f"{float(f'{n / scale:.2g}'):g}{suffix}"
    return str(int(n))


def projection_folder(paths, output):
    """Where the projection figures of a stage go: `output/ensemble/projections_<n>`, <n> the number of rows of the
    plot draw (`sample_label`), or `projections_data` while the draw is absent and the figures show the catalogue."""
    draw = Path(paths['plot_samples'])
    if not draw.is_file():
        return Path(output)/'ensemble'/'projections_data'
    with h5py.File(draw) as f:
        return Path(output)/'ensemble'/f'projections_{sample_label(len(f["eta"]))}'


def plot_projections(paths, options, settings, valid, physical, r0, preset, suites, output, max_rows=None):
    """The projection figures of the `projections_*` suites in `suites`, into `<output>/<family>/`, `output` being
    `projection_folder`. Returns (record, inputs); `skipped` entries say what was left out and why."""
    from deeppot import projections as P
    settings = dict(settings)
    families = [PROJECTION_SUITES[s] for s in PROJECTION_SUITES if s in suites]
    data, flow, record, inputs = projection_samples(paths, options, settings, valid, physical, r0, families, max_rows)
    if flow is None:
        record['skipped_flow'] = (f"{paths['plot_samples']} is absent, so the figures show the catalogue alone "
                                  '(the sample_for_plots rule writes it)')
    keys = ('figures', 'zoom_radius', 'zoom_flow', 'spread', 'linear_zoom')
    drawn = P.draw_figures(data, output, preset, dict({k: settings[k] for k in keys if k in settings},
                                                      families=families), flow=flow)
    record['figures'] = drawn
    record['folder'] = str(output)
    return record, inputs


def projection_geometry(settings, options, physical):
    frame = options.get('Phi', {}).get('frameshift_opts', {})
    paper = settings.get('clearpotential_projections', {})
    projection_settings = dict(settings.get('projections', {}))
    solar = dict(projection_settings.get('solar', {}))
    default_height = utils.DEFAULT_Z_SUN if physical else 0.
    comparison_height = settings.get('mw2022_comparison', {}).get('reference_z_sun', default_height)
    paper_height = paper.get('z_sun', paper.get('reference_z_sun', comparison_height))
    default_height = solar.get('z_sun', paper_height)
    origin = settings.get('cylindrical_origin', (
        frame.get('r0', options.get('df', {}).get('benchmarking_r0', 8.277)), 0., -float(default_height)))
    z_sun = float(settings.get('z_sun', -origin[2]))
    projection_settings['solar'] = {**solar, 'z_sun': z_sun}
    return (origin[0], origin[1], -z_sun), projection_settings


def write_em_projections(catalogue, draws, footprints, output, r0, solar, provenance, rows=None, weighting=None):
    """Draw per-chain EM comparisons from catalogue rows and saved joint draws.

    `draws` maps chain names to iteration-indexed arrays. A footprint gives the display radius,
    the optional row selector, and its label. Each footprint uses the same selector for both sides.
    `rows`, optional, are the catalogue rows to bin instead of all of them, repeats included:
    `gaia_dataset.parent_rows` for a keep-weighted EM, described by `weighting`.
    """
    from dataclasses import asdict
    from deeppot import projections as P

    if output.exists():
        raise FileExistsError(f'{output} already exists; choose a fresh --output-dir')
    output.parent.mkdir(parents=True, exist_ok=True)
    record = dict(provenance, catalogue=str(catalogue), catalogue_weights=weighting or 'unit', r0=r0, solar=asdict(solar),
                  footprints={}, frame_ms=1000, last_frame_ms=3000)
    with TemporaryDirectory(dir=output.parent) as scratch, h5py.File(catalogue) as f:
        rendered = Path(scratch) / output.name
        for name, (radius, valid, label) in footprints.items():
            print(f'EM projections: {label}', flush=True)
            limits = P.em_limits(r0, solar.z_sun, radius)
            eta = f['eta'] if rows is None else f['eta'][:][rows]
            chunk_size = 262144
            data = P.em_projection_counts((eta[i:i+chunk_size] for i in range(0, len(eta), chunk_size)),
                                          limits, valid, r0, solar)
            chains = {chain: {k: P.em_projection_counts((value,), limits, valid, r0, solar)
                              for k, value in iterations.items()} for chain, iterations in draws.items()}
            scale = P.render_em_projections(data, chains, limits, rendered / name, label)
            record['footprints'][name] = dict(display_limits=limits, count_scale=scale, n_catalogue=data[0],
                rows={chain: {k: stats[0] for k, stats in iterations.items()} for chain, iterations in chains.items()})
        utils.write_metadata(record, rendered / 'metadata.json')
        if output.exists():
            raise FileExistsError(f'{output} already exists; choose a fresh --output-dir')
        rendered.rename(output)
    print(f'DONE EM projections: {output}', flush=True)


def plot_em_projections(config, options, args, paths):
    from deeppot import projections as P

    settings = config.get('plots', {})
    em = settings.get('em_projections')
    if not em or not em.get('chains'):
        raise ValueError('Set plots.em_projections.chains to the named EM run directories')
    if not config.get('gaia_units', False):
        raise ValueError('EM projection figures require physical kpc / 100 km/s input units')
    first, last = em['iterations']
    if first < 0 or last <= first:
        raise ValueError('plots.em_projections.iterations must give a nonnegative range of at least two iterations')
    # A running EM has written only its first iterations: draw those on disk, so the same
    # config serves every look at its progress.
    samples = {name: {k: str(path) for k in range(first, last + 1)
                      if (path := Path(chain) / 'chains' / 'full' / f'iter_{k:03d}' / 'samples.npy').is_file()}
               for name, chain in em['chains'].items()}
    for name, paths_by_iter in samples.items():
        if len(paths_by_iter) < 2:
            raise FileNotFoundError(f'EM chain {name} has {len(paths_by_iter)} iteration(s) of draws in '
                                    f'{first}-{last}; an animation needs two')
    draws = {chain: {k: np.load(path, mmap_mode='r') for k, path in paths_by_iter.items()}
             for chain, paths_by_iter in samples.items()}
    with h5py.File(paths['input_data']) as f:
        attrs = dict(f['eta'].attrs)
    # The catalogue the draws are compared with: by default the fitted one. On a mock,
    # `reference` may name the same stars at their true coordinates (x0), which is what EM
    # is trying to recover; the survey radius and mask still come from the fitted catalogue.
    catalogue = em.get('reference', paths['input_data'])
    reference_label = em.get('reference_label')
    r_out = float(attrs['r_out'])
    full_radius = float(em['full_plot_radius'])
    if not np.isfinite(full_radius) or full_radius < r_out:
        raise ValueError('plots.em_projections.full_plot_radius must be finite and at least the survey radius')
    mask = config.get('potential_mask_file', config.get('mask_file'))
    cut_label = f'{r_out:g} kpc survey volume' if mask else f'r < {r_out:g} kpc'
    rows, weighting = em_parent_rows(em, catalogue, paths['input_data'])
    shown = reference_label or ('observed' if weighting else None)
    if shown and weighting:
        shown += ' / ' + weighting['weight'][2:]
    suffix = f' · data: {shown}' if shown else ''
    footprints = {'full': (full_radius, None, 'Full sample' + suffix),
                  f'cut_{r_out:g}kpc': (r_out, validity(mask, attrs), cut_label + suffix)}
    origin, projection_settings = projection_geometry(settings, options, physical=True)
    output_root = (args.output_dir or settings.get('output_dir', 'outputs/{source}/plots')).format(source=args.source)
    # One folder per range of iterations drawn, so a later look at a running EM gets a
    # folder of its own instead of meeting the last one.
    lo = min(min(p) for p in samples.values())
    hi = max(max(p) for p in samples.values())
    output = suite_folder(Path(output_root) / 'df', f'em_projections_iter{lo}-{hi}')
    write_em_projections(catalogue, draws, footprints, output, origin[0], P.Solar(**projection_settings['solar']),
                         dict(draw_files=samples, mask=mask, survey_radius=r_out, reference_label=reference_label),
                         rows=rows, weighting=weighting)


def em_parent_rows(em, catalogue, input_data):
    """For a keep-weighted EM, the catalogue rows weighted to the population its flow models.

    EM with `mstep.keep_weights` weights each draw by min(1/P_keep, cap) from iteration 1 on, so its
    flow models every star, not the kept ones (`gaia_dataset.parent_rows`). The fitted catalogue is
    then weighted by min(1/p_in, cap); a `reference` at true coordinates (x0) by min(1/P_keep, cap),
    with the fitted catalogue's parallax errors, so it must hold the same rows. Returns (None, None)
    for an EM without the weights. Iteration 0 is the unweighted fit to the catalogue, so it falls
    short of a weighted reference beyond ~6 kpc.
    """
    from deeppot.milkyway.gaia_dataset import keep_sigma_plx, parent_rows
    caps = set()
    for chain in em['chains'].values():
        mstep = json.loads((Path(chain) / 'provenance.json').read_text())['config'].get('mstep', {})
        caps.add(float(mstep['keep_weight_cap']) if mstep.get('keep_weights') else None)
    if len(caps) != 1:
        raise ValueError(f'plots.em_projections.chains disagree on mstep.keep_weights: {caps}')
    cap = caps.pop()
    if cap is None:
        return None, None
    with h5py.File(input_data) as f:
        attrs = dict(f.attrs)
        sigma, ids = keep_sigma_plx(f), f['source_id'][:] if 'source_id' in f else None
    with h5py.File(catalogue) as f:
        eta = f['eta'][:]
        if 'reference' in em and (len(eta) != len(sigma) or (
                ids is not None and 'source_id' in f and not np.array_equal(f['source_id'][:], ids))):
            raise ValueError(f'{catalogue} is not row-aligned with {input_data}, so its stars\' parallax errors are unknown')
    rows, summary = parent_rows(eta, attrs, sigma if 'reference' in em else None, cap=cap)
    return rows, summary


def make_geometry(eta, attrs, settings, side, physical, origin, velocity_origin, valid):
    """One grid/bin definition reused by DF, potential, data, median and scatter."""
    r = float(attrs['r_out'])
    slab = settings.get('slab_z', [-r/8, r/8])
    phase = settings.get('phase_z', [-r/4, r/4])
    if slab[0] >= slab[1] or phase[0] >= phase[1]:
        raise ValueError('z limits must increase')
    spacing = float(settings.get('map_spacing', r/80))
    edges = np.linspace(-r, r, max(2, round(2*r/spacing))+1)
    centers = (edges[1:]+edges[:-1])/2
    nz = int(settings.get('slab_z_points', 21))
    zedge = np.linspace(*slab, nz+1)
    z = (zedge[1:]+zedge[:-1])/2
    Y, X, Z = np.meshgrid(centers, centers, z, indexing='ij')
    slab_q = np.stack([X, Y, Z+origin[2]], axis=-1).reshape(-1, 3).astype('f4')
    footprint = valid(slab_q).reshape(X.shape).any(axis=2)
    cells = plotting.cuboid_cells(r, side)
    coords = utils.calc_coords(eta, cylindrical_origin=origin, cylindrical_vel_origin=velocity_origin)
    vel = 100. if physical else 1.
    nphase = int(settings.get('phase_bins', 31))
    from deeppot.potential_benchmarking import DIAGNOSTIC_VELOCITY_LIMS_GAIA
    velocity_limits = settings.get('velocity_limits', {})
    def vedges(key, values):
        lim = velocity_limits.get(key)
        if lim is None and is_gaia_preset(settings.get('limits_preset')):
            lim = DIAGNOSTIC_VELOCITY_LIMS_GAIA[key]
        if lim is None:
            lo, hi = np.percentile(values, [5, 95]); width = max(hi-lo, 1e-6)
            lim = [lo-.2*width, hi+.2*width]
        return np.linspace(*lim, nphase+1)
    ze = np.linspace(*phase, nphase+1)
    vze = vedges('vz', vel*coords['vz'])
    vre = vedges('vR', vel*coords['cylvR'])
    vte = vedges('vphi', -vel*coords['cylvT'])
    profile_z = np.linspace(*phase, int(settings.get('profile_z_points', 81)))
    nxy = max(2, round(side/settings.get('profile_spacing', r/32)))
    offset = ((np.arange(nxy)+.5)/nxy-.5)*side
    xx, yy, zz = np.meshgrid(offset, offset, profile_z, indexing='ij')
    local = np.stack([xx, yy, zz], axis=-1).reshape(nxy*nxy, len(profile_z), 3)
    profile_q = np.asarray([local + [i*side, j*side, origin[2]] for i, j in cells], dtype='f4').reshape(-1, 3)
    geometry = dict(side=side, r_out=r, physical_units=physical, cells=cells, xy_edges=edges,
                    slab_z=slab, phase_z=phase, slab_q=slab_q, slab_shape=X.shape,
                    profile_q=profile_q, profile_shape=(len(cells), nxy*nxy, len(profile_z)),
                    profile_z=profile_z, footprint=footprint, z_vz_edges=(ze, vze),
                    vR_vphi_edges=(vre, vte), cylindrical_origin=origin, velocity_origin=velocity_origin)
    return geometry, sample_bins(eta, geometry, settings.get('min_count', 5))


def sample_bins(eta, geometry, min_count=1):
    r, side = geometry['r_out'], geometry['side']
    cells = geometry['cells']
    ij = np.floor(eta[:, :2]/side+.5).astype(int)
    # A dense table over the rows' cell-index range maps a cell index to its cell number, -1 off the cells.
    lo = ij.min(axis=0) if len(ij) else np.zeros(2, int)
    span = (ij.max(axis=0) - lo + 1) if len(ij) else np.ones(2, int)
    table = np.full(span, -1)
    c = np.asarray(cells, int).reshape(-1, 2) - lo
    keep = np.all((c >= 0) & (c < span), axis=1)
    table[c[keep, 0], c[keep, 1]] = np.flatnonzero(keep)
    cell_id = table[ij[:, 0]-lo[0], ij[:, 1]-lo[1]]
    coords = utils.calc_coords(eta, cylindrical_origin=geometry['cylindrical_origin'],
                              cylindrical_vel_origin=geometry['velocity_origin'])
    z = coords['cylz']
    inside = (z > geometry['phase_z'][0]) & (z < geometry['phase_z'][1]) & (cell_id >= 0)
    slab = (z > geometry['slab_z'][0]) & (z < geometry['slab_z'][1])
    factor = 100. if geometry['physical_units'] else 1.
    ce = np.arange(len(cells)+1)-.5
    ze, vze = geometry['z_vz_edges']; vre, vte = geometry['vR_vphi_edges']
    return dict(x_y=utils.BinnedValues.from_coordinates([eta[:, 1], eta[:, 0]], [geometry['xy_edges']]*2, slab, min_count),
                z_vz=utils.BinnedValues.from_coordinates([cell_id, factor*coords['vz'], z], [ce, vze, ze], inside, min_count),
                vR_vphi=utils.BinnedValues.from_coordinates([cell_id, -factor*coords['cylvT'], factor*coords['cylvR']], [ce, vte, vre], inside, min_count))


def catalogue_counts(path, geometry, valid, phase=False):
    """Stream the catalogue once per geometry; DF callers request only the x-y map."""
    xy = np.zeros((len(geometry['xy_edges'])-1,)*2)
    zv = np.zeros((len(geometry['cells']), len(geometry['z_vz_edges'][1])-1, len(geometry['z_vz_edges'][0])-1)) if phase else None
    with h5py.File(path) as f:
        for start in range(0, len(f['eta']), 262144):
            q = f['eta'][start:start+262144]
            q = q[valid(q)]
            z = q[:, 2] - geometry['cylindrical_origin'][2]
            cut = (z > geometry['slab_z'][0]) & (z < geometry['slab_z'][1])
            xy += np.histogram2d(q[cut, 1], q[cut, 0], bins=[geometry['xy_edges']]*2)[0]
            if phase:
                zv += sample_bins(q, geometry)['z_vz'].statistic(kind='count')
    return np.where(geometry['footprint'], xy, np.nan), zv


def saved_field(path, value_key):
    """Use an exact saved point grid, without interpolating invented fine structure.

    NPZ/HDF5 needs q (N,3), the named value, and metadata identifying the provider.
    The caller records the file hash. Query support is strict, including the reference
    sphere, so a coarse n_obs cache cannot masquerade as a resolved 50-pc field.
    """
    from scipy.spatial import cKDTree
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as f:
            q, values = f['q'], f[value_key]
    else:
        with h5py.File(path) as f:
            q, values = f['q'][:], f[value_key][:]
    values = np.asarray(values).reshape(-1)
    if q.shape != (len(values), 3) or not np.all(np.isfinite(q)):
        raise ValueError(f'Invalid saved field grid: {path}')
    tree = cKDTree(q)
    def evaluate(points):
        distance, indices = tree.query(points)
        if np.any(distance > 1e-5):
            raise ValueError(f'Saved {value_key} grid does not cover the requested points: {path}')
        v = values[indices]
        if not np.all(np.isfinite(v)):
            raise ValueError(f'Nonfinite saved {value_key}: {path}')
        return v
    return evaluate


def gradient_dependencies(path):
    """Include relative HDF5 external-link sources in workflow/input provenance."""
    import os
    path = Path(path)
    result = [str(path)]
    if path.exists():
        with h5py.File(path) as f:
            for key in f:
                link = f.get(key, getlink=True)
                if isinstance(link, h5py.ExternalLink):
                    result.append(os.path.normpath(str(path.parent/link.filename)))
    return list(dict.fromkeys(result))


def join_saved_nobs(base, spatial, destination, spatial_cut_applied=None):
    """Create a new plotting-only HDF5 view, preserving base gradients byte-for-byte.

    External links are relative. Check every phase-space row before exposing the
    saved n_obs columns. The study rounded gradients to float32; those columns are
    intentionally NOT used. The original training file is never modified.
    """
    import os
    base, spatial, destination = map(Path, (base, spatial, destination))
    with h5py.File(base) as original, h5py.File(spatial) as extra:
        if original['eta'].shape != extra['eta'].shape:
            raise ValueError('Cannot join n_obs: eta shapes differ')
        for i in range(0, len(original['eta']), 131072):
            if not np.array_equal(original['eta'][i:i+131072], extra['eta'][i:i+131072]):
                raise ValueError(f'Cannot join n_obs: different eta rows at {i}')
        keys = [k for k in ('lnn_obs', 'nobs', 'dlnn_obs_dq') if k in extra]
        if not set(keys) & {'lnn_obs', 'nobs'}:
            raise ValueError('Source has no saved n_obs')
        if set(keys) & set(original):
            raise ValueError('Base already contains n_obs columns')
        with h5py.File(destination, 'x') as out:
            out.attrs.update(original.attrs)
            if spatial_cut_applied is not None:
                out.attrs['spatial_cut_applied'] = bool(spatial_cut_applied)
            for path, names in ((base, list(original)), (spatial, keys)):
                relative = os.path.relpath(path.resolve(), destination.parent.resolve())
                for name in names:
                    out[name] = h5py.ExternalLink(relative, '/'+name)
            out.attrs['base_sha256'] = utils.file_sha256(base)
            out.attrs['nobs_source_sha256'] = utils.file_sha256(spatial)
            out.attrs['join'] = 'All eta rows checked; original gradients retained; n_obs columns only joined'


def nobs_from_gradients(data, neighbors=8, max_distance=.2):
    """Local interpolation of saved log n_obs, optionally using saved derivatives.

    This never loads a DF. Only points with all requested neighbors within the
    maximum distance are supported. First-order local estimates reproduce a linear
    log-density exactly when saved spatial derivatives exist. No survey extrapolation.
    """
    from scipy.spatial import cKDTree
    if 'lnn_obs' in data:
        logn = np.asarray(data['lnn_obs'])
    elif 'nobs' in data:
        with np.errstate(divide='ignore', invalid='ignore'):
            logn = np.log(data['nobs'])
    else:
        return None
    q = np.asarray(data['eta'])[:, :3]
    good = np.isfinite(logn) & np.isfinite(q).all(axis=1)
    grad = data.get('dlnn_obs_dq')
    if grad is not None:
        good &= np.isfinite(grad).all(axis=1)
        grad = np.asarray(grad)[good]
    q, logn = q[good], logn[good]
    if not len(q):
        return None
    tree = cKDTree(q)
    k = min(int(neighbors), len(q))
    if k < 1 or max_distance <= 0:
        raise ValueError('n_obs interpolation needs positive neighbors and max_distance')
    def evaluate(points):
        points = np.asarray(points)
        output = np.full(len(points), np.nan)
        for start in range(0, len(points), 16384):
            pts = points[start:start+16384]
            distance, index = tree.query(pts, k=list(range(1, k+1)))
            estimate = logn[index].astype(float)
            if grad is not None:
                estimate += np.sum(grad[index]*(pts[:, None, :]-q[index]), axis=-1)
            weights = 1/np.maximum(distance, 1e-8)**2
            value = np.sum(weights*estimate, axis=1)/weights.sum(axis=1)
            output[start:start+len(pts)] = np.where(distance[:, -1] <= max_distance, np.exp(value), np.nan)
        return output
    evaluate.provenance = dict(source='n_obs columns in df_gradients', rows=len(q), neighbors=k,
        max_distance=max_distance, saved_spatial_derivatives=grad is not None,
        method='inverse-distance local log-density interpolation; first-order correction if derivatives saved')
    return evaluate


def saved_nobs_grid(path):
    """Interpolate a saved rectilinear log-density grid, with no model evaluation.

    Missing cells and points outside the grid stay blank. An isolated nonfinite
    *stored* cell surrounded on all six faces by finite values is filled by their
    mean in log space (the existing spatial-flow grid has such a hole at the origin).
    Never fill unstored mask holes or extrapolate across the survey boundary.
    """
    from scipy.interpolate import RegularGridInterpolator
    with h5py.File(path) as f:
        q, logn = f['q'][:], f['lnn_obs'][:]
    if q.shape != (len(logn), 3) or not np.isfinite(q).all():
        raise ValueError('Invalid n_obs grid coordinates')
    axes = [np.unique(q[:, i]) for i in range(3)]
    if any(len(a) < 2 for a in axes):
        raise ValueError('n_obs interpolation requires a 3D rectilinear grid')
    indices = tuple(np.searchsorted(a, q[:, i]) for i, a in enumerate(axes))
    grid = np.full(tuple(map(len, axes)), np.nan)
    grid[indices] = logn
    filled = 0
    for row in np.flatnonzero(~np.isfinite(logn)):
        ijk = tuple(i[row] for i in indices)
        if any(k == 0 or k == len(a)-1 for k, a in zip(ijk, axes)):
            continue
        neighbors = []
        for dim in range(3):
            for offset in (-1, 1):
                at = list(ijk); at[dim] += offset
                neighbors.append(grid[tuple(at)])
        if np.isfinite(neighbors).all():
            grid[ijk] = np.mean(neighbors)
            filled += 1
    interpolate = RegularGridInterpolator(axes, grid, bounds_error=False, fill_value=np.nan)
    def evaluate(points):
        return np.exp(interpolate(np.asarray(points)))
    evaluate.provenance = dict(method='linear interpolation of saved log n_obs; no extrapolation',
        grid_shape=list(grid.shape), grid_spacing=[float(np.median(np.diff(a))) for a in axes],
        isolated_stored_holes_filled=filled)
    return evaluate


def resolve_limits(families, preset, overrides=None):
    from deeppot.potential_benchmarking import DIAGNOSTIC_LIMITS_GAIA, FRACTIONAL_STD_LIMS
    grouped, scales = {}, {}
    for _, fields in families:
        for field in fields:
            for variant, values in plotting.ensemble_plot_values(field).items():
                key = field['quantity'] + '.' + variant
                grouped.setdefault(key, []).append(values)
                scales[key] = (field.get('scale', 'linear') if variant == 'signal' else
                               'log' if variant == 'fractional_std' else field.get('std_scale', 'log'))
    result = {}
    for key, values in grouped.items():
        fixed = (overrides or {}).get(key)
        if fixed is None and key.endswith('.fractional_std'):
            fixed = FRACTIONAL_STD_LIMS
        if fixed is None and is_gaia_preset(preset):
            fixed = DIAGNOSTIC_LIMITS_GAIA.get(key)
        result[key] = list(fixed) if fixed is not None else plotting.plot_range(values, scales[key])
        lo, hi = result[key]
        if not np.isfinite([lo, hi]).all() or lo >= hi or (scales[key] == 'log' and lo <= 0):
            raise ValueError(f'Invalid {scales[key]} limits for {key}: {result[key]}')
    return result


def run_stage(config, options, args, stage, reference_models=None):
    """`reference_models` ({name: Phi(q) callable}, e.g. a mock's true potential) are drawn as
    the dashed contours of the projection figures, in place of the configured MW models."""
    from deeppot import potential_benchmarking as pb
    from deeppot import flow_benchmarking_df_gradients as fb
    source_hashes = {Path(name).name: utils.file_sha256(Path(__file__).parent/name) for name in
                     ('diagnostics.py', 'plotting.py', 'potential_benchmarking.py',
                      'flow_benchmarking_df_gradients.py', 'flow_benchmarking.py', 'projections.py',
                      'tracer_density_feh.py', 'utils.py', 'milkyway/selection_function.py',
                      'milkyway/clearpotential_projections.py', 'milkyway/mw2022_comparison.py',
                      'milkyway/galactic_context.py', 'milkyway/literature.py', 'milkyway/reference_potentials.py')}
    settings = dict(config.get('plots', {}))
    paths = source_paths(config, args.source)
    output_root = Path((args.output_dir or settings.get('output_dir', 'outputs/{source}/plots')).format(source=args.source))
    output = output_root/stage
    defaults = ['basic_plots', 'cuboids']
    if stage == 'df' and not args.plots:
        defaults.append('label_coverage')
    suites = args.suites.split(',') if args.suites else settings.get('suites', defaults)
    if set(suites)-set(SUITES):
        raise ValueError(f'Unknown suites: {set(suites)-set(SUITES)}')
    if not args.suites:
        # A full redraw always carries the basic suite; named suites (a figure fix) draw only themselves.
        suites = list(dict.fromkeys(['basic_plots', *suites]))
    if stage == 'df' and 'clearpotential_projections' in suites:
        suites.remove('clearpotential_projections')
    if stage == 'df' and 'mw2022_comparison' in suites:
        suites.remove('mw2022_comparison')
    if 'gaia_4kpc' in suites:
        raise ValueError('gaia_4kpc has no additional plots yet; use --limits-preset gaia_4kpc with the cuboids suite')
    if stage == 'df' and 'tomography' in suites:
        suites.remove('tomography')
    if stage == 'potential' or (not args.suites and not wants_projections(config, args.source)):
        # DF figures, drawn by the df stage, for the configured sources (named suites on the command line always run)
        suites = [s for s in suites if s not in PROJECTION_SUITES]
    if stage == 'potential' and 'label_coverage' in suites:
        suites.remove('label_coverage')
    if stage == 'df':
        suites = [s for s in suites if s not in LABEL_SUITES]
    # The stage's own products must be new; the directory may hold others (fit_all's per-flow folders), and an
    # empty one is fresh because Snakemake creates an output's directory before the job starts.
    projection_root = projection_folder(paths, output)
    member_plots = bool(args.member_plots or settings.get('member_plots', False))
    members = select_members(args.members or settings.get('flow_members' if stage == 'df' else 'potential_members', 'all'),
                             paths['n_flows' if stage == 'df' else 'n_potentials'])
    physical = bool(config.get('gaia_units', False))
    model_paths, models, histories = [], [], []
    if stage == 'potential':
        from deeppot.potential import PotentialModel
        model_paths = [paths['potentials'][i] for i in members]
        for path in model_paths:
            model, history = PotentialModel.load(path, load_history=True)
            models.append(model)
            histories.append(history)
        for key in LABEL_SUITES:
            if physical and all(m.theta_dim and conditions_on(m.theta_names, key) for m in models):
                if not args.suites and key not in suites:
                    suites.append(key)
            elif key in suites:
                suites.remove(key)
    member_folders = [output/'members'/f'Phi_{i}' for i in members] if member_plots and stage == 'potential' else []
    products = [output/'metadata.json', *(suite_folder(output, s) for s in suites if s not in PROJECTION_SUITES),
                *(projection_root/PROJECTION_SUITES[s] for s in suites if s in PROJECTION_SUITES), *member_folders]
    stale = [p for p in products if p.is_file() or p.is_dir() and any(p.iterdir())]
    if stale:
        raise FileExistsError(f'{", ".join(map(str, stale))} already exist; choose a fresh --output-dir')
    cuboids = dict(settings.get('cuboids', {}))
    preset = args.limits_preset or settings.get('limits_preset', 'gaia_4kpc' if physical else 'auto')
    if is_gaia_preset(preset) and not physical:
        raise ValueError(f'The {preset} limits preset requires physical kpc / 100 km/s input units')
    cuboids['limits_preset'] = preset
    include_experimental = args.include_experimental or settings.get('include_experimental', False)
    if stage == 'df':
        groups = cuboids.get('df_groups', ['data_reference', 'lnp', 'gradient_scatter'])
        if set(groups)-set(fb.DF_CUBOID_GROUPS):
            raise ValueError(f'Unknown DF groups: {set(groups)-set(fb.DF_CUBOID_GROUPS)}')
        selected = set().union(*(fb.DF_CUBOID_GROUPS[g] for g in groups))
        if include_experimental:
            selected |= fb.DF_CUBOID_GROUPS['reference_offsets']
        elif 'reference_offsets' in groups:
            raise ValueError('reference_offsets requires include_experimental')
    else:
        requested = cuboids.get('potential_plots', 'all')
        selected = set(range(1, 13)) if requested == 'all' else set(map(int, requested))
    if args.plots:
        selected = set(map(int, args.plots.split(',')))
    allowed = set(range(1, 25)) if stage == 'df' else set(range(1, 13))
    if not selected <= allowed:
        raise ValueError(f'Unknown {stage} plot IDs: {selected-allowed}')
    if stage == 'df' and selected & {23, 24} and not include_experimental:
        raise ValueError('Plots 23/24 require --include-experimental')
    if 'cuboids' not in suites:
        selected = set()
    individual_paths = [paths['individuals'][i] for i in members] if stage == 'df' else []
    max_samples = args.max_samples or (32768 if args.preview else None)
    df, lp, grads, rows, read_info = load_saved_gradients(paths['combined'], individual_paths, max_samples)
    with h5py.File(paths['input_data']) as f:
        attrs = dict(f['eta'].attrs)
    if 'r_out' not in attrs:
        if 'r_out' not in cuboids:
            raise ValueError('Set plots.cuboids.r_out for a dataset without a spherical radius')
        attrs['r_out'] = cuboids['r_out']
    attrs.setdefault('r_in', 0.)
    # Another survey's footprint (e.g. the GDR3 4 kpc mask on a GDR4 fit) for a like-for-like comparison.
    radius = getattr(args, 'radius', None)
    if radius is not None:
        if not 0 < radius <= attrs['r_out']:
            raise ValueError(f"--radius {radius} must lie in (0, {attrs['r_out']}], the data's radius")
        attrs['r_out'] = float(radius)
    mask = getattr(args, 'mask_file', None) or config.get('potential_mask_file', config.get('mask_file'))
    valid = validity(mask, attrs)
    inside = valid(df['eta'])
    df = {k: v[inside] for k, v in df.items()}
    rows = rows[inside]
    if lp is not None:
        lp, grads = lp[:, inside], grads[:, inside]
    if len(rows) == 0:
        raise ValueError('No finite samples in the selected spatial volume')
    frame = options.get('Phi', {}).get('frameshift_opts', {})
    paper_settings = dict(settings.get('clearpotential_projections', {}))
    origin, projection_settings = projection_geometry(settings, options, physical)
    z_sun = -origin[2]
    paper_settings['z_sun'] = z_sun
    velocity_origin = tuple(settings.get('velocity_origin', [frame.get('v0_'+k, 0.) for k in ('x', 'y', 'z')]))
    if args.preview:
        cuboids.update(map_spacing=attrs['r_out']/20, slab_z_points=9, phase_bins=12,
                        profile_spacing=attrs['r_out']/8, profile_z_points=21)
    # 1 kpc cells for a 4 kpc volume; a gaia_<R>kpc preset keeps their number with R/4.
    sides = cuboids.get('cell_sizes', [gaia_preset_radius(preset)/4 if is_gaia_preset(preset) else 1.] if physical
                        else [attrs['r_out']/4])
    if not sides or len(set(sides)) != len(sides) or any(float(s) <= 0 for s in sides):
        raise ValueError('cell_sizes must be distinct positive lengths')
    if any(m.theta_dim for m in models) and settings.get('theta') is None:
        raise ValueError('Set plots.theta explicitly for a tracer-density model conditioned on extra labels')
    providers, provider_inputs = {}, []
    # Selection must originate in the actual gradient input, never an unrelated grid.
    if stage == 'potential':
        nobs_data = df
        if max_samples is not None and set(df) & {'lnn_obs', 'nobs'}:
            # Keep spatial interpolation support independent of the residual preview subset.
            with h5py.File(paths['combined']) as f:
                nobs_data = {k: f[k][:] for k in ('eta', 'lnn_obs', 'nobs', 'dlnn_obs_dq') if k in f}
            support = valid(nobs_data['eta'])
            nobs_data = {k: v[support] for k, v in nobs_data.items()}
        nobs = nobs_from_gradients(nobs_data, **settings.get('nobs_interpolation', {}))
        if nobs is not None:
            providers['nobs'] = nobs
    if stage == 'potential' and settings.get('analytic_selection_cache'):
        providers['analytic_selection'] = saved_field(settings['analytic_selection_cache'], 'analytic_selection')
        provider_inputs.append(settings['analytic_selection_cache'])
    if stage == 'potential' and settings.get('analytic_selection_model'):
        from deeppot.milkyway.selection_function import load_reconstructed
        provider_dir = Path(settings['analytic_selection_model'])
        providers['analytic_selection'] = load_reconstructed(provider_dir)
        provider_inputs += [str(provider_dir/name) for name in ('metadata.json', 'reference.npz')]
    output.mkdir(parents=True, exist_ok=True)
    families, skipped, extra_cache, evaluation_cache = [], {}, {}, {}
    for side in sides if 'cuboids' in suites else []:
        print(f'Calculating {stage} cuboids, cell size {side:g}', flush=True)
        geo, bins = make_geometry(df['eta'], attrs, cuboids, float(side), physical, origin, velocity_origin, valid)
        geo['gradient_key'] = settings.get('gradient_key', 'dlnp_deta')
        fields = []
        if stage == 'df':
            fields = fb.cuboid_fields(df['eta'], lp, grads, bins, geo, selected, df)
            if len(members) == 1:
                skipped.update({str(i): 'Pointwise ensemble disagreement requires at least two members' for i in selected & {12, 13, 14, 15, 16}})
        else:
            fields, missing, cache = pb.cuboid_fields(models, df, bins, geo, valid, selected=selected,
                normalization=settings.get('n_normalization'), theta=settings.get('theta'),
                evaluation_cache=evaluation_cache, **providers)
            skipped.update({str(i): reason for i, reason in missing.items()})
            extra_cache[float(side)] = cache
            if 5 in selected:
                fields.append(dict(id=5, name='cuboids_5_count_vR_vphi', values=bins['vR_vphi'].statistic(kind='count'),
                    projection='vR_vphi', title='Saved DF samples per velocity bin', quantity='count_df_vR_vphi', scale='linear'))
        if 1 in selected or (stage == 'potential' and 3 in selected):
            xy, zv = catalogue_counts(paths['input_data'], geo, valid, phase=stage == 'potential' and 3 in selected)
            if 1 in selected:
                fields.append(dict(id=1, name='cuboids_1_count_x_y_data', values=xy, projection='x_y',
                                   title='Observed stars per bin, central slab', quantity='count_data_xy', scale='linear'))
            if stage == 'potential' and 3 in selected:
                fields.append(dict(id=3, name='cuboids_3_count_z_vz_data', values=zv, projection='z_vz',
                                   title='Observed stars per z-vz bin', quantity='count_data_z_vz', scale='log'))
        for field in fields:
            if field['projection'] == 'x_y':
                key = 'members' if 'members' in field else 'values'
                field[key] = np.where(geo['footprint'], field[key], np.nan)
        families.append((geo, sorted(fields, key=lambda f: f['id'])))
    if args.plots:
        missing = {k: v for k, v in skipped.items() if int(k) in selected and not (stage == 'df' and int(k) in {12, 13, 14, 15, 16})}
        if missing:
            raise ValueError(f'Explicitly requested plots lack inputs: {missing}')
    overrides = dict(settings.get('limits', {}))
    limits_file = args.limits_file or settings.get('limits_file')
    if limits_file:
        overrides.update(json.loads(Path(limits_file).read_text()))
    limits = resolve_limits(families, preset, overrides)
    records = []
    for geo, fields in families:
        cell = f"cell_{geo['side']:g}".replace('.', 'p') + ('kpc' if physical else '')
        destination = suite_folder(output, 'cuboids')/cell
        destination.mkdir(parents=True)
        if settings.get('save_cache', False):
            cache = dict(row_indices=rows, xy_edges=geo['xy_edges'], profile_z=geo['profile_z'],
                         z_edges=geo['z_vz_edges'][0], vz_edges=geo['z_vz_edges'][1],
                         vR_edges=geo['vR_vphi_edges'][0], vphi_edges=geo['vR_vphi_edges'][1],
                         footprint=geo['footprint'], **extra_cache.get(geo['side'], {}))
            for field in fields:
                cache[field['name'] + ('_members' if 'members' in field else '_values')] = field.get('members', field.get('values'))
            np.savez_compressed(destination/'member_statistics.npz', **cache)
        for field in fields:
            for variant, values in plotting.ensemble_plot_values(field).items():
                record = plotting.render_cuboid_field(field, values, variant, geo,
                    limits[field['quantity']+'.'+variant], destination)
                record['file'] = str((destination/(record['name']+'.png')).relative_to(output))
                record['cell_size'] = geo['side']
                records.append({k: record[k] for k in ('file', 'name', 'variant', 'cell_size')})
                print('Saved', record['file'], flush=True)
    basic = suite_folder(output, 'basic_plots')
    basic_inputs, basic_limits = [], {}
    coverage_records = []
    if 'basic_plots' not in suites:
        pass
    elif stage == 'df':
        missing, basic_inputs = fb.plot_saved_basic(df['eta'], lp, grads, df, basic, physical,
            samples_path=paths['samples'], catalogue_path=paths['input_data'],
            settings=settings.get('basic', {}).get('df', {}), origin=origin, velocity_origin=velocity_origin,
            valid_points=valid, gradients_path=paths['combined'],
            fraction_uniform=float(config.get('fraction_sampled_spatially_uniformly', 0.)))
        skipped.update(missing)
        if member_plots:
            skipped['member_plots'] = ('The df stage draws no per-flow figures; '
                                       '`fit_all --basic-flow-benchmarking-dir` writes them into members/flow_<i>')
        if 'label_coverage' in suites and 'theta' in df:
            coverage = settings.get('label_coverage', {})
            coverage_records, missing = fb.plot_label_coverage(df['eta'], df['theta'],
                utils.theta_names_in(paths['combined']), paths['input_data'], suite_folder(output, 'label_coverage'),
                origin, attrs['r_out'], valid, float(coverage.get('cell_size', sides[0])),
                int(coverage.get('min_count', 5)), physical)
            skipped.update({f'label_coverage.{name}': reason for name, reason in missing.items()})
            for record in coverage_records:
                record['file'] = str((suite_folder(output, 'label_coverage')/Path(record['file']).name).relative_to(output))
                print('Saved', record['file'], flush=True)
    else:
        for i, model, history in zip(members if member_plots else [], models, histories):
            pb.benchmark_potential(model, history, mask, {'eta': df['eta']}, dict(attrs), df,
                cylindrical_origin=origin, is_gaia=physical, plot_ntrue=True, ignore_nobs=True,
                save_dir=output/'members'/f'Phi_{i}',
                n_grid_points=4096 if args.preview else settings.get('basic_grid_points', 262144))
        basic_limits, missing = pb.benchmark_potential_ensemble(models, attrs, valid, origin, basic,
            {**settings, 'limits_preset': preset}, physical, evaluation_cache, df_data=df, mask=mask,
            n_points=4096 if args.preview else settings.get('basic_grid_points', 262144))
        skipped.update(missing)
    if stage == 'potential' and 'basic_plots' in suites and \
            settings.get('basic', {}).get('potential', {}).get('selection_slices', True):
        if settings.get('gradient_key', 'dlnp_deta') != 'dlnp_deta':
            skipped['selection_slices'] = 'Selection inference requires a conditional DF fit'
        elif 'nobs' in providers:
            selection_result = pb.plot_selection_slices(models, attrs, valid, providers['nobs'], basic,
                settings.get('n_normalization'), settings.get('theta'), physical, evaluation_cache, z_sun=z_sun)
            if 'skipped' in selection_result:
                skipped['selection_slices'] = selection_result['skipped']
        else:
            skipped['selection_slices'] = 'No nobs or lnn_obs in the gradient input'
    projection_record = None
    if any(s in PROJECTION_SUITES for s in suites):
        projection_record, projection_inputs = plot_projections(paths, options, projection_settings, valid,
            physical, origin[0], preset, suites, projection_root, max_samples)
        provider_inputs += projection_inputs
    paper_records = []
    if 'clearpotential_projections' in suites:
        from deeppot.milkyway import clearpotential_projections
        if args.preview:
            paper_settings.update(rz_bins=32, n_rz_bins=32, xy_bins=32, azimuth_nodes=8, slab_nodes=8, radial_bins=12)
        if getattr(args, 'figures', None):
            figures = args.figures.split(',')
            known = (*clearpotential_projections.GROUPS, 'galactic_context')   # the Zhang24 and spiral-arm figures
            if set(figures)-set(known):
                raise ValueError(f'Unknown figures: {set(figures)-set(known)}; choose from {known}')
            paper_settings['plots'] = [f for f in figures if f != 'galactic_context']
            if 'galactic_context' not in figures:
                paper_settings.pop('galactic_context', None)
        paper_records = clearpotential_projections.plot_suite(models, attrs, valid, origin,
            suite_folder(output, 'clearpotential_projections'), paper_settings,
            settings.get('n_normalization'), settings.get('theta'), evaluation_cache, physical,
            reference_models=reference_models)
        if paper_settings.get('galactic_context'):
            provider_inputs.append(paper_settings['galactic_context']['dust_file'])
    comparison_records = []
    if 'mw2022_comparison' in suites:
        from deeppot.milkyway import mw2022_comparison
        comparison_settings = {**paper_settings, **settings.get('mw2022_comparison', {}), 'z_sun': z_sun}
        if args.preview:
            comparison_settings.update(rz_bins=32, xy_bins=32, azimuth_nodes=8, slab_nodes=8)
        comparison_records = mw2022_comparison.plot_suite(models, attrs, valid, origin,
            suite_folder(output, 'mw2022_comparison'), comparison_settings)
    if 'tomography' in suites:
        plot_tomography(models, attrs, valid, origin, suite_folder(output, 'tomography'), settings.get('tomography', {}), physical)
    label_records = dict.fromkeys(LABEL_SUITES)
    for key in (s for s in LABEL_SUITES if s in suites):
        from deeppot import tracer_density_feh
        label_record = tracer_density_feh.plot_suite(models, attrs, valid, origin, suite_folder(output, key),
            settings['theta'], settings.get('n_normalization'), args.preview, label=key)
        if 'skipped' in label_record:
            skipped[key] = label_record['skipped']
        else:
            label_record['folder'] = str(suite_folder(output, key).relative_to(output))
            label_records[key] = label_record
    inputs = [*gradient_dependencies(paths['combined']), *individual_paths, paths['input_data'], *([mask] if mask else [])]
    inputs += [str(Path(p)/f'potential-{m.checkpoint_index}_model.eqx') for p, m in zip(model_paths, models)]
    inputs += provider_inputs + basic_inputs + [paths['options'], args.config]
    inputs = list(dict.fromkeys(map(str, inputs)))
    metadata = dict(stage=stage, source=args.source, members=members, n_ensemble=len(members),
        inputs=[dict(path=str(p), sha256=utils.file_sha256(p)) for p in inputs],
        suites=suites, preview=args.preview, sample_read=read_info, valid_rows=len(rows),
        coordinate_origin=origin, velocity_origin=velocity_origin, physical_units=physical, z_sun=z_sun,
        mask=mask, survey_radius=float(attrs['r_out']),
        configuration=settings, resolved_cuboid_settings=cuboids, selected_plot_ids=sorted(selected),
        limits=limits, basic_limits=basic_limits, files=records, skipped=skipped,
        label_coverage=coverage_records,
        projections=projection_record,
        **label_records,
        paper_files=paper_records,
        mw2022_comparison_files=comparison_records,
        selection_radial_medians={str(k): v['selection_radial_medians'] for k,v in extra_cache.items() if 'selection_radial_medians' in v},
        basic_files=[str(p.relative_to(output)) for p in sorted(basic.rglob('*.png'))],
        member_files=[str(p.relative_to(output)) for p in sorted((output/'members').rglob('*.png'))],
        providers={k: v.provenance for k, v in providers.items() if hasattr(v, 'provenance')},
        reduction='median and ddof=1 std AFTER per-member binning/spatial averaging',
        df_measure='ln p: binned medians on saved samples; vector scatter: median of pointwise sqrt(sum Var(g))/norm(mean(g)), g=p grad ln p',
        potential_scatter='potential members at fixed combined DF',
        selection='relative n_obs/n; n and n_obs separately normalized in the inner reference sphere',
        source_hashes=source_hashes,
        sampling_configuration={**options.get('flow_sampling', {}),
            'fraction_sampled_spatially_uniformly': config.get('fraction_sampled_spatially_uniformly')},
        combined_gradient_members=list(range(paths['n_flows'])))
    utils.write_metadata(metadata, output/'metadata.json')
    print(f'DONE {stage}: {len(records)} cuboid images; skipped {skipped}', flush=True)
    return metadata


def plot_legacy_cuboids(model, df_data, catalogue, attrs, mask, output, physical, conditional, formats=('png',)):
    """Compatibility for fit_all's former experimental flag, using the same new suite."""
    from deeppot import potential_benchmarking as pb
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    valid = validity(mask, attrs)
    good = valid(df_data['eta'])
    df = {k: v[good] for k, v in df_data.items()}
    fs = model.frameshift_model
    origin = (float(fs.r0), 0, -utils.DEFAULT_Z_SUN if physical else 0.)
    velocity = tuple(float(getattr(fs, 'v0_'+k)) for k in ('x', 'y', 'z'))
    preset = 'gaia_4kpc' if physical else 'auto'
    geo, bins = make_geometry(df['eta'], attrs, {'limits_preset': preset}, attrs['r_out']/4,
                              physical, origin, velocity, valid)
    geo['gradient_key'] = 'dlnp_deta' if conditional else 'dlnf_deta'
    theta = None
    if model.theta_dim:
        theta = np.median(df['theta'], axis=0)
    fields, skipped, cache = pb.cuboid_fields([model], df, bins, geo, valid, theta=theta)
    cat = np.asarray(catalogue['eta'])
    cbins = sample_bins(cat[valid(cat)], geo)
    for i, stem, source, proj, title in [
        (1, 'count_x_y_data', cbins, 'x_y', 'Observed stars per bin, central slab'),
        (3, 'count_z_vz_data', cbins, 'z_vz', 'Observed stars per z-vz bin'),
        (5, 'count_vR_vphi', bins, 'vR_vphi', 'Saved DF samples per velocity bin')]:
        fields.append(dict(id=i, name=f'cuboids_{i}_{stem}', values=source[proj].statistic(kind='count'),
                           projection=proj, title=title, quantity=stem, scale='log' if i == 3 else 'linear'))
    limits = resolve_limits([(geo, fields)], preset)
    records = []
    for field in sorted(fields, key=lambda f: f['id']):
        for variant, values in plotting.ensemble_plot_values(field).items():
            records.append(plotting.render_cuboid_field(field, values, variant, geo,
                            limits[field['quantity']+'.'+variant], output, formats))
        cache[field['name']] = field.get('members', field.get('values'))
    np.savez_compressed(output/'member_statistics.npz', **cache)
    utils.write_metadata(dict(n_ensemble=1, files=records, skipped=skipped, limits=limits), output/'metadata.json')


def plot_tomography(models, attrs, valid, origin, output, settings, physical):
    """Fixed z minus solar height slices, with one colour scale across all levels."""
    output.mkdir(parents=True)
    r = attrs['r_out']
    edges = np.linspace(-r, r, settings.get('bins', 128)+1)
    c = (edges[1:]+edges[:-1])/2
    x, y = np.meshgrid(c, c)
    zs = settings.get('z', np.linspace(-r/4, r/4, 21).tolist())
    fields = []
    for z in zs:
        q = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)]).astype('f4')
        ok = valid(q)
        values = {key: [] for key in ('rho', 'a_R', 'a_phi', 'a_z')}
        for m in models:
            _, a, rho = utils.get_phi_values(m, q[ok], batch_size=8192, disable_tqdm=True, convert_rho_to_msunpc3=physical)
            if physical:
                from astropy import units as u
                a *= (1e4*u.km**2/u.s**2/u.kpc).to(u.km/u.s/u.Myr).value
            cyl = utils.calc_coords(q[ok], cylindrical_origin=origin, vector_field=a)
            for key, v in [('rho', np.ravel(rho)), ('a_R', cyl['cylR']), ('a_phi', cyl['cylphi']), ('a_z', a[:, 2])]:
                full = np.full(len(q), np.nan); full[ok] = v
                values[key].append(full.reshape(x.shape))
        for key, v in values.items():
            fields.append((z, dict(name=key, quantity=key, members=v, fractional=True,
                                   signed=key != 'rho', scale='log' if key == 'rho' else 'signed')))
    render_tomography(fields, output, settings, edges, zs, physical, len(models))


def render_tomography(fields, output, settings, edges, zs, physical, n_ensemble):
    """Render the Sun-relative slices and record the frame used by the saved arrays."""
    import io
    import matplotlib.pyplot as plt
    from deeppot.projections import gif

    ranges = resolve_limits([(None, [f for _, f in fields])], 'gaia_4kpc' if physical else 'auto', settings.get('limits'))
    records, cache, frames = [], {'z': np.asarray(zs), 'edges': edges}, {}
    for z, field in fields:
        i = zs.index(z)
        cache[f'{field["name"]}_{i:03d}_members'] = np.asarray(field['members'])
        for variant, v in plotting.ensemble_plot_values(field).items():
            lim = ranges[field['name']+'.'+variant]
            scale = field['scale'] if variant == 'signal' else 'log'
            norm = matplotlib.colors.LogNorm(*lim) if scale == 'log' else matplotlib.colors.Normalize(*lim)
            fig = plt.figure(figsize=(7, 7)); ax = fig.add_axes([.13, .12, .72, .72]); cax = fig.add_axes([.88, .12, .025, .72])
            cmap = matplotlib.colormaps['turbo' if scale == 'log' else 'RdBu_r'].with_extremes(bad='#dddcdb', under='magenta')
            display = np.maximum(v, lim[0]) if scale == 'log' else v
            if field['name'] == 'rho' and variant == 'signal':
                display = np.where(np.isfinite(v) & (v <= 0), lim[0]*.001, display)
            im = ax.imshow(display, origin='lower', extent=[edges[0], edges[-1]]*2, cmap=cmap, norm=norm)
            fig.colorbar(im, cax=cax)
            ax.set(xlabel='x (kpc)' if physical else 'x', ylabel='y (kpc)' if physical else 'y',
                   title=rf'{field["name"]}, {variant}, $z-z_\odot={z:g}$' + (' kpc' if physical else ''))
            stem = field['name'] + ('' if variant == 'signal' else '_'+variant)
            name = f'{field["name"]}_{i:03d}' + ('' if variant == 'signal' else '_'+variant)+'.png'
            buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=200); plt.close(fig)
            (output/name).write_bytes(buf.getvalue())
            frames.setdefault(stem, []).append(buf.getvalue())
            records.append(dict(file=name, z_minus_z_sun=z, quantity=field['name'], variant=variant, limits=lim))
    (output/'gifs').mkdir()
    for stem, stack in frames.items():
        gif(stack, output/'gifs'/f'{stem}.gif', ms=settings.get('gif_ms', 400))
    np.savez_compressed(output/'member_statistics.npz', **cache)
    utils.write_metadata(dict(files=records, gifs=[f'gifs/{s}.gif' for s in frames], limits=ranges,
                              n_ensemble=n_ensemble, height_coordinate='z - z_sun'),
                         output/'metadata.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--source', default='bestfit')
    parser.add_argument('--stage', choices=('df', 'potential', 'both'), default='both')
    parser.add_argument('--suites', help='Comma-separated suite names, drawn alone (default: the config\'s, with '
                        'basic_plots)')
    parser.add_argument('--figures', help='Only these clearpotential_projections figures (e.g. rho_x_y,rho_R_z), '
                        'for a figure fix: with --suites clearpotential_projections')
    parser.add_argument('--members', help='all or comma-separated member indices')
    parser.add_argument('--member-plots', action='store_true',
                        help="Also draw each selected potential's own figures into members/ (default: plots.member_plots, off)")
    parser.add_argument('--plots', help='Comma-separated cuboid IDs for the selected stage')
    parser.add_argument('--include-experimental', action='store_true')
    parser.add_argument('--limits-preset', help="auto or gaia_<R>kpc (gaia_4kpc, gaia_6kpc)")
    parser.add_argument('--limits-file')
    parser.add_argument('--output-dir')
    parser.add_argument('--mask-file', help="Survey mask in place of the config's (with --radius: another survey's volume)")
    parser.add_argument('--radius', type=float, help="Survey radius (kpc) in place of the data's r_out; at most r_out")
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--preview', action='store_true', help='Deterministic 32768-row subset and coarser grids')
    parser.add_argument('--em-projections', action='store_true', help='Draw only the saved EM iteration GIFs')
    args = parser.parse_args(argv)
    if args.max_samples is not None and args.max_samples < 1:
        parser.error('--max-samples must be positive')
    if args.stage == 'both' and args.plots:
        parser.error('--plots requires one --stage, since DF and potential IDs differ')
    config = yaml.safe_load(Path(args.config).read_text())
    paths = source_paths(config, args.source)
    # A running EM has no selected options yet; its draws are plotted without them (the geometry
    # falls back to the config's frame).
    options = ({} if args.em_projections and not Path(paths['options']).exists()
               else json.loads(Path(paths['options']).read_text()))
    # Keep XLA's compiled evaluators between runs, so a repeated figure fix skips the ~20 s of compiles.
    import jax
    if not jax.config.jax_compilation_cache_dir:
        jax.config.update('jax_compilation_cache_dir', str(Path.home()/'.cache'/'deeppot'/'jax'))
        jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.)
    if args.em_projections:
        plot_em_projections(config, options, args, paths)
        return
    for stage in ('df', 'potential') if args.stage == 'both' else (args.stage,):
        run_stage(config, options, args, stage)


if __name__ == '__main__':
    main()
