"""Animations of the tracer density fitted by the potential stage across a conditioning label: [Fe/H], or any
other label family of `projections.LABEL_FAMILIES` (absmag, or the categorical `pop` of a population mixture, a
frame per population). The module keeps its first label's name."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from deeppot import plotting, projections, utils
from deeppot.milkyway.clearpotential_projections import project, projection_grid


def label_frames(names, key, theta):
    """The frames of the animation across the label `key`, as (title, θ, record): θ at each DF window midpoint of a
    numeric label (`projections.GAIA_LABEL_WINDOWS`), or at each category of a categorical one (one of its one-hot θ
    columns set, `utils.category_columns`). The other labels stay at their `theta` values. Also returns the indices
    of the θ columns that vary."""
    spec = projections.LABEL_FAMILIES[key]
    theta = np.array(theta, dtype='f4', copy=True)
    if spec.get('categorical'):
        columns = utils.category_columns(names, key)
        varied = [i for i, _ in columns]
    else:
        varied = [names.index(key)] if key in names else []
    if not varied:
        raise ValueError(f'The potential members are not conditioned on {spec["text"]} (theta names {names})')
    if theta.shape != (len(names),) or not np.isfinite(np.delete(theta, varied)).all():
        raise ValueError('Set plots.theta to a value for each conditioning label')
    frames = []
    if spec.get('categorical'):
        for i, category in columns:
            value = theta.copy()
            value[varied] = 0.
            value[i] = 1.
            frames.append((projections.category_name(key, category), value, {key: category}))
        return frames, varied
    preset, d = projections.GAIA_LABEL_WINDOWS[key], spec['decimals']
    for lo, hi in projections.label_windows(preset['window_range'], preset['width'], preset['step']):
        value = theta.copy()
        value[varied[0]] = (lo+hi)/2
        frames.append((rf'${spec["symbol"]} \in [{lo:+.{d}f},\ {hi:+.{d}f})$  (midpoint {(lo+hi)/2:+.{d}f} {spec["unit"]})',
                       value, {'window': [lo, hi], 'midpoint': (lo+hi)/2}))
    return frames, varied


def plot_suite(models, attrs, valid, origin, output, theta, normalization=None, preview=False, label='feh'):
    """Project n(x | label) per member at each frame of the label (`label_frames`) and animate its median. The other
    labels stay at their `theta` values."""
    import equinox as eqx
    import jax

    names = list(models[0].theta_names)
    if any(list(m.theta_names) != names or m.theta_dim != len(names) for m in models):
        raise ValueError(f'{label} density plots require the same conditioning labels across potential members')
    key, spec = label, projections.LABEL_FAMILIES[label]
    frames_theta, varied = label_frames(names, key, theta)

    normalization = normalization or {}
    ref_radius = normalization.get('radius', .2)
    ref_spacing = normalization.get('spacing', .02)
    ref_center = normalization.get('center', (0., 0., 0.))
    ref = utils.inner_sphere_grid(ref_radius, ref_spacing, ref_center)
    ref = ref[valid(ref)]
    if len(ref) < 32:
        return {'skipped': 'Insufficient valid inner-reference support. Increase '
                           'plots.n_normalization.radius if the survey mask has an inner cut.'}

    radius, r0 = float(attrs['r_out']), float(origin[0])
    if r0 <= radius:
        return {'skipped': 'R-z quadrature requires a survey radius smaller than the Galactocentric distance'}
    bins, azimuth_nodes, slab_nodes = (32, 8, 6) if preview else (96, 16, 8)
    z_sun = -float(origin[2])
    grids = {'n_R_z': projection_grid('R_z', radius, r0, bins, azimuth_nodes, valid, z_sun=z_sun)}
    for pc in (50, 200, 500):
        grids[f'n_x_y_zmax_{pc}pc'] = projection_grid(
            'x_y', radius, r0, bins, slab_nodes, valid, pc/1000, clip_slab=True, z_sun=z_sun)
    points = np.concatenate([ref, *(g['q'][g['support']] for g in grids.values())]).astype('f4')
    cuts = np.cumsum([len(ref), *(g['support'].sum() for g in grids.values())])[:-1]
    batches = [points[i:i+8192] for i in range(0, len(points), 8192)]

    @eqx.filter_jit
    def log_density(network, q, labels):
        return -jax.vmap(network, in_axes=(0, None))(q, labels)

    stacks = {name: [] for name in grids}
    for title, value, _ in frames_theta:
        member_maps = {name: [] for name in grids}
        for model in models:
            # Evaluate only the density and reuse the compiled forward pass for every frame.
            logn = np.concatenate([np.asarray(log_density(model.log_selection_function_model, q, value))
                                   for q in batches]).astype('f8')
            log_ref = logn[:len(ref)]
            if not np.isfinite(log_ref).all():
                raise ValueError(f'Nonfinite reference density at {spec["text"]} {title}')
            # Each label value has its own arbitrary scale. Shift first to keep the exponentials stable.
            n = np.exp(logn-np.median(log_ref))
            n /= np.median(n[:len(ref)])
            for (name, grid), values in zip(grids.items(), np.split(n, cuts)[1:]):
                full = np.full(len(grid['q']), np.nan)
                full[grid['support']] = values
                member_maps[name].append(project(full, grid))
        for name in grids:
            stacks[name].append(np.median(member_maps[name], axis=0))

    gif_dir = Path(output)/'gifs'
    gif_dir.mkdir(parents=True, exist_ok=True)
    animations = []
    for name, grid in grids.items():
        limits = plotting.plot_range(stacks[name], 'log')
        xe, ye = grid['edges']
        height = grid['half_height']
        axis_labels = ('R (kpc)', 'z (kpc)') if height is None else ('x (kpc)', 'y (kpc)')
        description = 'Azimuthal mean' if height is None else rf'Slab mean, $|z| < {1000*height:g}$ pc'
        frames = []
        for (title, _, _), values in zip(frames_theta, stacks[name]):
            fig = plt.figure(figsize=(5.6, 5.6))
            ax = fig.add_axes([.14, .12, .68, .68])
            cax = fig.add_axes([.85, .12, .028, .68])
            im = ax.imshow(values, origin='lower', extent=(xe[0], xe[-1], ye[0], ye[-1]),
                           interpolation='nearest', cmap='turbo', norm=LogNorm(*limits, clip=True))
            fig.colorbar(im, cax=cax, label=rf'$n / n_{{\mathrm{{ref}}}}$  ({1000*ref_radius:g} pc reference sphere)')
            ax.set(xlabel=axis_labels[0], ylabel=axis_labels[1], facecolor='#eeeeee')
            if height is None:
                ax.plot(r0, z_sun, 'k*', markersize=5)
            ax.set_title(f'{title}\n{description}')
            frames.append(projections.png_bytes(fig))
        path = gif_dir/f'{name}.gif'
        projections.gif(frames, path)
        animations.append(dict(file=f'gifs/{path.name}', axis_limits=[[xe[0], xe[-1]], [ye[0], ye[-1]]],
                               slab_half_height_kpc=height, colour_range=limits))
        print(f'Saved {key}/gifs/{path.name}', flush=True)
    frames = [record for _, _, record in frames_theta]
    by_frame = (dict(categories=[f[key] for f in frames]) if spec.get('categorical') else
                dict(windows=[f['window'] for f in frames], **{f'{key}_midpoints': [f['midpoint'] for f in frames]}))
    return dict(label=key, frames=frames, **by_frame,
                fixed_labels={name: float(theta[i]) for i, name in enumerate(names) if i not in varied},
                normalization=dict(radius=ref_radius, spacing=ref_spacing, center=list(ref_center),
                                   reference_points=len(ref),
                                   statistic='per-member median at each ' + ('category' if spec.get('categorical')
                                                                             else 'window midpoint')),
                z_sun_kpc=z_sun, bins=bins, azimuth_nodes=azimuth_nodes, slab_nodes=slab_nodes, animations=animations)
