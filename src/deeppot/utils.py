from __future__ import print_function, division
from typing import Optional, Tuple, Dict, Any, Union, List

import matplotlib.colors as colors
import matplotlib.ticker as ticker

import hashlib
import json
import glob
import numpy as np
import numpy.typing as npt
import scipy.ndimage
import pandas as pd
import os
import h5py
from pathlib import Path
import time

import matplotlib.pyplot as plt
from tqdm.auto import trange, tqdm

# Type aliases for common array types
ArrayLike = npt.NDArray[np.floating[Any]]
IntArrayLike = npt.NDArray[np.integer[Any]]
BoolArrayLike = npt.NDArray[np.bool_]


def file_sha256(path, block_size=1024 * 1024):
    """Fingerprint an artifact without loading it into memory.

    A hash is reused while the file's resolved path, size and mtime are unchanged (as git's
    index does), from a per-user cache (~/.cache/deeppot/sha256.json): the plot stages hash
    every multi-GB input for provenance, 14 s of a one-minute figure fix.
    """
    path = Path(path).resolve()
    stat = path.stat()
    key, stamp = str(path), [stat.st_size, stat.st_mtime_ns]
    cache_file = Path.home()/'.cache'/'deeppot'/'sha256.json'
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    if cache.get(key, {}).get('stamp') == stamp:
        return cache[key]['sha256']
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(block_size), b''):
            digest.update(block)
    if stat.st_size > 16 * block_size:  # small files hash faster than the cache round trip
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache[key] = dict(stamp=stamp, sha256=digest.hexdigest())
            tmp = cache_file.with_name(f'{cache_file.name}.{os.getpid()}')
            tmp.write_text(json.dumps(cache))
            os.replace(tmp, cache_file)  # atomic, so concurrent stages never read a half-written cache
        except OSError:
            pass
    return digest.hexdigest()


def inner_sphere_grid(radius=0.2, spacing=0.02, center=(0., 0., 0.)):
    """Uniform-volume midpoint grid for the tracer-density gauge (not star weighted)."""
    if radius <= 0 or spacing <= 0:
        raise ValueError('Reference radius and spacing must be positive')
    n = max(2, int(np.ceil(2 * radius / spacing)))
    x = (np.arange(n) + .5) * (2 * radius / n) - radius
    q = np.stack(np.meshgrid(x, x, x, indexing='ij'), axis=-1).reshape(-1, 3)
    q = q[np.sum(q*q, axis=1) < radius**2]
    return (q + np.asarray(center)).astype('f4')


class BinnedValues:
    """Reuse one assignment of sample rows to bins for all ensemble members.

    Invalid/out-of-display rows have label -1. The median is computed in value space,
    including the arithmetic average of the middle pair for an even number of values.
    Nonfinite values are excluded only by the caller's COMMON member mask, so one
    member cannot silently use different support from another.

    Nothing is sorted until a median is asked for, and the median is one sort of all
    rows rather than a loop over bins: counts and means are what most callers need
    (a catalogue's chunked counts would otherwise make one stable sort per chunk).
    """

    def __init__(self, labels, shape, min_count=1):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.shape = tuple(shape)
        self.size = int(np.prod(shape))
        self.min_count = int(min_count)
        if self.min_count < 1:
            raise ValueError('min_count must be at least one')
        self.rows = np.flatnonzero((self.labels >= 0) & (self.labels < self.size))
        self.counts = np.bincount(self.labels[self.rows], minlength=self.size)
        self.starts = np.r_[0, np.cumsum(self.counts)]

    @classmethod
    def from_coordinates(cls, coordinates, edges, valid=None, min_count=1):
        shape = tuple(len(e)-1 for e in edges)
        indices = []
        inside = np.ones(len(coordinates[0]), dtype=bool)
        for values, edge in zip(coordinates, edges):
            idx = np.searchsorted(edge, values, side='right') - 1
            idx = np.where(values == edge[-1], len(edge)-2, idx)
            inside &= np.isfinite(values) & (idx >= 0) & (idx < len(edge)-1)
            indices.append(np.clip(idx, 0, len(edge)-2))
        if valid is not None:
            inside &= valid
        labels = np.ravel_multi_index(indices, shape)
        return cls(np.where(inside, labels, -1), shape, min_count)

    def statistic(self, values=None, kind='median'):
        if kind == 'count':
            return self.counts.reshape(self.shape).astype(float)
        values = np.asarray(values)
        if len(values) != len(self.labels):
            raise ValueError('Values and bin assignments must have the same row count')
        out = np.full(self.size, np.nan)
        good = self.counts >= self.min_count
        if kind in ('mean', 'rms'):
            v = values[self.rows].astype(float)
            sums = np.bincount(self.labels[self.rows], weights=v*v if kind == 'rms' else v,
                               minlength=self.size)
            out[good] = sums[good] / self.counts[good]
            if kind == 'rms':
                out = np.sqrt(out)
        elif kind == 'median':
            v, lab = values[self.rows], self.labels[self.rows]
            order = np.lexsort((v, lab))  # by bin, then by value: NaN sorts last, as np.median propagates it
            v = v[order]
            b = np.flatnonzero(good)
            lo, hi = self.starts[b] + (self.counts[b]-1)//2, self.starts[b] + self.counts[b]//2
            mid = np.where(lo == hi, v[lo], (v[lo] + v[hi]) / 2)
            if np.issubdtype(v.dtype, np.floating):
                mid = np.where(np.isnan(v[self.starts[b+1]-1]), np.nan, mid)
            out[b] = mid
        else:
            raise ValueError(f'Unknown bin statistic: {kind}')
        return out.reshape(self.shape)


def write_metadata(metadata: Dict[str, Any], path: Union[str, Path]) -> None:
    """Write a model's metadata.json with deeppot provenance stamped in.

    Adds ``deeppot_version``, ``deeppot_git_sha`` and ``saved_at`` alongside the
    model's own metadata. This repository deliberately keeps runs out of git, so a
    checkpoint's metadata file is the record of which code produced it. It replaces
    the old ``_old`` / ``_outdated`` / ``_olderest`` directory suffixes, and it is
    what a paper archive later pins.

    Extra keys are safe: every ``load`` classmethod reads metadata by key.
    """
    from datetime import datetime

    import deeppot

    payload = dict(metadata)
    payload.update(deeppot.provenance())
    payload["saved_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def warmup_cosine_restarts_schedule(
    init_value: float = 0.0,
    peak_value: float = 1e-4,
    warmup_steps: int = 1000,
    cycle_length: int = 10000,
    num_cycles: int = 3,
    decay_factor: float = 0.8,
    min_value_ratio: float = 0.1
):
    import jax.numpy as jnp
    """
    Create a learning rate schedule with multiple warmup-cosine cycles.

    Args:
        init_value: Initial learning rate (usually 0.0)
        peak_value: Peak learning rate for the first cycle
        warmup_steps: Steps for warmup in each cycle
        cycle_length: Total steps per cycle
        num_cycles: Number of cycles to run
        decay_factor: Factor to reduce peak_value each cycle (0.8 means 80% of previous)
        min_value_ratio: Minimum LR as ratio of peak_value in each cycle

    Returns:
        Schedule function that takes step and returns learning rate
    """

    def schedule_fn(step: int) -> float:
        # Determine which cycle we're in
        cycle_step = step % cycle_length
        cycle_num = step // cycle_length

        # Clamp cycle number to prevent going beyond num_cycles
        cycle_num = jnp.minimum(cycle_num, num_cycles - 1)

        # Calculate peak value for current cycle
        current_peak = peak_value * (decay_factor ** cycle_num)
        current_min = current_peak * min_value_ratio

        # Within cycle: warmup then cosine decay
        warmup_lr = init_value + (current_peak - init_value) * cycle_step / warmup_steps

        # Cosine decay phase
        decay_steps = cycle_length - warmup_steps
        decay_progress = (cycle_step - warmup_steps) / decay_steps
        cosine_lr = current_min + (current_peak - current_min) * 0.5 * (1 + jnp.cos(jnp.pi * decay_progress))

        # Choose based on position in cycle
        lr = jnp.where(cycle_step < warmup_steps, warmup_lr, cosine_lr)

        # After all cycles, maintain minimum learning rate
        final_lr = current_min
        return jnp.where(step < num_cycles * cycle_length, lr, final_lr)

    return schedule_fn


class TimeLogger:
    def __init__(self):
        self.times = {}
        self.start_times = {}  # Track start time for each key

    def start(self, key):
        if key not in self.times:
            self.times[key] = 0
        self.start_times[key] = time.time()

    def stop(self, key):
        if key not in self.start_times:
            raise ValueError(f"Timer for key '{key}' was not started")
        elapsed = time.time() - self.start_times[key]
        self.times[key] += elapsed
        del self.start_times[key]

    def get_duration(self, key, default_value=0.0):
        return self.times.get(key, default_value)


def save_theta(f, theta: ArrayLike, names, key: str = "theta", **dataset_kw):
    """Write per-star labels θ, shape (n, d), with their column names into the open h5 file `f`.

    θ are the extra conditioning variables (Fe/H, M_G, age, ...). They live beside `eta`,
    never inside it: `eta` stays (n, 6), and the names say which column is which.
    `dataset_kw` goes to `create_dataset` (e.g. compression).
    """
    theta = np.asarray(theta, dtype="f4")
    if theta.ndim == 1:
        theta = theta[:, None]
    names = [str(n) for n in names]
    if theta.ndim != 2 or theta.shape[1] != len(names):
        raise ValueError(f"theta of shape {theta.shape} does not match the names {names}")
    if len(set(names)) != len(names):
        raise ValueError(f"theta names must be distinct: {names}")
    ds = f.create_dataset(key, data=theta, **dataset_kw)
    ds.attrs["names"] = names
    return ds


def theta_names_in(f, key: str = "theta") -> list:
    """The column names of the θ stored in the h5 file `f`, open or a path ([] when it holds none)."""
    if isinstance(f, (str, Path)):
        with h5py.File(f, "r") as h:
            return theta_names_in(h, key)
    if key not in f:
        return []
    return [n.decode() if isinstance(n, bytes) else str(n) for n in f[key].attrs["names"]]


def read_theta(f, names, key: str = "theta") -> np.ndarray:
    """Columns `names` of the θ in the open h5 file `f`, in that order, as (n, len(names)) float32."""
    have = theta_names_in(f, key)
    if key in f and (f[key].ndim != 2 or len(have) != f[key].shape[1]
                     or len(set(have)) != len(have)):
        raise ValueError(f"{f.filename}:{key} has invalid theta columns {have}")
    missing = [n for n in names if n not in have]
    if missing:
        raise KeyError(f"theta columns {missing} not in {f.filename}:{key} (it has {have})")
    cols = [have.index(n) for n in names]
    return f[key][:][:, cols].astype("f4")


def category_columns(names, key: str):
    """The one-hot θ columns of the categorical label `key` among the θ column `names`: [(index, category)] for the
    columns named `<key>_<category>`, in column order. `populations.py` writes a population label so, as
    `pop_<population>`; a star's category is the column holding its 1."""
    prefix = f"{key}_"
    return [(i, n[len(prefix):]) for i, n in enumerate(names) if n.startswith(prefix) and len(n) > len(prefix)]


def load_training_data(
    fname: Union[str, Path],
    cut_attrs: bool = False,
    theta_names: Optional[list] = None,
) -> Tuple[Dict[str, ArrayLike], Dict[str, Any]]:
    """
    Loads in the training data, in the form of a (n, d)-dimensional numpy array
    where n is the number of datapoints and d the dimensionality. The attributes,
    specifying relevant metadata for the training data are also loaded in.

    In the case where a training and validation split have already been done,
    those are loaded in as well. (this is necessary when there are duplicate
    datapoints due to upsampling, usually in order to account for the non-
    uniformity of the selection function).

    Args:
        fname: File path to be loaded in. Specifies a hdf5 group.
        cut_attrs: Whether the data should be cut to obey the spatial
            extent specified by attrs. This is relevant when handling padded
            data (padding is done for helping flow training by avoiding sharp
            cut-offs).
        theta_names: The θ columns to load (see `save_theta`), in this order, into
            data['theta'] (n, d); attrs['theta_names'] records them. None or [] loads
            no θ, and the result is exactly what it was before θ existed.

    Returns:
        Tuple of (data dict, attrs dict). Data contains 'eta' and optionally
        'weights', 'theta', 'eta_train', 'eta_val', 'weights_train', 'weights_val',
        'theta_train', 'theta_val'.
    """
    _, ext = os.path.splitext(fname)
    attrs = None
    data = {}
    if ext in (".h5", ".hdf5"):
        with h5py.File(fname, "r") as f:
            attrs = dict(f["eta"].attrs.items())

            data["eta"] = f["eta"][:].astype("f4")
            if "weights" in f.keys():
                data["weights"] = f["weights"][:].astype("f4")

            # Check if the train-validation split has been passed
            if "eta_train" in f.keys() and "eta_val" in f.keys():
                print("Loaded in training and validation data")
                data["eta_train"] = f["eta_train"][:].astype("f4")
                data["eta_val"] = f["eta_val"][:].astype("f4")
            if "weights_train" in f.keys() and "weights_val" in f.keys():
                data["weights_train"] = f["weights_train"][:].astype("f4")
                data["weights_val"] = f["weights_val"][:].astype("f4")
            if theta_names:
                data["theta"] = read_theta(f, theta_names)
                if "eta_train" in data:
                    data["theta_train"] = read_theta(f, theta_names, "theta_train")
                    data["theta_val"] = read_theta(f, theta_names, "theta_val")

            if cut_attrs:
                if "weights" in data:
                    data["weights"] = data["weights"][get_index_of_points_inside_attrs(data["eta"], attrs)]
                if "weights_train" in data and "weights_val" in data:
                    data["weights_train"] = data["weights_train"][get_index_of_points_inside_attrs(data["eta_train"], attrs)]
                    data["weights_val"] = data["weights_val"][get_index_of_points_inside_attrs(data["eta_val"], attrs)]
                if "theta" in data:
                    data["theta"] = data["theta"][get_index_of_points_inside_attrs(data["eta"], attrs)]
                if "theta_train" in data:
                    data["theta_train"] = data["theta_train"][get_index_of_points_inside_attrs(data["eta_train"], attrs)]
                    data["theta_val"] = data["theta_val"][get_index_of_points_inside_attrs(data["eta_val"], attrs)]
                if "eta_train" in data and "eta_val" in data:
                    data["eta_train"] = data["eta_train"][get_index_of_points_inside_attrs(data["eta_train"], attrs)]
                    data["eta_val"] = data["eta_val"][get_index_of_points_inside_attrs(data["eta_val"], attrs)]
                data["eta"] = data["eta"][get_index_of_points_inside_attrs(data["eta"], attrs)]

            attrs["has_spatial_cut"] = True if attrs != {} else False
            attrs["n"] = len(data["eta"])
            if theta_names:
                attrs["theta_names"] = list(theta_names)
    elif ext == '.npz':
        if theta_names:
            raise ValueError(f"theta is read from .h5 files only, not {fname}")
        with np.load(fname) as d:
            data['eta'] = np.array(d["x"])
            data['weights'] = np.array(d["weights"], dtype=np.float32)
        attrs = {'has_spatial_cut': False, 'n': len(data['eta'])}
    else:
        raise ValueError(f'Unrecognized input file extension: "{ext}"')

    return data, attrs


def split_data(data, val_split=0.25):
    """Splits the data into training and validation sets: the first `val_split` of the rows
    are validation. 'eta' and 'weights' are split, and 'theta' with them when present."""
    n_total = data['eta'].shape[0]
    n_val = int(n_total * val_split)

    keys = ["eta", "weights"] + (["theta"] if "theta" in data else [])
    train_data = {k: data[k][n_val:] for k in keys}
    val_data = {k: data[k][:n_val] for k in keys}
    return train_data, val_data


# --- Evaluating a flow at many points ---
# A flow's log p is an adaptive ODE solve. At a point where the flow extrapolates badly (an
# empty region, an unseen θ) the solve can need more steps than any cap allows. With the
# flow's default `throw=True` that one point ends the process. These helpers instead cap the
# solve (`flow_vector_fields.with_solver_limits(..., throw=False)`), retry the slow rows at
# the full cap, and leave NaN where a row stalled.

# ODE step caps of `two_pass_logp`. The first pass uses the E-step's cap (the denoising
# driver's `ode_max_steps`); a point over it is solved again at the flow's own default cap.
FAST_MAX_STEPS = 2048
FULL_MAX_STEPS = 100000        # flow_vector_fields.VectorField.max_steps


def finite_rows(a) -> np.ndarray:
    """True for each row of `a`, of shape (n,) or (n, ...), whose entries are all finite."""
    a = np.asarray(a)
    return np.isfinite(a.reshape(len(a), -1)).all(axis=1)


def two_pass_logp(evaluate, x, batch_size, fast_cap=FAST_MAX_STEPS, full_cap=FULL_MAX_STEPS, max_slow=None):
    """log p of every row of `x`, with the ODE step cap raised only for the rows that need it.

    `evaluate(cap, xb)` returns log p of the rows `xb`, NaN where the solve reached `cap`.
    It may return several columns per row, (len(xb), k), such as log p and its gradient.
    A row with any entry that is not finite then counts as having reached the cap.

    Under vmap one stiff point holds its whole batch until the cap, so the first pass uses
    a low cap, and the rows over it are solved again together at `full_cap`. A row still
    not finite after that stalled. A first pass that finds more than `max_slow` rows over
    the cap stops there: a flow that stiff would hold every batch at the cap for hours.
    Returns (out float64, (len(x),) or (len(x), k), NaN for rows not evaluated; n_slow, rows
    over `fast_cap`; rate, first pass in rows/s after its first batch, which holds the
    compile; n_done, rows the first pass reached).
    """
    out = None
    t0, n_first, n_done, n_slow = None, 0, 0, 0
    for i in range(0, len(x), batch_size):
        res = np.asarray(evaluate(fast_cap, x[i:i + batch_size]), dtype=np.float64)
        if out is None:
            out = np.full((len(x),) + res.shape[1:], np.nan)
        out[i:i + batch_size] = res
        n_done = min(i + batch_size, len(x))
        n_slow += int((~finite_rows(res)).sum())
        if t0 is None:
            t0, n_first = time.perf_counter(), n_done
        if max_slow is not None and n_slow > max_slow:
            break
    if out is None:
        out = np.full(len(x), np.nan)
    rest = n_done - n_first
    rate = rest / (time.perf_counter() - t0) if rest > 0 else None
    if n_done < len(x):
        return out, n_slow, rate, n_done
    slow = np.flatnonzero(~finite_rows(out))
    for i in range(0, len(slow), batch_size):
        idx = slow[i:i + batch_size]
        out[idx] = np.asarray(evaluate(full_cap, x[idx]), dtype=np.float64)
    return out, n_slow, rate, n_done


def drop_nonfinite_rows(data: Dict[str, np.ndarray], max_frac: float, what: str = "points"):
    """`data` without the rows at which any of its arrays is not finite.

    Every array of `data` has the rows on its first axis. A fraction of such rows above
    `max_frac` raises: a few stalled ODE solves are dropped, a broken flow is not.
    """
    ok = np.all([finite_rows(v) for v in data.values()], axis=0)
    n_bad = int((~ok).sum())
    if n_bad == 0:
        return data
    frac = n_bad / len(ok)
    msg = f"{n_bad} of {len(ok)} {what} ({frac:.2e}) have non-finite values, where an ODE solve did not finish"
    if frac > max_frac:
        raise ValueError(f"{msg}: more than {max_frac:.0e}. The flow is too stiff there to use.")
    print(f"Dropping them: {msg}.")
    return {k: v[ok] for k, v in data.items()}


# --- Data Loading ---
def load_and_split_data(path: Path, val_split: float = 0.25):
    """Loads data, splits into train/validation, and converts to jax arrays."""
    print(f"Loading data from {path}...")
    data, attrs = load_training_data(path)
    return split_data(data, val_split)


def get_mask(l_, b, r, max_distance, hp=None):
    '''
    Returns if a point with coordinates l, b, r is inside the mask defined by max_distance.
    Max distance is a healpixel map indicating the maximal distance for each healpixel.
    '''
    from astropy_healpix import HEALPix
    from astropy import units as u
    if hp is None:
        nside = int((max_distance.shape[0]/12)**0.5)
        hp = HEALPix(nside=nside, order='nested')
    hpix_idx = hp.lonlat_to_healpix(l_*u.deg, b*u.deg)
    return max_distance[hpix_idx] > r, hp


def load_mask(fname):
    with h5py.File(fname, "r") as f:
        max_distance = f['max_distance'][:].astype('f4')
        nside = f['max_distance'].attrs['nside']
    return max_distance, nside


def mask_min_distance(fname):
    """The inner radius (kpc) a mask file may carry as the `min_distance` attribute of `max_distance`, else 0.

    A label-coverage mask needs one: near the Sun the [Fe/H] catalogue lacks the bright giants, a hole that
    an outer distance per pixel cannot describe. Every reader of a mask file applies it (`get_mask_eta`,
    `diagnostics.validity`)."""
    with h5py.File(fname, "r") as f:
        return float(f['max_distance'].attrs.get('min_distance', 0.))


def get_mask_eta(eta, fname_mask, hp=None, r_min=None, r_max=None):
    '''
    Returns if a point with coordinates l, b, r is inside the mask defined by max_distance.
    Max distance is a healpixel map indicating the maximal distance for each healpixel.
    A mask file with a `min_distance` attribute also excludes the points nearer than it.
    '''
    r = np.sum(eta[:, :3]**2, axis=1)**0.5
    if fname_mask is None:
        mask, hp = np.ones(len(eta), dtype=bool), None
    else:
        max_distance, nside = load_mask(fname_mask)

        l_ = np.arctan2(eta[:, 1], eta[:, 0]) * 180 / np.pi
        b = np.arcsin(eta[:, 2] / r) * 180 / np.pi
        mask, hp = get_mask(l_, b, r, max_distance, hp)
        r_in = mask_min_distance(fname_mask)
        if r_in > 0:
            mask = mask & (r > r_in)
    if r_min is not None:
        mask = mask & (r > r_min)
    if r_max is not None:
        mask = mask & (r < r_max)
    return mask, hp


def check_aligned_h5_rows(reference, member, keys):
    """Require matching datasets and row order in two open sample or gradient files."""
    for key in keys:
        if key not in reference and key not in member:
            continue
        if (key not in reference or key not in member
                or reference[key].shape != member[key].shape):
            raise ValueError(f"Unaligned {key} shape: {member.filename} vs {reference.filename}")
        for start in range(0, len(reference[key]), 131072):
            rows = slice(start, start + 131072)
            if not np.array_equal(reference[key][rows], member[key][rows], equal_nan=True):
                raise ValueError(f"Unaligned {key} rows in {member.filename}, block beginning {start}")


def load_flow_samples(fname, recalc_avg=None, attrs_to_cut_by=None, *, theta_names=None):
    """
    Loads in the flow samples from a file, and optionally recalculates the
    average flow from several different realizations of the flow. If
    attrs_to_cut_by is specified, eta is cut to only include points inside the
    volume of validity specified by attrs_to_cut_by. With theta_names, read the
    requested label columns in that order. An empty list reads only phase space
    and the other quantities. None reads all datasets in their stored order.
    """
    d = {}
    with h5py.File(fname, "r") as f:
        for k in f:
            if k != "theta" or theta_names is None:
                d[k] = f[k][:].astype("f4")
        if theta_names:
            d["theta"] = read_theta(f, theta_names)
            if len(d["theta"]) != len(d["eta"]):
                raise ValueError(f"{fname}: eta and theta need the same number of rows")

    if recalc_avg == "mean":
        d["df_deta"] = clipped_vector_mean(d["df_deta_indiv"])
        if "probs_indiv" in d:
            d["probs"] = clipped_vector_mean(d["probs_indiv"])
    elif recalc_avg == "median":
        d["df_deta"] = np.median(d["df_deta_indiv"], axis=0)
        if "probs_indiv" in d:
            d["probs"] = np.median(d["probs_indiv"])

    if attrs_to_cut_by is not None:
        # Cuts eta based on attrs
        idx = get_index_of_points_inside_attrs(d["eta"], attrs_to_cut_by)

        d["df_deta"] = d["df_deta"][idx]
        d["eta"] = d["eta"][idx]
        if "probs" in d:
            d["probs"] = d["probs"][idx]
        if "theta" in d:
            d["theta"] = d["theta"][idx]

    return d


_BATCHED = {}


def _batched(name):
    """The jitted, vmapped per-point evaluation `name`, built once per process.

    jit sits outside vmap and the function object is reused, so a batch shape compiles once for every model of one
    architecture. A vmap of a jitted function, rebuilt per call (the old shape), recompiled on every batch: 37 s for
    400k densities that now take 0.2 s, results equal to float32 rounding."""
    if name not in _BATCHED:
        import jax
        import jax.numpy as jnp
        import equinox as eqx
        if name == 'phi':
            def one(f, x):
                return f(x), jax.grad(f)(x), jnp.trace(jax.hessian(f)(x))
            axes = (None, 0)
        elif name == 'selfn':
            def one(f, x):
                value, grad = jax.value_and_grad(f)(x)
                return jnp.exp(value), grad
            axes = (None, 0)
        elif name == 'selfn_theta':
            def one(f, x, th):
                value, grad = jax.value_and_grad(lambda y: f(y, th))(x)
                return jnp.exp(value), grad
            axes = (None, 0, 0)
        else:
            raise KeyError(name)
        _BATCHED[name] = eqx.filter_jit(jax.vmap(one, in_axes=axes))
    return _BATCHED[name]


def _evaluate_batches(name, model, arrays, batch_size, disable_tqdm, description):
    """Evaluate `_batched(name)` over the rows of `arrays` in batches padded to batch_size by repeating the last row,
    so one shape compiles once per process; the padded rows are dropped."""
    fn = _batched(name)
    outputs = []
    for i in (pbar := tqdm(range(0, len(arrays[0]), batch_size), disable=disable_tqdm)):
        chunk = [np.asarray(a[i: i + batch_size]) for a in arrays]
        n = len(chunk[0])
        if n < batch_size:
            chunk = [np.concatenate([c, np.repeat(c[-1:], batch_size-n, axis=0)]) for c in chunk]
        outputs.append([np.asarray(o)[:n] for o in fn(model, *chunk)])
        pbar.set_description(description)
    return [np.concatenate(z) for z in zip(*outputs)]


def get_phi_values(
    phi_model: Any,
    q_eval: ArrayLike,
    batch_size: int = 131072,
    fname: Optional[Union[str, Path]] = None,
    disable_tqdm: bool = False,
    convert_rho_to_msunpc3: bool = True
) -> Tuple[ArrayLike, ArrayLike, ArrayLike]:
    """
    Calculate the potential, acceleration and density implied by the
    differentiable model of the potential. If specified, the results are saved to a file
    in a subdirectory of fig_dir, named data.
    Currently, the spatial dimension is expected to be in units of kpc
    and velocity dimension 100 km/s. By default, the conversion factor for rho
    is chosen for it to return density in M_sun/pc^3. Acceleration is in units of
    (100 km/s)^2/kpc

    Args:
        phi_model: The model of the potential to be used.
        q_eval: An array of shape (n, 3) specifying where to evaluate the potential.
        batch_size: The batch size to be used when evaluating the model.
        fname: The name of the file where the data is to be saved.
        disable_tqdm: Whether to disable the tqdm progress bar.
        convert_rho_to_msunpc3: Whether to convert the density to M_sun/pc^3.

    Returns:
        Tuple of (phis, accs, rhos) arrays.
    """
    # If phi_model is an instance of class PotentialModel, then extract the phi function
    if hasattr(phi_model, 'phi_model'):
        phi_model = phi_model.phi_model

    n0 = len(q_eval)

    if fname is not None:
        fname = Path(fname)
        # Append the number of datapoints at the end of the file name
        fname = fname.with_name(f"{fname.stem}_{n0}{'.npz'}")

    if fname is None or (fname is not None and not fname.exists()):
        if convert_rho_to_msunpc3:
            rho_conv = 2.325  # (100 km/s)^2/kpc^2 in units of M_sun/pc^3
        else:
            rho_conv = 1.0

        phis, dphi_dq, d2phi_dq2 = _evaluate_batches('phi', phi_model, [q_eval], batch_size, disable_tqdm,
                                                     "Calculating model values")
        rhos = rho_conv*d2phi_dq2/(4*np.pi)  # [M_Sun/pc^3]
        accs = -dphi_dq  # [(100 km/s)^2/kpc]
        if fname is not None:
            # Make sure save_path directory exists
            fname.parent.mkdir(parents=True, exist_ok=True)
            np.savez(fname, phi=phis, acc=accs, rho=rhos)
    else:
        npzfile = np.load(fname)
        rhos = npzfile['rho']
        accs = npzfile['acc']
        phis = npzfile['phi']

    return phis, accs, rhos


def get_selfn_values(selfn_model, q_eval,
                     batch_size=131072,
                     fname=None,
                     disable_tqdm=False,
                     theta=None):
    """
    Calculate the selection function and its gradients implied by the model.
    If specified, the results are saved to a file in a subdirectory of fig_dir,
    named data.
    Currently, the spatial dimension is expected to be in units of kpc
    and velocity dimension 100 km/s.

    Parameters:
        selfn_model (eqx.Module): The model of the selection function to be used.
        q_eval (np.ndarray): An array of shape (n, 3) specifying where to evaluate the selection function
        fname (str): The name of the file where the data is to be saved
        batch_size (int): The batch size to be used when evaluating the model
        disable_tqdm (bool): Whether to disable the tqdm progress bar
        theta (np.ndarray): (n, d) labels for a model of ln n(x, θ): the values are
            ln n at (q, θ) and the gradient is d/dq at fixed θ. None for a model of x alone.
    """
    # If selfn_model is an instance of class with log_selection_function_model, extract it
    if hasattr(selfn_model, 'log_selection_function_model'):
        selfn_model = selfn_model.log_selection_function_model
    if theta is not None:
        theta = np.asarray(theta, dtype="f4").reshape(len(q_eval), -1)

    n0 = len(q_eval)

    if fname is not None:
        fname = Path(fname)
        # Append the number of datapoints at the end of the file name
        tag = "" if theta is None else "_theta" + hashlib.md5(np.ascontiguousarray(theta)).hexdigest()[:8]
        fname = fname.with_name(f"{fname.stem}_{n0}{tag}{'.npz'}")

    if fname is None or (fname is not None and not fname.exists()):
        selfns, grads = _evaluate_batches('selfn' if theta is None else 'selfn_theta', selfn_model,
                                          [q_eval] if theta is None else [q_eval, theta], batch_size, disable_tqdm,
                                          "Calculating selfn values")
        if fname is not None:
            # Make sure save_path directory exists
            fname.parent.mkdir(parents=True, exist_ok=True)
            np.savez(fname, selfn=selfns, grad=grads)
    else:
        npzfile = np.load(fname)
        selfns = npzfile['selfn']
        grads = npzfile['grad']

    return selfns, grads


def get_n_values(selfn_model, q_eval,
                 batch_size=131072,
                 fname=None,
                 disable_tqdm=False,
                 theta=None):
    """
    Calculates the n(x) implied by the selfn_model and its gradients.
    selfn_model and Phi must have been trained with the --potential-ignore-nobs flag,
    i.e. by only fitting with p(v | x) and not n(x). In that case, selfn_model is a 
    proxy for n(x) via the relation n(x) \propto 1 / selfn(x).
    selfn_model is used that it's a proxy for n(x) due to the way it's set up

    Parameters:
        selfn_model (eqx.Module): The model of the selection function to be used.
        q_eval (np.ndarray): An array of shape (n, 3) specifying where to evaluate the selection function
        fname (str): The name of the file where the data is to be saved
        batch_size (int): The batch size to be used when evaluating the model
        disable_tqdm (bool): Whether to disable the tqdm progress bar
        theta (np.ndarray): (n, d) labels for a model of n(x | θ); see `get_selfn_values`.
            Such an n is fixed only up to a factor c(θ), so compare it at one θ at a time.
    """
    selfns, grads = get_selfn_values(selfn_model, q_eval,
                                     batch_size=batch_size,
                                     fname=fname,
                                     disable_tqdm=disable_tqdm,
                                     theta=theta)

    n_vals = 1 / selfns
    dlog_selfn_dq = grads
    dn_dq = -n_vals[:, None] * dlog_selfn_dq

    return n_vals, dn_dq


def tracer_reference(models, valid, options=None, theta=None, cache=None):
    """Per-model median n on the shared valid uniform inner-reference grid."""
    options = options or {}
    ref = inner_sphere_grid(options.get('radius', .2), options.get('spacing', .02), options.get('center', (0, 0, 0)))
    ref = ref[valid(ref)]
    if len(ref) < 32:
        raise ValueError('Insufficient valid inner-reference support: a mask with an inner radius '
                         '(min_distance) needs plots.n_normalization.radius beyond it')
    cached = (cache or {}).get('n_reference')
    if cached is not None and np.array_equal(cached[0], ref):
        values = cached[1]
    else:
        th = None if theta is None else np.broadcast_to(theta, (len(ref), len(theta)))
        values = np.asarray([get_n_values(m, ref, theta=th, disable_tqdm=True)[0] for m in models])
        if cache is not None:
            cache['n_reference'] = (ref, values)
    good = np.all(np.isfinite(values) & (values > 0), axis=0)
    if good.sum() < 32:
        raise ValueError('Insufficient positive inner-reference density')
    return np.median(values[:, good], axis=1), ref[good]


def clipped_vector_mean(v_samp, clip_threshold=5, rounds=5, **kwargs):
    """
    Antiquated function, this is used for multiple flow samples
    """
    n_samp, n_point, n_dim = v_samp.shape

    # Mean vector: shape = (point, dim)
    v_mean = np.mean(v_samp, axis=0)

    for i in range(rounds):
        # Difference from mean: shape = (sample, point)
        dv_samp = np.linalg.norm(v_samp - v_mean[None], axis=2)
        # Identify outliers: shape = (sample, point)
        idx = dv_samp > clip_threshold * np.median(dv_samp, axis=0)[None]
        # Construct masked array with outliers masked
        mask_bad = np.repeat(np.reshape(idx, idx.shape + (1,)), n_dim, axis=2)
        v_samp_ma = np.ma.masked_array(v_samp, mask=mask_bad)
        # Take mean of masked array
        v_mean = np.ma.mean(v_samp_ma, axis=0)

    return v_mean


def plot_loss(loss_history, fname, final_train_loss=None, final_val_loss=None, share_loss_axis=True, w=10):
    # Save loss curve
    fig, axs = plt.subplots(2, 1, figsize=(8, 6), layout='compressed')

    def moving_average(x, w):
        ret = np.convolve(x, np.ones(w), 'valid') / w
        # Pad both sides with zeros
        pad_left = (w - 1) // 2
        pad_right = w - 1 - pad_left
        return np.pad(ret, (pad_left, pad_right), mode='edge')
    if final_train_loss is None:
        final_train_loss = loss_history["train"][-1]
    if final_val_loss is None:
        final_val_loss = loss_history["val"][-1]

    if len(loss_history["train"]) < w:
        w = 1
        print(f"not enough values in loss_history to apply smoothing with w={w}, setting w=1")

    alpha = 0.8
    for i, ax in enumerate(axs):
        x = np.arange(len(loss_history["train"])) + 0.5
        ax.plot(x, moving_average(loss_history["train"], w), label="Train Loss", alpha=alpha)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train loss")
        # Also plot lr_history on the sample plot but with secondary y-axis
        if "lr" in loss_history:
            ax2 = ax.twinx()
            ax2.plot(x, loss_history["lr"], label="Learning Rate", color='grey', linestyle='--', alpha=0.4)
            #ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1e'))
            ax2.legend(loc='upper center', frameon=False)
            ax2.tick_params(axis='y', which='both', left=False, right=False)
            ax2.set_yticklabels([])
            #ax2.set_ylabel('Learning rate')
        if not share_loss_axis:
            ax3 = ax.twinx()
            ax3.plot(x, moving_average(loss_history["val"], w), label="Validation Loss", color='tab:orange', alpha=alpha)
            ax3.set_ylabel('Validation loss')
            ax3.legend(loc=(0.7, 0.85), frameon=False)
        else:
            ax.plot(x, moving_average(loss_history["val"], w), label="Validation Loss", color='tab:orange', alpha=alpha)
            ax.set_ylabel("Loss")

        ax.legend(loc=(0.7, 0.75), frameon=False)
        ax.grid(True)

        if i == 1:
            lims_train = np.percentile(loss_history["train"], [5, 95])
            lims_val = np.percentile(loss_history["val"], [5, 95])
            if not share_loss_axis:
                ax.set_ylim(lims_train)
                ax3.set_ylim(lims_val)
            else:
                ax.set_ylim((min(lims_train[0], lims_val[0]), max(lims_train[1], lims_val[1])))

    if final_val_loss is not None:
        axs[0].set_title(f"Final Val Loss: {final_val_loss}. Smoothing w={w} epochs.")
    if final_train_loss is not None:
        axs[1].set_title(f"Final Train Loss: {final_train_loss}")
    # Set ylim for second axis to be 95% percentile of the loss values
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved loss plot to {fname}")


def save_loss_history(
    fname,
    loss_history,
    val_loss_history=None,
    lr_history=None,
    loss_noreg_history=None,
    val_loss_noreg_history=None,
):
    data = {"loss": loss_history}
    if val_loss_history is not None:
        data["validation_loss"] = val_loss_history
    if lr_history is not None:
        data["learning_rate"] = lr_history
    if loss_noreg_history is not None:
        data["loss_noreg"] = loss_noreg_history
    if val_loss_noreg_history is not None:
        data["validation_loss_noreg"] = val_loss_noreg_history

    pd.DataFrame(data).to_csv(fname, index=False, float_format="%.12e")


def append_to_potential_params_history(phi, fs, potential_params_hist={}):
    """
    Append the current values of the potential parameters to the history.
    """
    parameters_to_check = [
        ("omega", "_omega"),
        ("u_y0", "_u_y"),
        ("u_x0", "_u_x"),
        ("u_z0", "_u_z"),
        ("mn1_amp", "_mn1_logamp"),
        ("mn1_a", "_mn1_loga"),
        ("mn1_b", "_mn1_logb"),
        ("mn2_amp", "_mn2_logamp"),
        ("mn2_a", "_mn2_loga"),
        ("mn2_b", "_mn2_logb"),
        ("mn3_amp", "_mn3_logamp"),
        ("mn3_a", "_mn3_loga"),
        ("mn3_b", "_mn3_logb"),
        ("halo_amp", "_halo_logamp"),
        ("halo_a", "_halo_loga"),
        ("bulge_amp", "_bulge_logamp"),
        ("bulge_rcut", "_bulge_logrcut"),
        ("bulge_alpha", "_bulge_alpha"),
        ("dz", "_dz"),
        ("fourier_A0", "_A"),
        ("fourier_B0", "_B"),
        ("fourier_C", "_C"),
    ]

    for param_name, attr in parameters_to_check:
        value = None
        if hasattr(fs, attr):
            value = getattr(fs, attr).numpy()
        if hasattr(phi, attr):
            value = getattr(phi, attr).numpy()
        if value is not None:
            if param_name not in potential_params_hist:
                potential_params_hist[param_name] = []
            if "log" in attr:
                value = np.exp(value)
            if type(value) is np.ndarray:
                potential_params_hist[param_name].append(value[0])
            else:
                potential_params_hist[param_name].append(value)

    return potential_params_hist


def save_potential_params_history(fname, potential_params_hist, lr_history=None):
    """
    Save the history of the potential parameters to a CSV file for later analysis.
    """
    df = pd.DataFrame(dict(potential_params_hist, lr_hist=lr_history))
    df.to_csv(fname, index=False, float_format="%.8e")


def load_potential_params(fname, remove_lr=False):
    """
    Load the history of the potential parameters from a CSV file.
    """
    df = pd.read_csv(fname)
    if remove_lr:
        df = df.drop(columns=["lr_hist"])
    return df.to_dict("list")


def load_params(fname):
    if fname is not None:
        with open(fname, "r") as f:
            return json.load(f)


def load_loss_history(fname):
    df = pd.read_csv(fname)
    train_loss_history = list(df["loss"].values)
    val_loss_history = (
        list(df["validation_loss"].values) if "validation_loss" in df.columns else None
    )
    lr_history = (
        list(df["learning_rate"].values) if "learning_rate" in df.columns else None
    )
    train_loss_noreg_history = (
        list(df["loss_noreg"].values) if "loss_noreg" in df.columns else None
    )
    val_loss_noreg_history = (
        list(df["validation_loss_noreg"].values)
        if "validation_loss_noreg" in df.columns
        else None
    )

    return (
        train_loss_history,
        val_loss_history,
        lr_history,
        train_loss_noreg_history,
        val_loss_noreg_history,
    )


def plot_corr(
    ax,
    x,
    y,
    x_lim=None,
    d_max=None,
    bins=(50, 31),
    pct=(16, 50, 84),
    normalization="balanced",
):
    if x_lim is None:
        x_min, x_max = np.min(x), np.max(x)
        # w = x_max - x_min
        xlim = (x_min, x_max)
    else:
        xlim = x_lim

    if d_max is None:
        dmax = 1.2 * np.percentile(np.abs(y - x), 99.9)
    else:
        dmax = d_max
    dlim = (-dmax, dmax)

    d = y - x
    n, x_edges, _ = np.histogram2d(x, d, range=(xlim, dlim), bins=bins)

    if normalization is None:
        norm = np.ones(n.shape[0])
    elif normalization == "sum":
        norm = np.sum(n, axis=1) + 1.0e-10
    elif normalization == "max":
        norm = np.max(n, axis=1) + 1.0e-10
    elif normalization == "balanced":
        norm0 = np.sum(n, axis=1)
        norm1 = np.max(n, axis=1)
        norm = np.sqrt(norm0 * norm1) + 1.0e-10
    else:
        raise ValueError(f'Unrecognized normalization: "{normalization}"')
    n /= norm[:, None]

    # n = n**gamma

    ax.imshow(
        n.T,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=xlim + dlim,
        cmap="binary",
    )
    ax.plot(xlim, [0.0, 0.0], c="b", alpha=0.2, lw=1)

    if len(pct):
        x_pct = np.empty((3, len(x_edges) - 1))
        for i, (x0, x1) in enumerate(zip(x_edges[:-1], x_edges[1:])):
            idx = (x > x0) & (x < x1)
            if np.any(idx):
                x_pct[:, i] = np.percentile(d[idx], pct)
            else:
                x_pct[:, i] = np.nan

        for i, x_env in enumerate(x_pct):
            ax.step(x_edges, np.hstack([x_env[0], x_env]), c="cyan", alpha=0.5)

    ax.set_xlim(xlim)
    ax.set_ylim(dlim)


def hist2d_mean(ax, x, y, c, vmin=None, vmax=None, cmap=None, bins=10, range=None):
    kw = dict(bins=bins, range=range, density=False)
    nc, xedges, yedges = np.histogram2d(x, y, weights=c, **kw)
    n, _, _ = np.histogram2d(x, y, **kw)
    img = nc / n

    extent = (xedges[0], xedges[-1], yedges[0], yedges[-1])

    im = ax.imshow(
        img.T,
        extent=extent,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
    )

    return im


def data_fingerprint(fname: Union[str, Path]) -> str:
    """Cheap identity string for a training set: row count plus a hash of a subsample.

    Useful for guarding anything that caches or accumulates results keyed to a dataset --
    an Optuna study being the motivating case. Optuna resumes from its sqlite db across
    restarts, which is what you want, but silently keeps resuming after the data is
    regenerated, which is not: objective values scored on different datasets are not
    comparable, and mixing them corrupts the search with no visible symptom.

    Strided rather than hashing every row, so it stays cheap on large files. That makes
    it an identity check, not a cryptographic one -- it catches regenerated or swapped
    data, not adversarial collisions.
    """
    with h5py.File(str(fname), "r") as f:
        n = f["eta"].shape[0]
        stride = max(1, n // 1000)
        h = hashlib.md5(np.ascontiguousarray(f["eta"][::stride]))
        # θ, when the file has it, is part of the data (a file without θ hashes as it always did).
        if "theta" in f:
            h.update(np.ascontiguousarray(f["theta"][::stride]))
            h.update(json.dumps(theta_names_in(f)).encode())
        digest = h.hexdigest()[:12]
    return f"n={n}:{digest}"


def projected_training_seconds(segment_epoch_seconds, seconds_before, epochs_done, n_epochs):
    """Projected total training time of a run in seconds, or None if it is too early to say.

    The trainers' timeouts use this. `segment_epoch_seconds` are the epoch times of the current
    process. Its first epoch holds the JIT compile, so the rate comes from the epochs after it,
    and two of those are needed. `seconds_before` is the time spent in earlier processes of a
    resumed run. A rate taken from tqdm or from the elapsed time includes the compile. A
    ResNet potential compiles for ~45 s and then trains at ~1 s per epoch, so such a rate
    projects hours and stops the trial a few epochs in (9 of 72 potential trials in the 64k
    scaling search).
    """
    if len(segment_epoch_seconds) < 3:
        return None
    steady = float(np.median(segment_epoch_seconds[1:]))
    return seconds_before + float(np.sum(segment_epoch_seconds)) + (n_epochs - epochs_done) * steady


def wrap_delta_deg(delta_deg: ArrayLike) -> ArrayLike:
    """Wrap an angular difference to (-180, 180].

    Longitude is periodic, so ``l - l_center`` must never be compared directly: a star
    at l = 359 deg is 2 deg from a cone centred on l = 1 deg, not 358 deg. This is the
    standard trap when a footprint straddles the Galactic centre.

    Relies on Python's ``%`` returning a non-negative remainder, which makes it correct
    for negative differences too::

        wrap_delta_deg(358.0)   ->   -2.0
        wrap_delta_deg(-358.0)  ->    2.0
    """
    return (np.asarray(delta_deg, dtype=float) + 180.0) % 360.0 - 180.0


def galactic_lon_lat(
    eta: ArrayLike,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Heliocentric Galactic longitude, latitude (deg) and radius from phase-space points.

    Columns 0-2 of ``eta`` are heliocentric Galactic Cartesian positions, so l and b
    follow directly from the direction of (x, y, z).

    Longitude is returned in (-180, 180], matching the ``phi`` convention of
    :func:`calc_coords` rather than the [0, 360) convention astropy uses. Compare
    longitudes through :func:`wrap_delta_deg` and the choice of branch stops mattering.

    Points exactly at the origin get l = b = 0 rather than NaN: the direction is
    undefined there, but such a point is unambiguously inside any cone containing the
    origin, so this keeps the mask well behaved.
    """
    eta = np.asarray(eta)
    x = eta[:, 0] - origin[0]
    y = eta[:, 1] - origin[1]
    z = eta[:, 2] - origin[2]
    r = np.sqrt(x * x + y * y + z * z)
    with np.errstate(invalid="ignore", divide="ignore"):
        sin_b = np.where(r > 0, z / r, 0.0)
    b_deg = np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))
    l_deg = np.degrees(np.arctan2(y, x))
    return l_deg, b_deg, r


def exponential_taper(
    x: ArrayLike, scale: float = 1.0, offset: float = 1.0
) -> ArrayLike:
    """Flat at 1 up to ``offset``, then a Gaussian rolloff of width ``scale``.

    The value and first derivative are continuous at ``offset`` (the Gaussian has zero
    slope at its peak), which is what a flow needs from a boundary taper.

    This is the taper used to build the 1 kpc and 4 kpc Gaia DR3 datasets.
    """
    x = np.asarray(x, dtype=float)
    ret = np.exp(-((x - offset) ** 2) / (2.0 * scale**2))
    ret = np.where(x < offset, 1.0, ret)
    return np.where(x < 0, 0.0, ret)


def cap_weight(
    weight: ArrayLike,
    min_weight: float = 0.1,
    rng_seed: int = 42,
    verbose: bool = True,
) -> ArrayLike:
    """Bound the weight range by stochastically thinning the low-weight tail.

    A taper produces an arbitrarily long tail of near-zero weights. Rather than keep
    those stars at negligible weight -- which costs training time and widens the weight
    dynamic range -- each is dropped with probability ``1 - w/min_weight`` and survivors
    are promoted to ``min_weight``. The expected total weight is preserved, so the
    density the flow sees is unchanged; only the sampling noise in the tail increases.

    Stars that arrive with zero weight are outside the volume entirely, not thinned, and
    are reported separately -- this matters when the input is a whole parent catalogue
    rather than a pre-selected region.

    Returns a copy; the input is not modified.
    """
    weight = np.array(weight, dtype=float, copy=True)
    outside = weight <= 0.0

    idx = weight < min_weight
    reject_p = np.zeros(len(weight))
    reject_p[idx] = 1.0 - weight[idx] / min_weight
    weight[idx] = min_weight
    rng = np.random.default_rng(rng_seed)
    reject_idx = rng.random(len(weight)) < reject_p
    weight[reject_idx] = 0.0

    if verbose:
        n_thinned = int(np.sum(reject_idx & ~outside))
        n_candidates = int(np.sum(~outside))
        print(
            f"cap_weight: thinned {n_thinned:,} of {n_candidates:,} in-volume sources "
            f"(weight < {min_weight}); {int(outside.sum()):,} were already outside"
        )
    return weight


def _coef_for(coef: Union[float, Dict[str, float]], axis: str) -> float:
    """Resolve a per-axis taper coefficient from a scalar or a {'r','l','b'} dict."""
    if isinstance(coef, dict):
        return float(coef.get(axis, 0.0))
    return float(coef)


def get_padded_dataset_weight(
    eta: ArrayLike,
    attrs: Dict[str, Any],
    coef: Union[float, Dict[str, float]] = 0.1,
    min_weight: float = 0.1,
    rng_seed: int = 42,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> ArrayLike:
    """Weights that fall smoothly from 1 inside the nominal volume to 0 past the pad.

    Normalizing flows fit hard boundaries badly: a sharp cut-off in the training sample
    shows up as ringing and biased density near the edge, and the bias reaches inward
    over roughly the flow's resolution scale. The fix used throughout this project is to
    select a slightly larger volume than you intend to use and taper the excess, so the
    flow sees a soft edge while everything downstream still evaluates inside the nominal
    volume that ``attrs`` declares.

    Generalises the radial-only taper of the spherical datasets to the angular
    axes of a cone. Each axis gets its own :func:`exponential_taper` with
    ``scale = coef * extent`` and ``offset = scale / 2``; the per-axis factors multiply,
    so corners -- the least constrained regions -- are suppressed fastest. The result is
    passed through :func:`cap_weight`.

    Supported ``volume_type``: ``"sphere"`` (tapers r) and ``"cone"`` (tapers r, l, b).
    Multiply the result into any existing weights (e.g. a selection-function
    correction) rather than overwriting them.
    """
    eta = np.asarray(eta)
    l_deg, b_deg, r = galactic_lon_lat(eta, origin=origin)
    factors = []

    def _axis(excess: ArrayLike, extent: float, axis: str) -> None:
        scale = _coef_for(coef, axis) * float(extent)
        if scale <= 0:
            return
        factors.append(
            exponential_taper(np.maximum(excess, 0.0), scale=scale, offset=0.5 * scale)
        )

    if "r_out" in attrs:
        _axis(r - float(attrs["r_out"]), float(attrs["r_out"]), "r")

    if attrs.get("volume_type") == "cone":
        dl = np.abs(wrap_delta_deg(l_deg - float(attrs["l_center"])))
        db = np.abs(b_deg - float(attrs["b_center"]))
        _axis(dl - float(attrs["l_halfwidth"]), float(attrs["l_halfwidth"]), "l")
        _axis(db - float(attrs["b_halfwidth"]), float(attrs["b_halfwidth"]), "b")

    if not factors:
        return np.ones(len(eta))

    weight = np.prod(np.stack(factors, axis=0), axis=0)
    return cap_weight(weight, min_weight=min_weight, rng_seed=rng_seed)


def get_index_of_points_inside_attrs(
    eta: ArrayLike,
    attrs: Dict[str, Any],
    r: Optional[ArrayLike] = None,
    R: Optional[ArrayLike] = None,
    z: Optional[ArrayLike] = None
) -> BoolArrayLike:
    """
    Attrs defines a volume, the inside of which is considered fully complete and is used for training the potential.
    This function returns the index of points which lie inside the volume defined by attrs.

    Args:
        eta: Array of shape (n, d) with at least 3 columns for x, y, z coordinates.
        attrs: Dictionary defining the volume. If empty, returns all True.
        r: Optional precomputed spherical radius.
        R: Optional precomputed cylindrical radius.
        z: Optional precomputed height coordinate.

    Returns:
        Boolean index array of shape (n,).
    """
    # Don't perform a cut if there are no attrs
    if not attrs:
        return np.ones(len(eta), dtype=bool)

    if r is None or R is None or z is None:
        r = np.sum(eta[:, :3] ** 2, axis=1) ** 0.5
        R = np.sum(eta[:, :2] ** 2, axis=1) ** 0.5
        z = eta[:, 2]
    if "volume_type" not in attrs or attrs["volume_type"] == "sphere":
        if "r_out" in attrs:
            r_out = attrs["r_out"]
        else:
            r_out = 1 / attrs["parallax_min"]
        if "r_in" in attrs:
            r_in = attrs["r_in"]
        else:
            r_in = 0
        idx = (r >= r_in) & (r <= r_out)
    elif attrs["volume_type"] == "cylinder":
        R_out, H_out = attrs["R_out"], attrs["H_out"]
        if "r_in" in attrs:
            r_in = attrs["r_in"]
            idx = (r >= r_in) & (R <= R_out) & (np.abs(z) <= H_out)
        if ("R_in" in attrs) and ("H_in" in attrs):
            R_in, H_in = attrs["R_in"], attrs["H_in"]
            idx = (
                ((R >= R_in) | (np.abs(z) >= H_in))
                & (R <= R_out)
                & (np.abs(z) <= H_out)
            )
    elif attrs["volume_type"] == "cone":
        # A longitude/latitude box in direction, times a radial shell: the pencil-beam
        # subvolume used by the denoising test cases. Required keys are l_center,
        # b_center, l_halfwidth, b_halfwidth and r_out; r_in defaults to 0.
        #
        # Longitude differences go through wrap_delta_deg so a cone straddling
        # l = 0 / 360 works; latitude needs no wrapping since b is in [-90, 90].
        l_deg, b_deg, _ = galactic_lon_lat(eta)
        dl = np.abs(wrap_delta_deg(l_deg - float(attrs["l_center"])))
        db = np.abs(b_deg - float(attrs["b_center"]))
        idx = (
            (r >= float(attrs.get("r_in", 0.0)))
            & (r <= float(attrs["r_out"]))
            & (dl <= float(attrs["l_halfwidth"]))
            & (db <= float(attrs["b_halfwidth"]))
        )
    else:
        raise ValueError(
            f"Unknown volume_type {attrs['volume_type']!r}; "
            "expected 'sphere', 'cylinder' or 'cone'."
        )
    return idx


DEFAULT_Z_SUN = 0.0208  # kpc above the Galactic plane


def calc_coords(
    eta: ArrayLike,
    spherical_origin: Tuple[float, float, float] = (0, 0, 0),
    cylindrical_origin: Tuple[float, float, float] = (0, 0, 0),
    spherical_vel_origin: Tuple[float, float, float] = (0, 0, 0),
    cylindrical_vel_origin: Tuple[float, float, float] = (0, 0, 0),
    vector_field: Optional[ArrayLike] = None
) -> Dict[str, ArrayLike]:
    """Calculate components in different coordinate systems.

    If a vector field is specified, then the function returns the components of the
    vector field in Cartesian, Spherical, and Cylindrical coordinates. This assumes
    that the positions of the vector field values are specified by eta (eta is in Cartesian).
    If vector_field is None, then the function returns the coordinates of eta in different
    coordinate systems.

    Args:
        eta: Phase space coordinates in Cartesian, shape (n, 6).
        spherical_origin: Origin for spherical coordinate system.
        cylindrical_origin: Origin for cylindrical coordinate system.
        spherical_vel_origin: Velocity origin for spherical coordinate system.
        cylindrical_vel_origin: Velocity origin for cylindrical coordinate system.
        vector_field: Optional vector field to transform, shape (n, 3).

    Returns:
        Dictionary with coordinate components:
        - Cartesian: x, y, z, vx, vy, vz
        - Spherical: r, cos(theta), phi, v_radial, v_theta
        - Cylindrical: cylR, cylz, cylphi, cylvR, cylvz, cylvT
    """
    def dot(a, b):
        # a and b are of shape (n, 3)
        return np.sum(a*b, axis=1)

    sph_x0 = np.array(spherical_origin)
    cyl_x0 = np.array(cylindrical_origin)
    sph_v0 = np.array(spherical_vel_origin)
    cyl_v0 = np.array(cylindrical_vel_origin)

    if vector_field is not None:
        # Cartesian
        zeros = np.zeros((len(eta), 1))
        cart = {
            "x": vector_field[:,0],
            "y": vector_field[:,1],
            "z": vector_field[:,2],
        }

        # Cylindrical
        x, y, z = np.split(eta[:,:3] - cyl_x0, 3, axis=1)
        R = (x**2 + y**2)**0.5
        e_cyl_R = np.concatenate([x, y, zeros], axis=1)/R
        e_cyl_z = np.concatenate([zeros, zeros, np.ones((len(x), 1))], axis=1)
        e_cyl_phi = np.concatenate([-y, x, zeros], axis=1)/R
        cyl = {
            "cylR": dot(e_cyl_R, vector_field),
            "cylz": dot(e_cyl_z, vector_field),
            "cylphi": dot(e_cyl_phi, vector_field),
        }

        # Spherical
        x, y, z = np.split(eta[:,:3] - sph_x0, 3, axis=1)
        R = (x**2 + y**2)**0.5
        r = (x**2 + y**2 + z**2)**0.5
        e_sph_r = np.concatenate([x, y, z], axis=1)/r
        e_sph_th = np.concatenate([x*z, y*z, -R**2], axis=1)/r/R
        e_sph_phi = np.concatenate([-y, x, zeros], axis=1)/R
        sph = {
            "sphR": dot(e_sph_r, vector_field),
            "sphth": np.nan_to_num(dot(e_sph_th, vector_field)),
            "sphphi": dot(e_sph_phi, vector_field),
        }
    else:
        # Cartesian
        x = eta[:, 0] - sph_x0[0]
        y = eta[:, 1] - sph_x0[1]
        z = eta[:, 2] - sph_x0[2]
        cart = {"x": x, "y": y, "z": z}

        has_velocities = eta.shape[1] == 6

        # Cylindrical
        cyl_R = np.linalg.norm(eta[:, :2] - cyl_x0[:2], axis=1)
        cyl_z = eta[:, 2] - cyl_x0[2]
        cyl_phi = np.arctan2(eta[:, 1] - cyl_x0[1], eta[:, 0] - cyl_x0[0])
        # Convert cyl_phi to be between 0 and 2pi
        cyl_phi = np.mod(cyl_phi, 2*np.pi)
        cyl_cos_phi = (eta[:, 0] - cyl_x0[0]) / cyl_R
        cyl_sin_phi = (eta[:, 1] - cyl_x0[1]) / cyl_R

        cyl = {
            "cylR": cyl_R,
            "cylz": cyl_z,
            "cylphi": cyl_phi,
        }

        # Spherical
        r = np.linalg.norm(eta[:, :3] - sph_x0, axis=1)
        costheta = z / r
        sph_R = np.linalg.norm(eta[:, :2] - sph_x0[:2], axis=1)
        phi = np.arctan2(eta[:, 1] - sph_x0[1], eta[:, 0] - sph_x0[0])

        sph = {"r": r, "cth": np.nan_to_num(costheta), "phi": phi}

        if has_velocities:
            # Cartesian
            vz = eta[:, 5]
            cart = {**cart, **{"vx": eta[:, 3], "vy": eta[:, 4], "vz": vz}}

            # Cylindrical
            vx = eta[:, 3] - cyl_v0[0]
            vy = eta[:, 4] - cyl_v0[1]
            vz = eta[:, 5] - cyl_v0[2]
            cyl_vR = vx * cyl_cos_phi + vy * cyl_sin_phi
            cyl_vT = -vx * cyl_sin_phi + vy * cyl_cos_phi
            cyl_vz = vz
            cyl = {**cyl, **{"cylvR": cyl_vR, "cylvT": cyl_vT, "cylvz": cyl_vz}}

            # Spherical
            vx = eta[:, 3] - sph_v0[0]
            vy = eta[:, 4] - sph_v0[1]
            vz = eta[:, 5] - sph_v0[2]
            vr = np.sum((eta[:, :3] - sph_x0) * (eta[:, 3:] - sph_v0), axis=1) / r
            vth = (z * vr - r * vz) / sph_R
            cos_phi = (eta[:, 0] - sph_x0[0]) / cyl_R
            sin_phi = (eta[:, 1] - sph_x0[1]) / cyl_R
            vT = -vx * sin_phi + vy * cos_phi
            sph = {**sph, **{"vth": vth, "vT": vT, "vr": vr}}

    return dict(**cart, **cyl, **sph)


def plot_coords(eta, spherical_origin=(0., 0., 0.), cylindrical_origin=(0., 0., 0.),
                cylindrical_vel_origin=(0., 0., 0.)):
    """Use Galactic height on plot axes while retaining the requested sky geometry."""
    coords = calc_coords(eta, spherical_origin, cylindrical_origin,
                         cylindrical_vel_origin=cylindrical_vel_origin)
    coords['z'] = coords['cylz']
    return coords
