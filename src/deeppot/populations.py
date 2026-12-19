"""Discrete stellar populations, each with its own flow ensemble, fitted by one potential.

A population run (`runs/<name>_<population>/`) is an ordinary flow-only run on that population's stars. The mixture
run names them in its `config.yaml` (`populations: {<population>: <run dir>}`) and trains no flows of its own: the
workflow stacks the populations' files into its `outputs/` (rules `stack_populations` and `stack_population_draws`,
which call `stack_files`). θ gets one one-hot column per population, `pop_<population>` (`theta_names`;
`utils.category_columns` reads them back). The potential stage then fits one Φ and one Ω with ln n(x, θ): each
population has a tracer density of its own, free up to a constant as n always is, and the stationarity equation
holds for each population at its own gradients.

Each population's gradients are evaluated at its own sample, because a flow's gradients are only reliable where it
has stars: at a halo star's velocity, or high above the plane, the thin disk's flows are far in their tails. The usual
sample is a joint draw from the population's own DF (`fraction_sampled_spatially_uniformly: 0`), so each population
enters the potential fit where its stars are, with as many rows as its `flow_sampling.n_samples`. With
`fraction_sampled_spatially_uniformly: 1` and a common seed and count, the populations would instead share their
positions, though not their velocities; the stack records whether they do (`positions_shared`). A stacked sample is not
in proportion to the mixture's DF, so the df stage does not compare it with the catalogue (`population_rows` marks it).

Two kinds of file are stacked. Both keep the convention that member i of the stack is member i of every population,
so the populations need the same number of flows.
- The master sample and the gradients (`df_samples`, `df_gradients_individual/df_gradients<i>`, `df_gradients`):
  whole, population after population, so the rows stay aligned across the files. The combined gradients are the
  populations' combined files, not a combination of the stacked members: the combination rejects whole flows, and a
  flow poor on one population need not be poor on another.
- The plot draw (`df_plot_samples`), in proportion to the mixture's DF. Population k keeps a share of its rows
  proportional to its stars (its catalogue's rows, the count `flow_sampling.flow_sample_counts` weights a flow by),
  taken evenly from its flows' blocks, and the population with the fewest rows per star keeps all of them. The rows
  are ordered flow by flow, block i holding every population's rows of flow i, so the stack's `member_counts` are
  mixture members and a flow-to-flow spread over them is the mixture's.

    python -m deeppot.populations stack --names thin thick halo --inputs a.h5 b.h5 c.h5 --out stack.h5
    python -m deeppot.populations stack ... --catalogues thin.h5 thick.h5 halo.h5     # plot draws
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from deeppot import utils

LABEL = "pop"           # the categorical label family of `projections.LABEL_FAMILIES`


def theta_names(names):
    """The one-hot θ columns of the populations `names`, in order."""
    return [f"{LABEL}_{name}" for name in names]


def draw_shares(rows, stars):
    """How many rows of each population's draw the mixture keeps: proportional to `stars`, as many as possible."""
    rows, stars = np.asarray(rows, dtype=float), np.asarray(stars, dtype=float)
    if np.any(stars <= 0) or np.any(rows <= 0):
        raise ValueError(f"every population needs stars and draw rows: stars {stars}, rows {rows}")
    scale = np.min(rows / stars)
    return [int(min(r, np.floor(scale * s + 1e-9))) for r, s in zip(rows, stars)]


def split_evenly(total, counts):
    """`total` rows over blocks of `counts` rows, proportional to them (largest remainder), none above its block."""
    counts = np.asarray(counts, dtype=int)
    exact = total * counts / counts.sum()
    take = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - take), kind="stable")[:total - take.sum()]:
        take[i] += 1
    return [int(t) for t in np.minimum(take, counts)]


def _draw_pieces(files, stars):
    """The rows of the plot draws `files` that the mixture keeps, as (population, rows) pieces in output order (flow
    by flow, population by population within a flow), with the stack's member_counts and each population's share."""
    counts = [[int(c) for c in f.attrs["member_counts"]] for f in files]
    for f, c in zip(files, counts):
        if sum(c) != len(f["eta"]) or len(c) != len(counts[0]):
            raise ValueError(f"{f.filename}: member_counts {c} for {len(f['eta'])} rows; every population needs "
                             f"{len(counts[0])} flows")
    shares = draw_shares([len(f["eta"]) for f in files], stars)
    blocks = []
    for c, share in zip(counts, shares):
        starts = np.concatenate([[0], np.cumsum(c)[:-1]]).astype(int)
        blocks.append([np.arange(s, s + t) for s, t in zip(starts, split_evenly(share, c))])
    flows, pops = range(len(counts[0])), range(len(files))
    pieces = [(k, blocks[k][i]) for i in flows for k in pops]
    return pieces, [sum(len(blocks[k][i]) for k in pops) for i in flows], shares


def _common_attrs(attr_sets, skip=()):
    """The attributes every one of `attr_sets` holds with the same value."""
    first, rest = dict(attr_sets[0]), attr_sets[1:]
    return {k: v for k, v in first.items() if k not in skip
            and all(k in a and np.array_equal(np.asarray(a[k]), np.asarray(v)) for a in rest)}


def stack_files(inputs, names, out, stars=None):
    """Stack the population files `inputs` (one per population `names`, in order) into `out`, with θ the one-hot
    population columns. With `stars` (one count per population) the inputs are plot draws (`n_uniform` 0, with
    `member_counts`), kept in proportion to `stars` (`_draw_pieces`); otherwise every row is kept, population after
    population. File and dataset attributes on which every input agrees are kept. Returns the file attributes written."""
    if len(inputs) != len(names) or len(set(names)) != len(names) or not names:
        raise ValueError(f"one input per distinct population: {names}, {inputs}")
    files = [h5py.File(p, "r") for p in inputs]
    try:
        keys = sorted(files[0].keys())
        for f in files:
            if "theta" in f:
                raise NotImplementedError(f"{f.filename} carries theta {utils.theta_names_in(f)}: stacking populations "
                                          "that are themselves conditioned on labels is not implemented")
            if sorted(f.keys()) != keys:
                raise ValueError(f"{f.filename} holds {sorted(f.keys())}, {files[0].filename} {keys}")
        attrs = _common_attrs([f.attrs for f in files], skip=("n_uniform", "member_counts"))
        if stars is None:
            pieces = [(k, slice(None)) for k in range(len(files))]
            rows = [len(f["eta"]) for f in files]
            if all(int(f.attrs.get("n_uniform", -1)) == len(f["eta"]) for f in files):
                attrs.update(n_uniform=sum(rows), member_counts=[0] * len(files[0].attrs["member_counts"]))
            x = [f["eta"][:, :3] for f in files]
            shared = all(len(a) == len(x[0]) and np.array_equal(a, x[0]) for a in x)
        else:
            for f in files:
                if "member_counts" not in f.attrs or int(f.attrs.get("n_uniform", -1)) != 0:
                    raise ValueError(f"{f.filename} is not a plot draw (n_uniform 0, member_counts)")
            pieces, member_counts, rows = _draw_pieces(files, stars)
            attrs.update(n_uniform=0, member_counts=member_counts, population_stars=[int(s) for s in stars])
            shared = False
        attrs.update(populations=list(names), population_rows=[int(r) for r in rows], positions_shared=shared)
        sizes = [rows[k] if isinstance(idx, slice) else len(idx) for k, idx in pieces]
        code = np.repeat([k for k, _ in pieces], sizes)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        kw = dict(compression="lzf", chunks=True)
        with h5py.File(out, "w") as o:
            o.attrs.update(attrs)
            for key in keys:
                arrays = [f[key][:] for f in files]
                o.create_dataset(key, data=np.concatenate([arrays[k][idx] for k, idx in pieces]), **kw)
                o[key].attrs.update(_common_attrs([f[key].attrs for f in files]))
            utils.save_theta(o, np.eye(len(names), dtype="f4")[code], theta_names(names), **kw)
        return attrs
    finally:
        for f in files:
            f.close()


def catalogue_stars(path):
    """The number of stars of a population catalogue: the rows of its eta."""
    with h5py.File(path, "r") as f:
        return len(f["eta"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stack", help="stack one file of each population into one with one-hot population theta")
    p.add_argument("--names", nargs="+", required=True, help="the populations, in order")
    p.add_argument("--inputs", nargs="+", required=True, help="one file per population, in the order of --names")
    p.add_argument("--out", required=True)
    p.add_argument("--catalogues", nargs="+", help="the populations' catalogues: the inputs are plot draws, stacked "
                                                   "in proportion to the catalogues' stars")
    args = parser.parse_args(argv)
    if Path(args.out).exists():
        parser.error(f"{args.out} exists")
    stars = None if args.catalogues is None else [catalogue_stars(c) for c in args.catalogues]
    attrs = stack_files(args.inputs, args.names, args.out, stars)
    print(f"{args.out}: {dict(zip(args.names, attrs['population_rows']))} rows, positions shared: "
          f"{attrs['positions_shared']}")


if __name__ == "__main__":
    main()
