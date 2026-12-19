"""Realisations of a Gaia training catalogue for the error budget: bootstrap and noise-added.

Each realisation is written where the workflow's `{source}` reads it (`workflow/rules/common.smk`,
`get_input_data_file`): `<dir>/<kind>/<stem>_<kind>_<i>.h5` beside the catalogue `<dir>/<stem>.h5`. The
catalogue that a kind's hyperparameter searches train on is `<stem>_<kind>_search.h5`, so no realisation is
tuned on itself. Every realisation is fixed by (kind, index) through its seed, so it can be remade on any machine
that holds the catalogue, and nothing needs to be copied between machines.

bootstrap  N stars drawn from N with replacement. A star drawn k times is ONE row with `weights` multiplied by k,
           never k rows: EM and the flow trainers split train from validation by row, so a copied row would sit
           on both sides and the validation loss would see its own training stars. The flow trainers, the flow
           search and EM (`denoising.driver`) weight each row's loss by `weights`, which for a weighted sum is the
           same as k copies. Stars drawn 0 times (~37%) are dropped.

resample   every star's measured (parallax, pmra, pmdec) redrawn about its measured value with its own errors and
           correlations, and its radial velocity with its own error; ra and dec are kept (sub-mas errors, treated
           as exact everywhere). With `noise_scale` s the added noise has s times the star's covariance, so the
           new values scatter about the truth with (1 + s^2) times it, and `astrom_errors` is scaled by
           sqrt(1 + s^2) so that EM deconvolves the noise the catalogue now has. Under EM this measures the bias
           that deconvolution leaves (SIMEX: if the bias grows as sigma^2, the shift from s = 0 to s = 1 is the
           bias at s = 0), not a variance: the variance from noise is already in the bootstrap.

           The sample's own cuts are applied again only where they are cheap and exact: a star whose new
           parallax is not positive is dropped, as the build drops one (~0.1% of GDR4's 6 kpc sample). The
           sample's parallax edge (`gaia_dataset.parallax_keep`) is not drawn again, since the stars it dropped
           are not in the file. The edge acted on the ORIGINAL measurement, so P_keep of a true parallax still
           has the original error: that is written as `parallax_keep_sigma` and read by EM's keep weights
           (`gaia_dataset.keep_sigma_plx`). The approximation is that a star's posterior ignores how the original
           and the new measurement are correlated at the edge, at 13.5 kpc on GDR4, outside the fitted volume.
           The cuts on velocity and on the satellites' windows are not drawn again either (58k of 24M stars
           were cut by them).

    python -m deeppot.realisations --catalogue data/final/sph_6kpc.h5 --kind bootstrap --index 0 1 2 3 search
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from deeppot import astrometry, utils

KINDS = ("bootstrap", "resample")
SEARCH = "search"
# The first entry of a realisation's seed sequence, one per kind, so the two kinds never share random numbers.
KIND_SEED = {"bootstrap": 1, "resample": 2}
SEARCH_INDEX = 1_000_000
# astrom_corr's columns, in Gaia's order (gaia_dataset.CORR_COLS): the ones that pair parallax, pmra and pmdec.
CORR_PLX_PMRA, CORR_PLX_PMDEC, CORR_PMRA_PMDEC = 7, 8, 9


def realisation_path(catalogue, kind, index):
    """Where the workflow reads realisation `index` (an int, or "search") of `kind` of `catalogue`."""
    catalogue = Path(catalogue)
    return catalogue.parent / kind / f"{catalogue.stem}_{kind}_{index}.h5"


def seed_of(kind, index):
    return [KIND_SEED[kind], SEARCH_INDEX if index == SEARCH else int(index)]


def bootstrap_counts(n, rng):
    """How many times each of n stars is drawn when n are drawn with replacement."""
    return np.bincount(rng.integers(0, n, n), minlength=n)


def redraw_astrometry(astrom, err, corr, rng, noise_scale=1.0):
    """Measured astrometry plus a new draw of each star's noise, times `noise_scale`.

    (parallax, pmra, pmdec) take their 3x3 covariance from `err` and `corr` (Gaia's correlation columns), drawn
    through its Cholesky factor written out for 3x3; radial_velocity takes its own error. ra, dec are unchanged.
    """
    r12, r13, r23 = (np.clip(corr[:, c].astype(np.float64), -0.999, 0.999)
                     for c in (CORR_PLX_PMRA, CORR_PLX_PMDEC, CORR_PMRA_PMDEC))
    z = rng.standard_normal((len(astrom), 4))
    l22 = np.sqrt(1.0 - r12 ** 2)
    l32 = (r23 - r12 * r13) / l22
    l33 = np.sqrt(np.maximum(1.0 - r13 ** 2 - l32 ** 2, 0.0))
    unit = np.stack([z[:, 0], r12 * z[:, 0] + l22 * z[:, 1], r13 * z[:, 0] + l32 * z[:, 1] + l33 * z[:, 2]], 1)
    out = np.array(astrom, dtype=np.float64, copy=True)
    out[:, 2:5] += noise_scale * unit * err[:, 2:5]
    out[:, 5] += noise_scale * z[:, 3] * err[:, 5]
    return out


def make(catalogue, kind, index, noise_scale=1.0):
    """Write one realisation of `catalogue`; refuse if it exists. Returns its path and summary."""
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r}: one of {KINDS}")
    out = realisation_path(catalogue, kind, index)
    if out.exists():
        raise SystemExit(f"{out} exists; a realisation is never overwritten")
    seed = seed_of(kind, index)
    rng = np.random.default_rng(seed)
    with h5py.File(catalogue, "r") as f:
        n = len(f["eta"])
        if kind == "bootstrap":
            counts = bootstrap_counts(n, rng)
            rows = np.flatnonzero(counts)
            changed = {"weights": (f["weights"][:] if "weights" in f else np.ones(n))[rows] * counts[rows]}
            summary = {"n_stars": int(len(rows)), "n_drawn": int(counts.sum()), "max_count": int(counts.max())}
        else:
            astrom = redraw_astrometry(f["astrom"][:], f["astrom_errors"][:], f["astrom_corr"][:], rng, noise_scale)
            rows = np.flatnonzero(astrom[:, 2] > 0)
            err = f["astrom_errors"][:]
            keep_sigma = (f["parallax_keep_sigma"][:] if "parallax_keep_sigma" in f else err[:, 2])[rows]
            err = err[rows]
            err[:, 2:] *= np.sqrt(1.0 + noise_scale ** 2)
            astrom = astrom[rows]
            changed = {"astrom": astrom, "astrom_errors": err, "parallax_keep_sigma": keep_sigma,
                       "eta": astrometry.astrometry_to_eta(astrom).astype(f["eta"].dtype)}
            summary = {"n_stars": int(len(rows)), "dropped_nonpositive_parallax": int(n - len(rows)),
                       "noise_scale": noise_scale}
        record = {"kind": kind, "index": index, "seed": seed, "catalogue": str(catalogue), **summary}
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".h5.part")
        with h5py.File(tmp, "w") as g:
            for k, v in f.attrs.items():
                g.attrs[k] = v
            g.attrs["realisation"] = json.dumps(record)
            for name in list(f.keys()) + [k for k in changed if k not in f]:
                data = changed[name] if name in changed else f[name][:][rows]
                g.create_dataset(name, data=data)
                if name in f:
                    for k, v in f[name].attrs.items():
                        g[name].attrs[k] = v
        tmp.rename(out)
    utils.write_metadata(record, out.with_suffix(".metadata.json"))
    return out, record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--catalogue", required=True, help="the training catalogue, e.g. data/final/sph_6kpc.h5")
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--index", nargs="+", required=True, help=f"integers, or {SEARCH!r} for the searches' catalogue")
    p.add_argument("--noise-scale", type=float, default=1.0, help="resample: the added noise in units of the errors")
    args = p.parse_args(argv)
    for i in args.index:
        index = i if i == SEARCH else int(i)
        if realisation_path(args.catalogue, args.kind, index).exists():   # written whole (.part, then renamed)
            print(f"{realisation_path(args.catalogue, args.kind, index)}: exists, kept", flush=True)
            continue
        out, rec = make(args.catalogue, args.kind, index, args.noise_scale)
        print(f"{out}: {json.dumps({k: v for k, v in rec.items() if k != 'catalogue'})}", flush=True)


if __name__ == "__main__":
    main()
