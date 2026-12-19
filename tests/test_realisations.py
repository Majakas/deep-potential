"""Realisations of a training catalogue (`deeppot.realisations`) and the per-star weights EM reads from them."""
import json

import h5py
import numpy as np
import pytest

from deeppot import astrometry, realisations


def _catalogue(path, n=4000, seed=0):
    """A small catalogue with the layout of GDR4's: astrometry, errors, Gaia's correlations, eta, weights."""
    rng = np.random.default_rng(seed)
    astrom = np.column_stack([rng.uniform(0, 360, n), rng.uniform(-60, 60, n), rng.uniform(0.08, 2.0, n),
                              rng.normal(0, 5, n), rng.normal(0, 5, n), rng.normal(0, 40, n)])
    err = np.column_stack([np.full(n, 1e-8), np.full(n, 1e-8), rng.uniform(0.01, 0.05, n),
                           rng.uniform(0.01, 0.05, n), rng.uniform(0.01, 0.05, n), rng.uniform(0.5, 5, n)])
    corr = rng.uniform(-0.3, 0.3, (n, 10)).astype("f4")
    with h5py.File(path, "w") as f:
        f["astrom"], f["astrom_errors"], f["astrom_corr"] = astrom, err, corr
        f["eta"] = astrometry.astrometry_to_eta(astrom)
        f["eta"].attrs["r_out"] = 6.0
        f["weights"] = np.ones(n)
        f["source_id"] = np.arange(n, dtype="i8")
        f.attrs["parallax_keep_R_kpc"], f.attrs["parallax_keep_beta"] = 13.5, 0.1
    return path


def test_redrawn_noise_has_each_stars_covariance():
    rng = np.random.default_rng(1)
    n = 400_000
    err = np.tile([1e-8, 1e-8, 0.02, 0.05, 0.03, 2.0], (n, 1))
    r = {7: 0.4, 8: -0.3, 9: 0.2}
    corr = np.zeros((n, 10), "f4")
    for c, v in r.items():
        corr[:, c] = v
    astrom = np.tile([10.0, 20.0, 0.5, 1.0, -1.0, 30.0], (n, 1))
    new = realisations.redraw_astrometry(astrom, err, corr, rng, noise_scale=1.0)
    d = new - astrom
    assert np.all(d[:, :2] == 0)                                 # ra, dec are kept
    # Sampling noise at n = 400k: 0.1% on a standard deviation, 0.002 on a correlation.
    assert np.allclose(d[:, 2:5].std(axis=0) / err[0, 2:5], 1, atol=0.006)
    c = np.corrcoef(d[:, 2:5].T)
    assert np.allclose([c[0, 1], c[0, 2], c[1, 2]], [r[7], r[8], r[9]], atol=0.008), c
    assert abs(d[:, 5].std() / 2.0 - 1) < 0.01
    assert abs(np.corrcoef(d[:, 2], d[:, 5])[0, 1]) < 0.01      # rv independent of the astrometric block


def test_bootstrap_is_one_weighted_row_per_drawn_star(tmp_path):
    cat = _catalogue(tmp_path / "cat.h5")
    out, rec = realisations.make(cat, "bootstrap", 0)
    assert out == tmp_path / "bootstrap" / "cat_bootstrap_0.h5"
    with h5py.File(cat) as f, h5py.File(out) as g:
        n = len(f["eta"])
        assert g["weights"][:].sum() == n                        # n draws in all
        sid = g["source_id"][:]
        assert len(np.unique(sid)) == len(sid) < n               # no copied rows; ~37% never drawn
        assert abs(len(sid) / n - (1 - np.exp(-1))) < 0.02
        assert np.array_equal(g["eta"][:], f["eta"][:][sid])     # rows stay aligned across datasets
        assert np.array_equal(g["astrom"][:], f["astrom"][:][sid])
        assert g["eta"].attrs["r_out"] == 6.0 and g.attrs["parallax_keep_R_kpc"] == 13.5
        assert json.loads(g.attrs["realisation"])["seed"] == [1, 0]
    # The same (kind, index) is the same draw; another index is another; nothing is overwritten.
    out_b, _ = realisations.make(cat, "bootstrap", 1)
    with h5py.File(out) as g, h5py.File(out_b) as h:
        assert set(g["source_id"][:]) != set(h["source_id"][:])
    with pytest.raises(SystemExit, match="never overwritten"):
        realisations.make(cat, "bootstrap", 0)
    out.rename(tmp_path / "first.h5")
    realisations.make(cat, "bootstrap", 0)
    with h5py.File(tmp_path / "first.h5") as g, h5py.File(out) as h:
        assert np.array_equal(g["weights"][:], h["weights"][:])


def test_resample_redraws_the_measurements_and_inflates_the_errors(tmp_path):
    cat = _catalogue(tmp_path / "cat.h5")
    with h5py.File(cat, "a") as f:                               # a few stars whose redraw crosses zero parallax
        a = f["astrom"][:]
        a[:50, 2] = 0.01
        f["astrom"][...] = a
        f["eta"][...] = astrometry.astrometry_to_eta(a)
    out, rec = realisations.make(cat, "resample", "search")
    assert out.name == "cat_resample_search.h5" and rec["dropped_nonpositive_parallax"] > 0
    with h5py.File(cat) as f, h5py.File(out) as g:
        sid = g["source_id"][:]
        assert np.all(g["astrom"][:, 2] > 0)
        assert np.allclose(g["eta"][:], astrometry.astrometry_to_eta(g["astrom"][:]))
        err0, err1 = f["astrom_errors"][:][sid], g["astrom_errors"][:]
        assert np.array_equal(err1[:, :2], err0[:, :2])
        assert np.allclose(err1[:, 2:], np.sqrt(2) * err0[:, 2:])
        # The parallax edge acted on the original measurement, so P_keep keeps the original error.
        assert np.array_equal(g["parallax_keep_sigma"][:], err0[:, 2])
        from deeppot.milkyway.gaia_dataset import keep_sigma_plx
        assert np.array_equal(keep_sigma_plx(g), err0[:, 2]) and np.array_equal(keep_sigma_plx(f), f["astrom_errors"][:, 2])
        z = (g["astrom"][:, 2] - f["astrom"][:][sid, 2]) / err0[:, 2]
        assert abs(z[50:].std() - 1) < 0.05


def _em_inputs(tmp_path, cat):
    from deeppot.denoising import driver
    opts = {"df": {"validation_frac": 0.25,
                   "spatial_flow_opts": {"batch_size": 64, "n_epochs": 2},
                   "conditional_velocity_flow_opts": {"batch_size": 64, "n_epochs": 2}}}
    (tmp_path / "options.json").write_text(json.dumps(opts))
    cfg = {"_config_dir": str(tmp_path), "options": "options.json", "data": {"train": str(cat.relative_to(tmp_path))},
           "em": {"heldout_frac": 0.0, "n_diag_stars": 10}}
    run = tmp_path / f"run_{cat.stem}"
    run.mkdir()
    return driver._inputs(driver.merged(cfg), run, resume=False)


def test_em_reads_a_weight_k_row_as_k_copies(tmp_path):
    """EM's normalisation from a bootstrap file is the one from the same draw written as copied rows."""
    cat = _catalogue(tmp_path / "cat.h5", n=3000)
    out, _ = realisations.make(cat, "bootstrap", 0)
    with h5py.File(out) as g:
        k = g["weights"][:].astype(int)
        copies = {name: np.repeat(g[name][:], k, axis=0) for name in g}
    dup = tmp_path / "dup.h5"
    with h5py.File(dup, "w") as h:
        for name, v in copies.items():
            h[name] = np.ones(len(v)) if name == "weights" else v
        h.attrs["parallax_keep_R_kpc"], h.attrs["parallax_keep_beta"] = 13.5, 0.1
    w, d = _em_inputs(tmp_path, out), _em_inputs(tmp_path, dup)
    assert w.weighted and not d.weighted
    assert np.allclose(w.data_mean, d.data_mean, rtol=1e-5, atol=1e-6)
    assert np.allclose(w.data_std, d.data_std, rtol=1e-5)
    assert w.star_w.sum() == d.n_star
    # A catalogue of weight 1 takes the unweighted path, so every number of an existing run is unchanged.
    c = _em_inputs(tmp_path, cat)
    with h5py.File(cat) as f:
        eta = f["eta"][:].astype("f4")
    assert not c.weighted and np.array_equal(c.data_mean, eta.mean(axis=0))


def test_weighted_w1_is_the_one_over_copies():
    from deeppot.denoising import metrics
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 20000), rng.normal(0.3, 1.2, 5000)
    k = rng.integers(1, 4, len(b))
    assert abs(metrics.w1_distance(a, b, weights_b=k) - metrics.w1_distance(a, np.repeat(b, k))) < 5e-3
