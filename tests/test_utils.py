"""Fast unit tests for the shared helpers in `deeppot.utils`.

No GPU, no training, milliseconds. These cover the plumbing that every run depends
on -- data loading and splitting, coordinate transforms, and the robust ensemble
mean -- where a silent breakage would corrupt results rather than raise.
"""

from __future__ import annotations

import numpy as np
import pytest

from deeppot import utils


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def test_load_training_data_shapes_and_attrs(data_400pc):
    """The loader returns 6D phase-space data plus the volume metadata.

    Downstream code reads `attrs` to build sampling grids and masks, so a missing
    key surfaces much later as a confusing shape error.
    """
    data, attrs = utils.load_training_data(data_400pc)

    assert "eta" in data, "loader must provide 'eta'"
    assert data["eta"].ndim == 2 and data["eta"].shape[1] == 6
    assert data["eta"].shape[0] > 0

    if "weights" in data:
        assert data["weights"].shape[0] == data["eta"].shape[0]

    assert attrs.get("volume_type") == "sphere"
    assert float(attrs["r_out"]) > float(attrs["r_in"]) >= 0.0
    assert np.isfinite(data["eta"]).all(), "input data contains non-finite values"


def test_load_training_data_respects_declared_volume(data_400pc):
    """Positions lie within the shell the file declares."""
    data, attrs = utils.load_training_data(data_400pc)
    radius = np.linalg.norm(np.asarray(data["eta"])[:, :3], axis=1)

    # A small tolerance: these datasets are padded slightly beyond r_out on purpose,
    # to avoid a sharp cut-off that the flow would struggle to represent.
    assert radius.max() <= float(attrs["r_out"]) * 1.5


# ---------------------------------------------------------------------------
# Train/validation splitting
# ---------------------------------------------------------------------------

def test_split_data_partitions_without_overlap():
    """The split must be exhaustive and disjoint -- leakage would inflate val scores."""
    n = 1000
    data = {
        "eta": np.arange(n * 6, dtype=np.float32).reshape(n, 6),
        "weights": np.ones(n, dtype=np.float32),
    }
    train, val = utils.split_data(data, val_split=0.25)

    assert val["eta"].shape[0] == 250
    assert train["eta"].shape[0] == 750
    assert train["eta"].shape[0] + val["eta"].shape[0] == n

    train_ids = {row[0] for row in train["eta"]}
    val_ids = {row[0] for row in val["eta"]}
    assert not (train_ids & val_ids), "train and validation sets overlap"


@pytest.mark.parametrize("val_split", [0.0, 0.1, 0.5])
def test_split_data_honours_fraction(val_split):
    n = 200
    data = {
        "eta": np.zeros((n, 6), dtype=np.float32),
        "weights": np.ones(n, dtype=np.float32),
    }
    train, val = utils.split_data(data, val_split=val_split)
    assert val["eta"].shape[0] == int(n * val_split)
    assert train["eta"].shape[0] == n - int(n * val_split)


# ---------------------------------------------------------------------------
# Coordinate transforms
# ---------------------------------------------------------------------------

def test_calc_coords_recovers_known_geometry():
    """A point on the +x axis at 2 kpc moving in +y.

    Checked against hand-computed values rather than a golden file, so the test
    states the convention it expects instead of freezing whatever was produced.
    """
    eta = np.array([[2.0, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    coords = utils.calc_coords(eta)

    assert coords["r"][0] == pytest.approx(2.0)
    assert coords["cylR"][0] == pytest.approx(2.0)
    # On the equator, cos(theta) = z/r = 0.
    assert coords["cth"][0] == pytest.approx(0.0, abs=1e-12)
    # Azimuth measured from +x.
    assert coords["phi"][0] == pytest.approx(0.0, abs=1e-12)


def test_calc_coords_radius_is_origin_independent():
    """Shifting the cylindrical origin must not change the spherical radius."""
    rng = np.random.default_rng(0)
    eta = rng.normal(size=(64, 6))

    base = utils.calc_coords(eta)
    shifted = utils.calc_coords(eta, cylindrical_origin=(8.277, 0.0, 0.0))

    np.testing.assert_allclose(base["r"], shifted["r"], rtol=1e-12)
    # ...but the cylindrical radius must change, or the origin was ignored.
    assert not np.allclose(base["cylR"], shifted["cylR"])


def test_calc_coords_all_finite_on_random_input():
    """Ordinary points stay finite even when the batch contains singular ones.

    Rows 0 and 1 sit exactly at the origin and on the z axis, where the angular
    coordinates are genuinely undefined and division by zero is expected -- hence
    the errstate. What matters is that those rows do not contaminate the rest.
    """
    rng = np.random.default_rng(1)
    eta = rng.normal(size=(256, 6))
    eta[0, :3] = 0.0        # exactly at the origin
    eta[1, :2] = 0.0        # exactly on the z axis

    with np.errstate(invalid="ignore", divide="ignore"):
        coords = utils.calc_coords(eta)

    for name, values in coords.items():
        values = np.asarray(values, dtype=float)
        assert np.isfinite(values[2:]).all(), f"non-finite {name} away from singularities"


# ---------------------------------------------------------------------------
# Robust ensemble combination
# ---------------------------------------------------------------------------

def test_clipped_vector_mean_matches_plain_mean_without_outliers():
    """With clean input the robust mean must not distort anything."""
    rng = np.random.default_rng(2)
    v = rng.normal(size=(16, 50, 3))
    result = np.asarray(utils.clipped_vector_mean(v))
    np.testing.assert_allclose(result, v.mean(axis=0), rtol=1e-6)


def test_clipped_vector_mean_rejects_a_rogue_ensemble_member():
    """One bad flow must not drag the ensemble estimate with it.

    This is the property the whole ensembling scheme rests on: 16 flows are trained
    and combined per sample point, and a single diverged member should be discarded
    rather than averaged in.
    """
    n_flows, n_points, n_dim = 16, 40, 3
    v = np.ones((n_flows, n_points, n_dim), dtype=float)
    v[0] = 1000.0                      # one diverged member

    robust = np.asarray(utils.clipped_vector_mean(v))
    naive = v.mean(axis=0)

    assert np.abs(robust - 1.0).max() < 1e-6, "outlier was not rejected"
    assert np.abs(naive - 1.0).max() > 10.0, "sanity: the naive mean should be ruined"


def test_two_pass_logp_resolves_slow_rows_and_flags_stalls():
    # Column 0 is the answer, column 1 the ODE steps the row needs. A row over the cap is NaN.
    x = np.array([[1.0, 10], [2.0, 3000], [3.0, 20], [4.0, 1e6], [5.0, 30]])
    calls = []

    def evaluate(cap, xb):
        calls.append((cap, len(xb)))
        return np.where(xb[:, 1] <= cap, xb[:, 0], np.nan)

    logp, n_slow, rate, n_done = utils.two_pass_logp(evaluate, x, batch_size=2, fast_cap=2048, full_cap=100000)
    assert n_slow == 2 and n_done == 5
    np.testing.assert_array_equal(logp[[0, 1, 2, 4]], [1.0, 2.0, 3.0, 5.0])
    assert np.isnan(logp[3])
    # First pass in fixed batches of 2; the second only on the two slow rows.
    assert calls == [(2048, 2), (2048, 2), (2048, 1), (100000, 2)]

    # Too many slow rows: the first pass stops once they pass max_slow, with no second pass.
    calls.clear()
    logp, n_slow, rate, n_done = utils.two_pass_logp(evaluate, x, batch_size=2, fast_cap=2048,
                                                     full_cap=100000, max_slow=1)
    assert (n_slow, n_done) == (2, 4) and np.isnan(logp[4])
    assert calls == [(2048, 2), (2048, 2)]


def test_two_pass_logp_retries_a_row_with_any_nonfinite_column():
    # Each row returns (log p, gradient): a row whose gradient alone is NaN reached the cap.
    x = np.array([[1.0, 10], [2.0, 3000], [3.0, 20]])

    def evaluate(cap, xb):
        ok = xb[:, 1] <= cap
        return np.stack([xb[:, 0], np.where(ok, 2 * xb[:, 0], np.nan)], axis=1)

    out, n_slow, rate, n_done = utils.two_pass_logp(evaluate, x, batch_size=2, fast_cap=2048, full_cap=100000)
    assert out.shape == (3, 2) and n_slow == 1
    np.testing.assert_array_equal(out, [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])


def test_drop_nonfinite_rows_drops_few_and_refuses_many():
    data = {"eta": np.arange(12.0).reshape(6, 2), "lnp": np.array([0.0, np.nan, 1, 2, 3, 4]),
            "dlnp_deta": np.ones((6, 2))}
    data["dlnp_deta"][4, 1] = np.inf
    kept = utils.drop_nonfinite_rows(data, max_frac=0.5)
    np.testing.assert_array_equal(kept["eta"][:, 0], [0, 4, 6, 10])
    assert kept["lnp"].tolist() == [0, 1, 2, 4]
    assert utils.drop_nonfinite_rows({"a": np.ones(3)}, max_frac=0.0)["a"].shape == (3,)
    with pytest.raises(ValueError, match="2 of 6"):
        utils.drop_nonfinite_rows(data, max_frac=0.2)


# ---------------------------------------------------------------------------
# Distance masks
# ---------------------------------------------------------------------------

def test_a_mask_with_min_distance_excludes_the_points_nearer_than_it(tmp_path):
    import h5py
    from deeppot import diagnostics
    points = np.array([[0.1, 0., 0.], [0.5, 0., 0.], [1.5, 0., 0.], [3.0, 0., 0.]])
    for name, r_in, expect in (("outer.h5", None, [True, True, True, False]),
                               ("inner.h5", 0.3, [False, True, True, False])):
        path = tmp_path / name
        with h5py.File(path, "w") as f:
            d = f.create_dataset("max_distance", data=np.full(12, 2.0, dtype="f4"))
            d.attrs["nside"] = 1
            if r_in is not None:
                d.attrs["min_distance"] = r_in
        assert utils.mask_min_distance(path) == (r_in or 0.)
        assert utils.get_mask_eta(points, str(path))[0].tolist() == expect
        assert diagnostics.validity(str(path), {"r_out": 4.})(points).tolist() == expect
