"""Volume definitions: cone masking, longitude wraparound, and boundary tapering.

The wraparound tests matter most. A cone that straddles l = 0/360 is the one case where
a naive `l_min < l < l_max` silently returns an empty or inverted selection, and nothing
downstream would flag it -- you would just train on the wrong stars.
"""

from __future__ import annotations

import numpy as np
import pytest

from deeppot import utils


# ---------------------------------------------------------------------------
# Longitude wraparound
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "delta, expected",
    [
        (0.0, 0.0),
        (10.0, 10.0),
        (-10.0, -10.0),
        (358.0, -2.0),      # 359 deg measured from 1 deg
        (-358.0, 2.0),
        (360.0, 0.0),
        (720.0, 0.0),
        (180.0, -180.0),    # the branch point; either sign is defensible
        (-179.0, -179.0),
    ],
)
def test_wrap_delta_deg(delta, expected):
    assert utils.wrap_delta_deg(delta) == pytest.approx(expected)


def test_wrap_delta_deg_is_bounded_everywhere():
    d = np.linspace(-2000.0, 2000.0, 20001)
    w = utils.wrap_delta_deg(d)
    assert np.all(w > -180.0 - 1e-9) and np.all(w <= 180.0 + 1e-9)
    # Wrapping must not change the angle modulo 360.
    assert np.allclose((d - w) % 360.0, 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Longitude / latitude from Cartesian
# ---------------------------------------------------------------------------

def test_galactic_lon_lat_known_directions():
    eta = np.array([
        [1.0, 0.0, 0.0, 0, 0, 0],     # l=0,   b=0
        [0.0, 1.0, 0.0, 0, 0, 0],     # l=90,  b=0
        [-1.0, 0.0, 0.0, 0, 0, 0],    # l=180, b=0
        [0.0, -1.0, 0.0, 0, 0, 0],    # l=-90, b=0
        [0.0, 0.0, 2.0, 0, 0, 0],     # b=+90
        [0.0, 0.0, -2.0, 0, 0, 0],    # b=-90
    ])
    l, b, r = utils.galactic_lon_lat(eta)
    assert l[:4] == pytest.approx([0.0, 90.0, 180.0, -90.0])
    assert b[:4] == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-12)
    assert b[4] == pytest.approx(90.0)
    assert b[5] == pytest.approx(-90.0)
    assert r == pytest.approx([1, 1, 1, 1, 2, 2])


def test_galactic_lon_lat_handles_the_origin():
    """A point at the Sun has no direction; it must not produce NaN."""
    eta = np.zeros((1, 6))
    l, b, r = utils.galactic_lon_lat(eta)
    assert np.isfinite(l).all() and np.isfinite(b).all()
    assert r[0] == 0.0


# ---------------------------------------------------------------------------
# Cone masking
# ---------------------------------------------------------------------------

def _cone(l_center, b_center=0.0, lhw=3.0, bhw=3.0, r_out=4.0, **extra):
    return {
        "volume_type": "cone",
        "l_center": l_center, "b_center": b_center,
        "l_halfwidth": lhw, "b_halfwidth": bhw,
        "r_out": r_out, **extra,
    }


def _from_lbr(l_deg, b_deg, r):
    """Build eta rows from spherical direction + radius."""
    l_deg, b_deg, r = np.broadcast_arrays(np.atleast_1d(l_deg), np.atleast_1d(b_deg), np.atleast_1d(r))
    lr, br = np.radians(l_deg), np.radians(b_deg)
    eta = np.zeros((len(l_deg), 6))
    eta[:, 0] = r * np.cos(br) * np.cos(lr)
    eta[:, 1] = r * np.cos(br) * np.sin(lr)
    eta[:, 2] = r * np.sin(br)
    return eta


def test_cone_selects_inside_rejects_outside():
    attrs = _cone(l_center=-63.0, lhw=3.0, bhw=3.0, r_out=4.0)
    eta = _from_lbr(
        l_deg=[-63.0, -60.5, -65.5, -63.0, -63.0, -55.0, -63.0],
        b_deg=[0.0, 0.0, 0.0, 2.5, -2.5, 0.0, 10.0],
        r=[2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
    )
    idx = utils.get_index_of_points_inside_attrs(eta, attrs)
    assert list(idx) == [True, True, True, True, True, False, False]


def test_cone_respects_radial_bounds():
    attrs = _cone(l_center=0.0, r_out=4.0, r_in=1.0)
    eta = _from_lbr(l_deg=0.0, b_deg=0.0, r=[0.5, 1.5, 3.9, 4.5])
    idx = utils.get_index_of_points_inside_attrs(eta, attrs)
    assert list(idx) == [False, True, True, False]


@pytest.mark.parametrize("l_center", [0.0, 360.0, -360.0, 720.0])
def test_cone_straddling_zero_longitude(l_center):
    """The wraparound case: a cone at l=0 must accept stars at l=359 and l=1.

    Also checks the cone definition is invariant to which 360-degree branch the centre
    is written in, so `l_center=0` and `l_center=360` behave identically.
    """
    attrs = _cone(l_center=l_center, lhw=5.0, bhw=5.0, r_out=4.0)
    eta = _from_lbr(
        l_deg=[0.0, 359.0, 1.0, 356.0, 4.0, 350.0, 10.0],
        b_deg=0.0, r=2.0,
    )
    idx = utils.get_index_of_points_inside_attrs(eta, attrs)
    assert list(idx) == [True, True, True, True, True, False, False]


def test_cone_near_180_is_not_split():
    """The other branch point: a cone at l=180 spans the arctan2 discontinuity."""
    attrs = _cone(l_center=180.0, lhw=5.0, bhw=5.0, r_out=4.0)
    eta = _from_lbr(l_deg=[180.0, 178.0, -178.0, 170.0, -170.0], b_deg=0.0, r=2.0)
    idx = utils.get_index_of_points_inside_attrs(eta, attrs)
    assert list(idx) == [True, True, True, False, False]


def test_unknown_volume_type_raises():
    """Silently selecting everything would be far worse than failing."""
    with pytest.raises(ValueError, match="Unknown volume_type"):
        utils.get_index_of_points_inside_attrs(np.zeros((3, 6)), {"volume_type": "torus"})


# ---------------------------------------------------------------------------
# Boundary taper
# ---------------------------------------------------------------------------

def test_exponential_taper_shape():
    assert utils.exponential_taper(np.array([0.0]), scale=1.0, offset=0.5)[0] == pytest.approx(1.0)
    assert utils.exponential_taper(np.array([0.5]), scale=1.0, offset=0.5)[0] == pytest.approx(1.0)
    # One scale past the offset -> exp(-1/2)
    assert utils.exponential_taper(np.array([1.5]), scale=1.0, offset=0.5)[0] == pytest.approx(np.exp(-0.5))
    # Monotone decreasing beyond the offset
    x = np.linspace(0.5, 6.0, 200)
    y = utils.exponential_taper(x, scale=1.0, offset=0.5)
    assert np.all(np.diff(y) <= 1e-12)


def test_weight_positive_defines_the_selection():
    """`weight > 0` is the selection -- there is deliberately no second region definition.

    Far outside the volume the taper underflows to zero and cap_weight rejects with
    probability 1, so the weights alone carve out the sample. A separate "padded region"
    to select with would be a second source of truth that could disagree.
    """
    attrs = _cone(l_center=0.0, lhw=3.0, bhw=3.0, r_out=4.0)
    eta = _from_lbr(
        l_deg=[0.0, 2.0, 3.5, 30.0, 120.0],
        b_deg=0.0, r=2.0,
    )
    w = utils.get_padded_dataset_weight(
        eta, attrs, coef={"r": 0.0, "l": 0.15, "b": 0.15}, min_weight=0.1, rng_seed=0
    )
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(1.0)
    assert w[3] == 0.0 and w[4] == 0.0, "far-outside stars must get exactly zero weight"


def test_taper_weights_are_one_inside_and_fall_outside():
    attrs = _cone(l_center=-63.0, lhw=3.0, bhw=3.0, r_out=4.0)
    inside = _from_lbr(l_deg=[-63.0, -62.0, -64.0], b_deg=[0.0, 1.0, -1.0], r=[1.0, 2.0, 3.5])
    w = utils.get_padded_dataset_weight(inside, attrs, rng_seed=0)
    assert np.allclose(w, 1.0), "weights must be exactly 1 inside the nominal volume"

    # Just outside each face, the weight must have dropped but not vanished.
    outside = _from_lbr(l_deg=[-66.5, -63.0, -63.0], b_deg=[0.0, 3.5, 0.0], r=[2.0, 2.0, 4.3])
    w_out = utils.get_padded_dataset_weight(outside, attrs, rng_seed=0)
    assert np.all(w_out <= 1.0 + 1e-9)
    assert np.any(w_out < 1.0), "weights must taper outside the nominal volume"


def test_taper_is_continuous_across_the_boundary():
    """No jump at the nominal edge -- that discontinuity is what the taper exists to remove."""
    attrs = _cone(l_center=0.0, lhw=3.0, bhw=90.0, r_out=100.0)
    l = np.linspace(2.0, 4.0, 400)
    w = utils.get_padded_dataset_weight(_from_lbr(l, 0.0, 1.0), attrs, min_weight=0.0, rng_seed=0)
    assert np.max(np.abs(np.diff(w))) < 0.05, "taper has a discontinuity at the boundary"


def test_per_axis_coef_disables_and_scales_independently():
    """A single coef is a fixed *fraction* of each extent, but the extents have different
    units -- so a narrow cone ends up with a physically tiny angular taper next to a wide
    radial one. Per-axis coefficients are how that gets balanced, and coef=0 turns an
    axis off entirely (e.g. a radial boundary that is already smooth)."""
    attrs = _cone(l_center=0.0, lhw=3.0, bhw=3.0, r_out=4.0)
    eta = _from_lbr(l_deg=[0.0, 0.0], b_deg=[0.0, 0.0], r=[4.5, 4.5])

    tapered = utils.get_padded_dataset_weight(eta, attrs, coef=0.1, min_weight=0.0, rng_seed=0)
    assert np.all(tapered < 1.0), "radial taper should bite beyond r_out"

    off = utils.get_padded_dataset_weight(
        eta, attrs, coef={"r": 0.0, "l": 0.15, "b": 0.15}, min_weight=0.0, rng_seed=0
    )
    assert np.allclose(off, 1.0), "coef['r']=0 must disable the radial taper"


def test_cap_weight_preserves_expected_total_and_does_not_mutate():
    rng = np.random.default_rng(0)
    w = rng.uniform(0.0, 0.3, size=200_000)
    original = w.copy()
    capped = utils.cap_weight(w, min_weight=0.1, rng_seed=1)

    assert np.array_equal(w, original), "cap_weight must not modify its input"
    assert np.all((capped == 0.0) | (capped >= 0.1 - 1e-12))
    # Thinning is unbiased: the expected total weight is preserved.
    assert capped.sum() == pytest.approx(original.sum(), rel=0.02)
