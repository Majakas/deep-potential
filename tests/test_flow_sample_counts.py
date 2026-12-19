"""`flow_sampling.flow_sample_counts`: the per-flow shares of an ensemble draw.

The function was factored out of `sample_from_different_flows` so the projection figures can
find the per-flow blocks of a draw. It must give exactly the numbers the sampler gave before,
so `_old_arithmetic` below is that code, copied, and the tests compare against it.
"""

from __future__ import annotations

import pytest

from deeppot.flow_sampling import flow_sample_counts


def _old_arithmetic(attrs_list, n_samples):
    tot_n = sum([attrs["n"] for attrs in attrs_list])
    nflow_samples = [(attrs["n"] * n_samples) // tot_n for attrs in attrs_list]
    nflow_samples[0] += n_samples - sum(nflow_samples)
    return nflow_samples


def _attrs(*ns):
    return [{"n": n} for n in ns]


def test_equal_training_counts_give_equal_shares():
    """The 4-flow baseline: four flows on the same rows, 4,194,304 master rows -> 1,048,576 each."""
    assert flow_sample_counts(_attrs(5_000_000) * 4, 4_194_304) == [1_048_576] * 4


def test_shares_follow_training_counts():
    """Unequal n: shares proportional to n (here exactly 1:2:5)."""
    assert flow_sample_counts(_attrs(100, 200, 500), 800) == [100, 200, 500]


def test_remainder_goes_to_flow_zero():
    """1000 over three equal flows: 333 each, the 1 left over goes to flow 0."""
    assert flow_sample_counts(_attrs(7, 7, 7), 1000) == [334, 333, 333]


@pytest.mark.parametrize(
    "ns, n_samples",
    [
        ((10,), 17),
        ((10, 10), 1),
        ((3, 5, 11, 13), 1_048_576),
        ((5_383_993, 5_383_993, 4_000_001), 1_000_003),
        ((1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), 1_048_576),
    ],
)
def test_matches_the_sampler_arithmetic_and_sums_to_n(ns, n_samples):
    """Identical to the code it replaced, and the shares always add up to the request."""
    attrs = _attrs(*ns)
    counts = flow_sample_counts(attrs, n_samples)
    assert counts == _old_arithmetic(attrs, n_samples)
    assert sum(counts) == n_samples
    assert all(c >= 0 for c in counts)


def test_does_not_modify_its_input():
    attrs = _attrs(3, 5)
    flow_sample_counts(attrs, 100)
    assert attrs == _attrs(3, 5)


# ---------------------------------------------------------------------------
# sample_blocks: the layout a draw writes into its file's attributes
# ---------------------------------------------------------------------------

from deeppot.flow_sampling import sample_blocks


def test_sample_blocks_without_uniform_rows_is_the_flows_shares():
    assert sample_blocks(_attrs(5_000_000) * 4, 4_194_304) == (0, [1_048_576] * 4)
    assert sample_blocks(_attrs(7, 7, 7), 1000) == (0, [334, 333, 333])


@pytest.mark.parametrize("fraction, n_samples", [(0.25, 1000), (0.5, 4_194_304), (0.3, 1_000_003), (0.9, 10)])
def test_sample_blocks_uniform_rows_come_out_of_the_request(fraction, n_samples):
    """`draw_samples` takes int(fraction * n) uniform rows and the flows draw the rest; the blocks add up to the draw."""
    attrs = _attrs(5, 5, 5, 5)
    n_uniform, counts = sample_blocks(attrs, n_samples, fraction)
    assert n_uniform == int(fraction * n_samples)
    assert counts == flow_sample_counts(attrs, n_samples - n_uniform)
    assert n_uniform + sum(counts) == n_samples


def test_sample_blocks_of_a_purely_uniform_draw_needs_no_training_counts():
    assert sample_blocks([{}, {}], 100, 1.0) == (100, [0, 0])
