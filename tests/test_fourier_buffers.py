"""The fixed arrays of the feature encoders are not trained. Tiny models, seconds.

FourierFeatures.freqs (every time encoder, and FiLM's position encoder) and the wavevectors
and phases of Integrated3DFourierFeatures are fixed by construction, but until November
2026 `custom_filter_spec` handed them to the optimizer with the weights. They are now
frozen unless `train_fourier_freqs` asks otherwise, which a training state written before
then needs to resume (test_flow_resume.py covers that rule).
"""
import pytest

jax = pytest.importorskip("jax")
# conftest.py puts the in-process tests on the CPU.
import jax.numpy as jnp
import equinox as eqx

from deeppot.flow_ot_flow_matching_conditional import custom_filter_spec, FOURIER_BUFFERS
from deeppot.flow_vector_fields import FilmFourierResMLP, IntFourierResNet, SHPosTimeResMLP

NETS = {
    "film": lambda k: FilmFourierResMLP(k, input_dim=3, width_size=8, depth=2, time_embedding_dim=4,
                                        pos_embedding_dim=4, pos_max_freq=4.0, film_width=8, film_depth=1,
                                        cond_dim=3, film_on_condition=True),
    "sh": lambda k: SHPosTimeResMLP(k, input_dim=3, width_size=8, depth=1, time_embedding_dim=4, sh_max_l=2,
                                    pos_mean=jnp.zeros(3), pos_std=jnp.ones(3)),
    "intfourier": lambda k: IntFourierResNet(k, input_dim=3, width_size=8, depth=1, time_embedding_dim=4),
}


def trainable_names(net, train_fourier_freqs):
    """{attribute name of the leaf: trainable} over the net's array leaves."""
    spec = custom_filter_spec(net, train_fourier_freqs)
    out = {}
    for path, flag in jax.tree_util.tree_leaves_with_path(spec):
        name = path[-1].name if isinstance(path[-1], jax.tree_util.GetAttrKey) else None
        out.setdefault(name, set()).add(flag)
    return out


@pytest.mark.parametrize("name", NETS)
def test_the_fourier_buffers_are_frozen_by_default(name):
    net = NETS[name](jax.random.key(0))
    frozen = trainable_names(net, False)
    present = set(FOURIER_BUFFERS) & set(frozen)
    assert present, "the net should hold at least one Fourier buffer"
    assert all(frozen[b] == {False} for b in present)
    assert frozen.get("weight") == {True}
    assert all(frozen[b] == {False} for b in ("pos_mean", "pos_std") if b in frozen)

    legacy = trainable_names(net, True)
    assert all(legacy[b] == {True} for b in present)
    assert all(legacy[b] == {False} for b in ("pos_mean", "pos_std") if b in legacy)


def test_the_partition_leaves_the_frequencies_out_of_the_parameters():
    net = NETS["film"](jax.random.key(0))
    params, static = eqx.partition(net, custom_filter_spec(net))
    assert params.time_encoder.freqs is None and params.pos_encoder.freqs is None
    assert static.time_encoder.freqs is net.time_encoder.freqs
