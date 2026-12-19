"""The options that restrict the FiLM path of `FilmFourierResMLP`. Tiny models, seconds.

`film_bottleneck` sends every modulation through k functions of the position and
`film_zero_init` starts the network unmodulated (see the class docstring). Both default to
the layout every flow was trained with until November 2026, which must not change: running
searches and saved flows depend on it.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
# conftest.py puts the in-process tests on the CPU.
import jax.numpy as jnp
import equinox as eqx

from deeppot import flow_ot_flow_matching_conditional as foc
from deeppot.flow_vector_fields import FilmFourierResMLP

KW = dict(input_dim=3, width_size=8, depth=2, time_embedding_dim=4, pos_embedding_dim=4,
          pos_max_freq=4.0, film_width=8, film_depth=1, cond_dim=3, film_on_condition=True)
CONDS = jax.random.normal(jax.random.key(1), (40, 3))
Z = jnp.array([0.3, -1.2, 0.7])


def film_matrix(net):
    """The FiLM parameters at each of CONDS, flattened: (len(CONDS), 2 * depth * width)."""
    g, b = jax.vmap(lambda c: net.film_parameters(Z, c))(CONDS)
    return np.concatenate([np.asarray(g).reshape(len(CONDS), -1), np.asarray(b).reshape(len(CONDS), -1)], axis=1)


def test_the_default_layout_draws_the_parameters_it_always_did():
    key = jax.random.key(0)
    net = FilmFourierResMLP(key, **KW)
    assert net.film_head is None
    film_key, _ = jax.random.split(key)
    ref = eqx.nn.MLP(net.pos_encoder.out_dim, 2 * 2 * 8, 8, 1, activation=jax.nn.silu, key=film_key)
    for a, b in zip(jax.tree_util.tree_leaves(net.film_net), jax.tree_util.tree_leaves(ref)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("bottleneck", [None, 2])
def test_zero_init_starts_unmodulated(bottleneck):
    net = FilmFourierResMLP(jax.random.key(0), **KW, film_bottleneck=bottleneck, film_zero_init=True)
    m = film_matrix(net)
    half = m.shape[1] // 2
    assert np.all(m[:, :half] == 1.0) and np.all(m[:, half:] == 0.0)


def test_a_bottleneck_of_k_leaves_k_functions_of_position():
    # gamma - 1 and beta are H e(x) + c over every block, so over many positions the
    # matrix of FiLM parameters has rank at most k + 1 (the +1 is the head's bias).
    k = 2
    restricted = film_matrix(FilmFourierResMLP(jax.random.key(0), **KW, film_bottleneck=k))
    assert np.linalg.matrix_rank(restricted, tol=1e-5) <= k + 1
    full = film_matrix(FilmFourierResMLP(jax.random.key(0), **KW))
    assert np.linalg.matrix_rank(full, tol=1e-5) > k + 1


def test_a_restricted_flow_saves_and_loads(tmp_path):
    mean = jnp.array([1.0, -2.0, 0.5, 0.1, 2.2, -0.3])
    std = jnp.array([2.0, 3.0, 0.4, 0.5, 0.6, 0.7])
    spatial = {"type": "FourierTimeResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4}
    velocity = {"type": "FilmFourierResMLP", "width": 8, "depth": 2, "time_embedding_dim": 4,
                "pos_embedding_dim": 4, "pos_max_freq": 4.0, "film_width": 8, "film_depth": 1,
                "film_bottleneck": 3}
    m = foc.ConditionalPhaseSpaceFlow(jax.random.key(0), mean, std, spatial, velocity, model_dir=str(tmp_path))
    assert m.conditional_velocity_flow.flow.bijection[0].dynamics_net.film_head is not None
    m.save()
    loaded, _ = foc.ConditionalPhaseSpaceFlow.load(tmp_path)
    eta = jnp.array([[1.0, -1.0, 0.4, 0.0, 2.0, -0.2], [2.0, -3.0, 0.6, 0.5, 1.8, 0.1]])
    assert np.allclose(jax.vmap(m.log_prob)(eta), jax.vmap(loaded.log_prob)(eta), rtol=1e-6, atol=1e-6)
