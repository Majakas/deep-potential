"""The architecture version of the conditional flow. Tiny models, seconds.

Version 1 is the layout every flow saved before November 2026 was trained with. In it,
`SHPosTimeResMLP` in the spatial flow splits its 3D state into "position" z[:1] and
"velocity" z[1:], so its spherical harmonics see a point built from z[0] alone. Likewise
`FilmFourierResMLP` in the velocity flow builds its FiLM parameters from z[:1], a velocity
component, rather than from the position it is conditioned on. Version 2 fixes both. A
checkpoint carries its version in metadata.json, and one without it is version 1, so old
flows keep the behaviour they were trained with.
"""
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
# conftest.py puts the in-process tests on the CPU.
import jax.numpy as jnp

from deeppot import flow_ot_flow_matching_conditional as foc
from deeppot.flow_matching_conditional import resumed_arch_version, save_train_state

MEAN = jnp.array([1.0, -2.0, 0.5, 0.1, 2.2, -0.3])
STD = jnp.array([2.0, 3.0, 0.4, 0.5, 0.6, 0.7])
SPATIAL = {"type": "SHPosTimeResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4, "sh_max_l": 2,
           "normalize_SH": True, "include_SH": True, "include_r2": False,
           "pos_mean": [1.0, -2.0, 0.5], "pos_std": [2.0, 3.0, 0.4]}
VELOCITY = {"type": "FilmFourierResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4,
            "pos_embedding_dim": 4, "pos_max_freq": 4.0, "film_width": 8, "film_depth": 1}


def make(arch_version=foc.ARCH_VERSION, model_dir="", spatial=SPATIAL, velocity=VELOCITY, seed=0):
    return foc.ConditionalPhaseSpaceFlow(jax.random.key(seed), MEAN, STD, dict(spatial), dict(velocity),
                                         model_dir=str(model_dir), arch_version=arch_version)


def net(flow):
    return flow.flow.bijection[0].dynamics_net


def test_version_1_keeps_the_legacy_split():
    m = make(1)
    assert m.arch_version == 1
    assert net(m.spatial_flow).pos_dim == 1
    assert not net(m.conditional_velocity_flow).film_on_condition


def test_version_2_spatial_harmonics_see_the_whole_position():
    sp = net(make(2).spatial_flow)
    assert sp.pos_dim == 3 and sp.vel_dim == 0
    # Two states that differ only in z[1] and z[2]: version 1 gives its harmonics the same
    # input for both, version 2 does not.
    z1, z2 = jnp.array([0.3, -1.2, 0.7]), jnp.array([0.3, 0.4, -0.9])
    old = net(make(1).spatial_flow)
    assert np.allclose(old.sh_input(z1), old.sh_input(z2))
    assert not np.allclose(sp.sh_input(z1), sp.sh_input(z2))
    assert np.allclose(sp.sh_input(z1), z1 * jnp.array(SPATIAL["pos_std"]) + jnp.array(SPATIAL["pos_mean"]))


def test_version_2_film_reads_the_condition_not_the_state():
    vel = net(make(2).conditional_velocity_flow)
    z1, z2 = jnp.array([0.3, -1.2, 0.7]), jnp.array([-1.0, 0.4, 2.0])
    c1, c2 = jnp.array([0.1, 0.2, 0.3]), jnp.array([-0.5, 0.2, 0.3])
    g11, _ = vel.film_parameters(z1, c1)
    g21, _ = vel.film_parameters(z2, c1)
    g12, _ = vel.film_parameters(z1, c2)
    assert np.allclose(g11, g21) and not np.allclose(g11, g12)
    old = net(make(1).conditional_velocity_flow)
    o11, _ = old.film_parameters(z1, c1)
    o12, _ = old.film_parameters(z1, c2)
    o21, _ = old.film_parameters(z2, c1)
    assert np.allclose(o11, o12) and not np.allclose(o11, o21)


@pytest.mark.parametrize("version", [1, 2])
def test_save_and_load_keep_the_version_and_the_density(tmp_path, version):
    m = make(version, tmp_path)
    m.save()
    eta = jnp.array([[1.0, -1.0, 0.4, 0.0, 2.0, -0.2], [2.0, -3.0, 0.6, 0.5, 1.8, 0.1]])
    loaded, _ = foc.ConditionalPhaseSpaceFlow.load(tmp_path)
    assert loaded.arch_version == version
    assert np.allclose(jax.vmap(m.log_prob)(eta), jax.vmap(loaded.log_prob)(eta), rtol=1e-6, atol=1e-6)


def test_metadata_without_a_version_loads_as_version_1(tmp_path):
    make(1, tmp_path).save()
    meta_path = tmp_path / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta.pop("arch_version")
    meta_path.write_text(json.dumps(meta))
    loaded, _ = foc.ConditionalPhaseSpaceFlow.load(tmp_path)
    assert loaded.arch_version == 1 and net(loaded.spatial_flow).pos_dim == 1


def test_stitching_refuses_a_mix_of_versions(tmp_path):
    with pytest.raises(ValueError, match="arch_version"):
        foc.ConditionalPhaseSpaceFlow.from_components(make(1), make(2), str(tmp_path))
    both = foc.ConditionalPhaseSpaceFlow.from_components(make(2), make(2, seed=1), str(tmp_path))
    assert both.arch_version == 2


def test_version_2_refuses_a_type_that_splits_a_3d_state_in_halves():
    bad = {"type": "FactorizedResMLP", "width": 8, "depth": 1, "time_embedding_dim": 4,
           "nn_pos_width": 4, "nn_pos_depth": 1, "nn_vel_width": 4, "nn_vel_depth": 1}
    with pytest.raises(ValueError, match="FactorizedResMLP"):
        make(2, spatial=bad)
    make(1, spatial=bad)


def test_a_resumed_run_takes_the_version_it_was_started_with(tmp_path):
    assert resumed_arch_version(tmp_path) is None
    save_train_state(tmp_path / "train_state_spatial.npz", {"a": np.zeros(2)}, {"which_flow": "spatial"})
    assert resumed_arch_version(tmp_path) == 1
    save_train_state(tmp_path / "train_state_spatial.npz", {"a": np.zeros(2)}, {"arch_version": 2})
    assert resumed_arch_version(tmp_path) == 2
    (tmp_path / "metadata.json").write_text(json.dumps({"input_dim": 6}))
    assert resumed_arch_version(tmp_path) == 1
