"""Published-package force/Poisson-density fixtures, independent of our formulas."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deeppot.potential import PotentialModel
from deeppot.milkyway.reference_potentials import MWReferencePotential, substitute_reference


@pytest.mark.parametrize('name,acc,lap', [
    ('MWPotential2014',
     [[.5806688161261695, 0, 0], [.7997933105766749, -.1332988850961125, -.24764397682346903],
      [.42282705242040436, .08456541048408087, .10649081654831534]],
     [.5007121224059811, .31170636994631745, .03193994909605091]),
    ('MilkyWayPotential2022',
     [[.6347184827754775, 0, 0], [.8284403338458247, -.13807338897430413, -.2783315626440776],
      [.4699208851588053, .09398417703176105, .10499680511434413]],
     [.6681839309261897, .27402564301479976, .03776683488802234]),
])
def test_published_forces_and_density(name, acc, lap):
    # galpy 1.12.1 MWPotential2014 (8 kpc / 220 km/s), Gala 1.12.0 MWP v2.
    # Acceleration in (100 km/s)^2/kpc; Laplacian in (100 km/s)^2/kpc^2.
    q = jnp.array([[0, 0, 0], [2.277, 1, .35], [-1.723, -2, -1]], dtype=jnp.float32)
    model = MWReferencePotential(name)
    got_acc = -jax.vmap(jax.grad(model))(q)
    got_lap = jax.vmap(lambda x: jnp.trace(jax.hessian(model)(x)))(q)
    np.testing.assert_allclose(got_acc, acc, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(got_lap, lap, rtol=2e-5)
    # Moving the coordinate origin must translate the model without rescaling it.
    shifted = MWReferencePotential(name, r0=9.0)
    np.testing.assert_allclose(jax.vmap(shifted)(q + jnp.array([.723, 0, 0])),
                               jax.vmap(model)(q), rtol=1e-6)


@pytest.mark.parametrize('name', ['MWPotential2014', 'MilkyWayPotential2022'])
def test_substitution_checkpoint_roundtrip(tmp_path, name):
    source = PotentialModel(jax.random.PRNGKey(14), str(tmp_path/'source'),
                            dict(type='MLP', width=8, depth=1),
                            frameshift_params=dict(omega=-.4, r0=8.277),
                            selection_function_params=dict(type='MLP', width=8, depth=1))
    reference = substitute_reference(source, tmp_path/'reference', name)
    for attr in ('frameshift_model', 'log_selection_function_model'):
        a, b = [getattr(m, attr) for m in (source, reference)]
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
            np.testing.assert_array_equal(x, y)
    reference.save()
    loaded, _ = PotentialModel.load(tmp_path/'reference', load_history=False)
    q = jnp.array([.3, -.2, .1])
    np.testing.assert_equal(loaded.phi_model(q), reference.phi_model(q))
    assert loaded.phi_model.net.name == name
