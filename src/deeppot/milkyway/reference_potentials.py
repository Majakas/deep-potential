"""Fixed published Milky Way mass models, differentiable by JAX.

Coordinates are Sun-centred kpc, with the Galactic centre at (+r0, 0, 0);
Phi is in (100 km/s)^2. These are reference models, never fits of the legacy
``AnalyticPotential``. MWPotential2014 retains its canonical 8 kpc / 220 km/s
normalization even when the coordinate origin uses a different solar radius.

The 2022 parameters and expanded positive-density, sech^2 MN3 disk coefficients
are those of Gala 1.12.0 MilkyWayPotential(version='v2'). No Gala/galpy runtime
dependency is required. The singular Galactic centre is outside the 4 kpc survey.
For MW2022 with its parameters free, see `parametric_potential` (preset `MW2022`).

Sources: galpy MWPotential2014 (Bovy 2015) and
https://gala.adrian.pw/en/latest/_modules/gala/potential/potential/builtin/special.html
"""
import math

import equinox as eqx
import jax.numpy as jnp
from jax.scipy.special import gammainc, gammaincc
from scipy.special import gammainc as scipy_gammainc

# The component formulas live once, in parametric_potential, the trainable counterpart.
from deeppot.parametric_potential import G_NATIVE, hernquist, miyamoto_nagai, nfw


class MWReferencePotential(eqx.Module):
    """MWPotential2014 or MilkyWayPotential2022, with fixed physical parameters."""

    name: str = eqx.field(static=True)
    r0: float = eqx.field(static=True)
    disks: tuple = eqx.field(static=True)  # (GM, a, b), retaining signed MN3 masses
    halo: tuple = eqx.field(static=True)   # (GM, r_s)
    hernquist: tuple = eqx.field(static=True)
    cutoff_gm: float = eqx.field(static=True)

    def __init__(self, name, r0=8.277, **kwargs):
        self.name, self.r0 = str(name), float(r0)
        self.cutoff_gm = 0.0
        self.hernquist = ()
        if name == 'MWPotential2014':
            # Published fractions of v_c^2 at R=8 kpc: disk .60, halo .35, bulge .05.
            R, vc2 = 8.0, 220.0**2 / 1e4
            disk_gm = .60*vc2*(R**2 + (3.0 + .28)**2)**1.5/R**2
            halo_gm = .35*vc2*R/(math.log1p(R/16) - R/(R + 16))
            self.cutoff_gm = float(.05*vc2*R/scipy_gammainc(.6, (R/1.9)**2))
            self.disks = ((disk_gm, 3.0, .28),)
            self.halo = (halo_gm, 16.0)
        elif name == 'MilkyWayPotential2022':
            masses = (7872306998.700792, -275625221944.33154, 320618418897.9487)
            radii = (1.5259431976529216, 6.782764436261113, 5.894799616164217)
            self.disks = tuple((G_NATIVE*m, a, .20663742603550295) for m, a in zip(masses, radii))
            self.halo = (G_NATIVE*5.5427e11, 15.626)
            self.hernquist = ((G_NATIVE*5e9, 1.0), (G_NATIVE*1.8142e9, .0688867))
        else:
            raise ValueError(f'Unknown fixed Milky Way reference: {name}')

    def __call__(self, q):
        x, y, z = q - jnp.array([self.r0, 0., 0.], dtype=q.dtype)
        R2 = x*x + y*y
        r = jnp.sqrt(R2 + z*z)
        phi = nfw(r, *self.halo)
        for gm, a, b in self.disks:
            phi += miyamoto_nagai(R2, z, gm, a, b)
        for gm, c in self.hernquist:
            phi += hernquist(r, gm, c)
        if self.cutoff_gm:
            # rho ~ r^-1.8 exp[-(r/1.9)^2]; total-mass normalization.
            t = (r/1.9)**2
            outer_shells = math.gamma(.1)/math.gamma(.6)*gammaincc(.1, t)/1.9
            phi -= self.cutoff_gm*(gammainc(.6, t)/r + outer_shells)
        return phi


def substitute_reference(source, model_dir, name):
    """Replace only Phi, preserving fitted tracer density and reference-frame terms.

    Non-stationarity is a direct substitution diagnostic, not an optimized fit of
    n or Omega for the analytic model. The returned model uses normal save/load.
    """
    import jax
    from deeppot.potential import PotentialModel

    model = PotentialModel(
        key=jax.random.PRNGKey(0), model_dir=str(model_dir),
        phi_params=dict(type='MWReference', name=name, r0=float(source.frameshift_model.r0)),
        frameshift_params=source.metadata['frameshift_params'],
        selection_function_params=source.metadata['selection_function_params'],
    )
    model = eqx.tree_at(lambda m: (m.frameshift_model, m.log_selection_function_model), model,
                        (source.frameshift_model, source.log_selection_function_model))
    model.metadata.update(reference_model_name=name,
                          auxiliary_terms='copied from source fit; n and Omega not refitted')
    return model
