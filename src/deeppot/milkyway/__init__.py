"""The Milky Way application of Deep Potential.

Everything here is specific to the Galaxy or to Gaia's view of it: the sample builder, the survey's reach and masks,
dust maps, published values, reference mass models and the figures that compare a fit with them. The method itself
lives one level up and does not depend on this package; another system gets a subpackage of its own beside this one.

    gaia_dataset                  Gaia tables -> the training sample, with its astrometry and quality cuts
    selection_function            the survey's reach, and the masks a potential is trusted inside
    literature                    every published number the library uses, one row each (python -m ...literature)
    galactic_context              dust maps, spiral arms, the warp, drawn over a fit
    reference_potentials          published mass models as potentials on the library's interface
    mw2022_comparison             a fit against MilkyWayPotential2022
    clearpotential_projections    the R-z and x-y projection figures of a fit
    potential_exploration, tracer_density_exploration    further views of a fitted potential and tracer density
"""
