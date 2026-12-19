# Applying Deep Potential to another system

The method requires a sample of tracers in phase space and the assumption that their
distribution is stationary in some frame. The code was developed for the Milky Way, and parts
of it still assume the geometry of the Milky Way. This page describes where the code for a new
system belongs, which assumptions the core currently makes, and how to work with each of them.

## Package structure

```
src/deeppot/             the method: flows, sampling, the potential fit, denoising, search
src/deeppot/milkyway/    the Milky Way application: the Gaia sample builder, dust maps,
                         published values, reference potentials, comparison figures
src/deeppot/<system>/    the application for another system
```

Two rules keep the method and the applications separate:

1. Application code belongs in its own subpackage. The construction of the catalogue from a
   survey, the adopted constants of the system, its reference models and its figures go in
   `deeppot/<system>/`. `deeppot.milkyway` serves as the example.
2. The method does not import an application. This is checked by
   `tests/test_package.py::test_the_method_does_not_import_an_application`. The test contains a
   short list of existing exceptions, which should be reduced over time and not extended.

If a system requires a change to the method itself, such as a different dimensionality or a
general centre, the change belongs in the core, with a test, so that it is available to every
application. Such changes should be submitted as separate pull requests, apart from application
code.

Runs, data and analysis scripts are not tracked. They are kept in the working copy under
`runs/`, `data/` and `experiments/` (see [running.md](running.md)).

## Current assumptions of the core

### 1. Six phase-space coordinates

The flows model f(x, v) with three positions and three velocities.
`ConditionalPhaseSpaceFlow` (`flow_ot_flow_matching_conditional.py`) rejects data that are not
six-dimensional, and the sampling and gradient code splits `eta` at column 3.

This is a requirement of the method and not only of the implementation. The potential is
determined from the residual of the collisionless Boltzmann equation (`potential.cbe_residual`),

    R = (v − u) · ∂ln p/∂x − (∇Φ + w) · ∂ln p/∂v − (v − u) · ∂ln n/∂x,

which contains the gradient of p(v | x) with respect to all three velocity components at every
point. A sample without one coordinate (no line-of-sight velocity, or no distance) does not
provide that gradient directly. Using such data requires an extension of the method: the missing
coordinate has to be modelled, for example as a latent variable with a very large uncertainty in
the denoising stage. Whether the data then constrain the potential should first be tested on a
mock.

### 2. Observer at the origin

The volume of the catalogue (`utils.get_index_of_points_inside_attrs`) and the mask
(`utils.get_mask_eta`) are defined as seen from the origin of `eta`: a radial range, a range in
longitude and latitude, or a largest distance per HEALPix pixel. This matches the way the
completeness of a survey is usually described.

A distant system can be described in this form without changes, using a `cone` volume (a range
on the sky and a range in distance) or a mask that is zero outside the footprint of the system.

### 3. Centre on the x axis, rotation about z

`potential.FrameShift` describes the frame in which the distribution is stationary as a rotation
about an axis parallel to the z axis of the data, passing through a centre at (r0, 0, 0) that
moves with velocity (v0_x, v0_y, v0_z). For the Milky Way in Galactic coordinates this holds by
construction. The same convention is assumed by `df.velocity_frame`, by
`deeppot.velocity_mixture`, and by the R, z and azimuth coordinates of the figures.

For another system, the convention can be satisfied in two ways without changing the code:

- Rotate the data. The collisionless Boltzmann equation is invariant under a rigid rotation
  applied to positions and velocities together. A rotation about the observer can place the
  centre of the system on the +x axis. It can also align the rotation axis with z, but only if
  that axis is perpendicular to the line of sight.
- Use the coordinates of the system. Translate and rotate `eta` so that the origin is the centre
  of the system, z is its rotation axis and the velocities are relative to its centre, and set
  `r0 = 0` and `v0 = 0` in `frameshift_opts`. This works for any inclination and is the approach
  of [examples/plummer/](../examples/plummer/). In this case the origin is no longer the
  observer (item 2), so the volume attributes and masks no longer describe the footprint of the
  survey. The declared volume should then be simple in the coordinates of the system (a sphere
  or a cylinder about its centre), and the completeness of the sample inside it has to be
  verified separately.

Support for a general centre and axis in `FrameShift` would remove this restriction, and a
contribution of this kind to the core is welcome.

### 4. Milky Way defaults in general-purpose modules

Several modules outside `deeppot/milkyway/` use Milky Way values as defaults: the height of the
Sun (`utils.DEFAULT_Z_SUN`), a solar radius of 8.277 kpc in the benchmarking and projection
code, and fixed axis ranges for Gaia figures in `potential_benchmarking.py` and
`projections.py`. These values affect figures only. They do not enter a fit: the frame is set in
`options.json`, and the potential and density networks contain no information about the Galaxy.

For a new system it is therefore advisable to start without a `plots:` block in `config.yaml`
and to draw figures from the saved models, as `examples/plummer/compare.py` does. The suites
`clearpotential_projections`, `mw2022_comparison` and `projections_*` are specific to the Milky
Way.

### 5. Measurement model of the denoising stage

`deeppot.denoising` corrects for measurement errors in Gaia-like astrometry: positions on the
sky, a parallax, two proper motions and a radial velocity, with the distance derived from the
parallax (`deeppot.astrometry`, `denoising/proposal.py`). Its driver also uses one Milky Way
helper (`milkyway.gaia_dataset.keep_sigma_plx`). A system whose distances come from a different
kind of measurement requires its own measurement model.

## First run on a new system

1. Run [examples/plummer/](../examples/plummer/) to verify the installation and to see a
   complete run.
2. Write the catalogue ([data_format.md](data_format.md)) in kpc and 100 km/s, in coordinates
   that satisfy item 3. Shuffle the rows, and include a margin of stars outside the declared
   volume.
3. Validate the pipeline on a mock before interpreting results from the data. Draw a sample from
   a model of the system with a known potential, apply the footprint and the uncertainties of
   the data, and run the same pipeline that will be run on the data. Without this test, features
   of the system cannot be distinguished from artefacts of the method. The Milky Way analyses
   were validated in this way.
4. Copy `options.json` from the example, set the frame in `frameshift_opts`, and create a run
   directory named `<data>_<sample>_<case>`. Keep the rotation rate of the frame fixed at first,
   and free it once the other parts of the fit are understood.
5. Search the hyperparameters ([running.md](running.md), "Hyperparameter search"). Settings
   selected on one dataset do not transfer to a dataset of a different size or geometry.
6. Repeat the fit with a different seed before comparing variants. The difference between the
   two repeats is the smallest difference that can be interpreted.
