# Applying Deep Potential to another system

The method needs only a sample of tracers in phase space and the assumption that their
distribution is stationary in some frame. The code was grown on the Milky Way, and part of
it still assumes the Milky Way's geometry. This page says where code for a new system
goes, what the core assumes today, and how to work within or around each assumption.

## Where things go

```
src/deeppot/             the method: flows, sampling, the potential fit, denoising, search
src/deeppot/milkyway/    the Milky Way application: the Gaia sample builder, dust maps,
                         published values, reference potentials, comparison figures
src/deeppot/<system>/    your application
```

Two rules keep the applications from tangling:

1. **Application code lives in its own subpackage.** Building the catalogue from a survey,
   the system's adopted constants, its reference models and its figures go in
   `deeppot/<system>/`. `deeppot.milkyway` is the model to follow.
2. **The method never imports an application.** A test enforces it
   (`tests/test_package.py::test_the_method_does_not_import_an_application`). It carries a
   short list of couplings that exist today, which is meant to shrink; do not add to it.

When your system needs the method itself to change (another dimensionality, a general
centre), that change belongs in the core, with a test, so that every application gets it.
Send it as its own pull request, separate from your application code.

Runs, data and study scripts are not tracked: they stay in your working copy under
`runs/`, `data/` and `experiments/` ([running.md](running.md)).

## What the core assumes today

Each item names where the assumption sits in the code.

### 1. Six phase-space coordinates

The flows model f(x, v) with three positions and three velocities.
`ConditionalPhaseSpaceFlow` (`flow_ot_flow_matching_conditional.py`) refuses data that are
not six-dimensional, and the sampling and gradient code splits `eta` at column 3.

This is more than a shape check. The potential is found from the residual of the
collisionless Boltzmann equation (`potential.cbe_residual`),

    R = (v − u) · ∂ln p/∂x − (∇Φ + w) · ∂ln p/∂v − (v − u) · ∂ln n/∂x,

which needs the gradient of p(v | x) with respect to all three velocity components at
every point. A sample that lacks one coordinate (no line-of-sight velocity, or no
distance) does not give that gradient directly. Using such data is an extension of the
method, not a configuration: the missing coordinate has to be modelled, for example as a
latent variable with a very wide error in the EM stage, and whether the data then
constrain the potential has to be shown on a mock first.

### 2. The observer at the origin

The catalogue's volume (`utils.get_index_of_points_inside_attrs`) and the mask
(`utils.get_mask_eta`) are defined as seen from the origin of `eta`: a radial range, a box
in longitude and latitude, a largest distance per HEALPix pixel. That is the natural way
to describe where a survey is complete.

A distant system fits this as it is: a `cone` volume (a box on the sky times a range of
distance), or a mask that is zero outside the system's footprint.

### 3. The system's centre on the x axis and its rotation about z

`potential.FrameShift` writes the frame in which the distribution is stationary as a
rotation about an axis parallel to the data's z axis, through a centre at (r0, 0, 0) that
moves at (v0_x, v0_y, v0_z). For the Milky Way in Galactic coordinates this is exact by
construction. The same convention is assumed by `df.velocity_frame`, by
`deeppot.velocity_mixture` and by the R, z and azimuth of the figures.

For another system there are two ways to meet it without changing the code:

- **Rotate the data.** The collisionless Boltzmann equation is unchanged by a rigid
  rotation of positions and velocities together. A rotation about the observer can put
  the system's centre on the +x axis. It can put the rotation axis along z as well only
  if that axis is perpendicular to the line of sight, as it is for the Milky Way's centre.
- **Work in the system's own coordinates.** Translate and rotate `eta` so that the origin
  is the system's centre, z is its rotation axis and the velocities are relative to its
  centre, then set `r0 = 0` and `v0 = 0` in `frameshift_opts`. This works for any
  inclination, and it is what [examples/plummer/](../examples/plummer/) does. The price is
  item 2: the origin is no longer the observer, so the volume attributes and masks no
  longer describe the survey's footprint. Declare a volume that is simple in the system's
  coordinates (a sphere or cylinder about its centre) and check by hand that the sample
  is trustworthy inside it.

A general centre and axis in `FrameShift` is the proper fix and a welcome change to the
core.

### 4. Milky Way defaults in general-purpose modules

Several modules outside `deeppot/milkyway/` still carry Milky Way numbers as defaults: the
Sun's height `utils.DEFAULT_Z_SUN`, a solar radius of 8.277 kpc in the benchmarking and
projection code, fixed Gaia figure ranges in `potential_benchmarking.py` and
`projections.py`. None of them enters a fit: `options.json` sets the frame, and the
potential and density networks know nothing of the Galaxy. They do enter figures.

So for a new system, start with no `plots:` block in `config.yaml` and draw your own
figures from the saved models, as `examples/plummer/compare.py` does. The suites
`clearpotential_projections`, `mw2022_comparison` and `projections_*` are Milky Way
figures.

### 5. The measurement model of the EM stage

`deeppot.denoising` removes measurement errors for Gaia-like astrometry: positions on the
sky, a parallax, two proper motions and a radial velocity, with the distance coming from
the parallax (`deeppot.astrometry`, `denoising/proposal.py`). Its driver also reads one
Milky Way helper (`milkyway.gaia_dataset.keep_sigma_plx`). A system whose distances come
from another measurement needs its own measurement model there.

## A first run on a new system

1. Run [examples/plummer/](../examples/plummer/) to check the installation and to see a
   run from start to finish.
2. Write the catalogue ([data_format.md](data_format.md)) in kpc and 100 km/s, in
   coordinates that meet item 3. Shuffle the rows. Keep a margin of stars outside the
   declared volume.
3. **Make a mock before touching the data's result.** Draw a sample from a model of your
   system with a known potential, give it the footprint and the errors of your data, and
   run exactly the pipeline you will run on the data. Without it there is no way to tell
   a feature of the system from a feature of the method. The Milky Way analyses were
   each checked this way.
4. Copy the example's `options.json`, set the frame in `frameshift_opts`, and make a run
   directory named `<data>_<sample>_<case>`. Start with the frame's rotation fixed; free
   it once the rest is understood.
5. Search the hyperparameters ([running.md](running.md), "Choosing hyperparameters"):
   settings tuned on one dataset do not carry to another size or geometry.
6. Fit twice with different seeds before comparing anything: the difference between the
   two is the smallest difference you can read.
