# Input data

A run reads one catalogue file, and optionally a mask file. Both are HDF5. This page is
the contract: what the files hold, in which units, and which parts are optional.
`deeppot.utils.load_training_data` is the reader, and
[examples/plummer/make_data.py](../examples/plummer/make_data.py) writes the smallest
valid catalogue.

## The catalogue

| Dataset | Shape | Meaning |
|---|---|---|
| `eta` | (n, 6) | phase-space coordinates, one row per star: x, y, z, v_x, v_y, v_z |
| `weights` | (n,) | per-star weight in the flow's likelihood; write ones if you have none |
| `eta_train`, `eta_val` | (n_t, 6), (n_v, 6) | optional: your own training and validation split |
| `weights_train`, `weights_val` | (n_t,), (n_v,) | the weights of that split |

Without `eta_train` and `eta_val`, the first `validation_frac` of the rows (an option of
the model, 0.25 by default) are the validation set, so **the rows must be in random
order**. Supply your own split when rows are not exchangeable, for example when stars were
duplicated to flatten a selection function: a duplicate must not sit on both sides.

Everything is read as float32.

### Coordinates and units

`eta` is Cartesian, with **the observer at the origin**. For the Milky Way that is
heliocentric Galactic Cartesian: x towards the Galactic centre, y in the direction of
rotation, z towards the north Galactic pole.

The method itself has no units: the collisionless Boltzmann equation only needs positions
and velocities whose ratio is a time. Two unit systems are in use:

- **kpc and 100 km/s** (`gaia_units: true` in `config.yaml`). The diagnostics then label
  axes physically and convert densities to M_sun/pc^3. Velocities are in units of
  100 km/s, not km/s, so that positions and velocities are of the same order.
- **anything else** (`gaia_units: false`), for example G = M = a = 1 for the Plummer
  example. The fit works the same; the physical figure suites are not available.

### The volume

`eta.attrs` declares the volume in which the catalogue is a fair sample of the
distribution, in the coordinates of `eta`:

| `volume_type` | Keys | Region |
|---|---|---|
| `sphere` (or absent) | `r_out` (or `parallax_min`, then r_out = 1 / parallax_min), optional `r_in` | r_in ≤ r ≤ r_out |
| `cylinder` | `R_out`, `H_out`, and either `r_in` or `R_in` with `H_in` | R ≤ R_out and \|z\| ≤ H_out, with a hole |
| `cone` | `l_center`, `b_center`, `l_halfwidth`, `b_halfwidth` (degrees), `r_out`, optional `r_in` | a box in direction times a radial shell |

Here r is the distance from the origin and R the distance from the z axis. With no volume
attributes at all, no cut is applied.

The catalogue may extend beyond the declared volume. That is recommended: a flow trained
on a sample with a sharp edge spends capacity on the edge, so keep a margin of stars
outside (the Plummer example draws to r = 3.5 and declares r = 3). Points drawn from the
flows outside the declared volume are discarded before the potential is fitted.

### Extra labels

For a model conditioned on per-star labels θ (metallicity, absolute magnitude, a
population index), the file also holds the labels; `deeppot.utils.save_theta` writes them
and `df.theta_names` in `options.json` names the ones to use.

### Measurement errors, for the EM stage

The EM stage (`deeppot.denoising`) needs the measurements themselves and their errors, in
the same row order as `eta`:

| Dataset | Shape | Meaning |
|---|---|---|
| `astrom` | (n, 6) | ra [deg], dec [deg], parallax [mas], pmra·cos(dec) [mas/yr], pmdec [mas/yr], radial velocity [km/s] |
| `astrom_errors` | (n, 6) | their 1σ errors, same units; the position errors are treated as zero |
| `astrom_corr` | (n, 10) | optional: Gaia's ten correlation coefficients; only the noise-added realisations (`deeppot.realisations`) read it |
| `plx_lower` | (n,) | optional: a lower bound on each star's true parallax |

`eta` must be the image of `astrom` under `deeppot.astrometry.astrometry_to_galcart`
(divided by 100 km/s in the velocities), and the file must be in kpc and 100 km/s. The EM
stage as written assumes this astrometric measurement model, in which the distance comes
from a parallax.

## The mask

A mask says, for each direction on the sky, how far out the sample is trusted. It is used
twice: to limit where sample points are drawn, and to limit where the potential is fitted
(`mask_file`, `potential_mask_file` in `config.yaml`).

| Dataset | Shape | Meaning |
|---|---|---|
| `max_distance` | (12 · nside²,) | the largest trusted distance in each HEALPix pixel |

`max_distance.attrs['nside']` gives the resolution. The pixels are in **NESTED** order,
and the pixel of a point is found from its direction as seen from the origin:
longitude atan2(y, x), latitude asin(z / r), in the coordinates of `eta`. An optional
attribute `max_distance.attrs['min_distance']` excludes everything nearer than it.

`deeppot.utils.get_mask_eta(eta, fname)` returns which rows of `eta` lie inside a mask;
use it to check a mask you have written.

A mask is optional. Without one, the declared volume of the catalogue is the only limit.

## What the workflow writes

For reference, the two intermediate files a run produces under
`outputs/<source>/data/`, which later stages and your own analysis read:

- `df_samples_n<N>.h5`: `eta` (m, 6), the shared sample of phase-space points.
- `df_gradients_n<N>.h5`: the same `eta` with `lnp` (m,) and `dlnp_deta` (m, 6), the log
  of the conditional distribution p(v | x) and its gradient at each point, combined across
  the flow ensemble, and `lnf`, `dlnf_deta`, the same for the full f(x, v). `eta` and
  `dlnp_deta` are all the potential fit sees of the data.
