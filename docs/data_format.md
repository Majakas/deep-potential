# Input data format

A run reads one catalogue file and, optionally, a mask file. Both are HDF5. This page specifies
their contents, the units and the optional parts. The catalogue is read by
`deeppot.utils.load_training_data`, and
[examples/plummer/make_data.py](../examples/plummer/make_data.py) writes a minimal valid
catalogue.

## Catalogue

| Dataset | Shape | Content |
|---|---|---|
| `eta` | (n, 6) | phase-space coordinates, one row per star: x, y, z, v_x, v_y, v_z |
| `weights` | (n,) | weight of each star in the likelihood of the flow; use ones if there are none |
| `eta_train`, `eta_val` | (n_t, 6), (n_v, 6) | optional: a user-defined training and validation split |
| `weights_train`, `weights_val` | (n_t,), (n_v,) | the weights of that split |

If `eta_train` and `eta_val` are absent, the first `validation_frac` of the rows (a model
option, 0.25 by default) form the validation set. The rows must therefore be in random order.
A user-defined split is needed when rows are not exchangeable. For example, if stars were
duplicated to flatten a selection function, a star and its duplicate must be on the same side
of the split.

All datasets are read as float32.

### Coordinates and units

`eta` is in Cartesian coordinates with the observer at the origin. For the Milky Way these are
heliocentric Galactic Cartesian coordinates: x towards the Galactic centre, y in the direction
of rotation, z towards the north Galactic pole.

The method does not depend on the choice of units, as long as position divided by velocity is a
time. Two unit systems are supported:

- kpc and 100 km/s (`gaia_units: true` in `config.yaml`). The diagnostics label the axes in
  physical units and convert densities to M_sun/pc^3. Velocities are in units of 100 km/s, not
  km/s, so that positions and velocities are of the same order of magnitude.
- Any other system (`gaia_units: false`), for example G = M = a = 1 in the Plummer example. The
  fit is unchanged, but the figure suites that assume physical units are not available.

### Volume

The attributes of `eta` declare the volume within which the catalogue is a fair sample of the
distribution, in the coordinates of `eta`:

| `volume_type` | Keys | Region |
|---|---|---|
| `sphere` (or absent) | `r_out` (or `parallax_min`, with r_out = 1 / parallax_min), optional `r_in` | r_in ≤ r ≤ r_out |
| `cylinder` | `R_out`, `H_out`, and either `r_in` or `R_in` with `H_in` | R ≤ R_out and \|z\| ≤ H_out, with a hole |
| `cone` | `l_center`, `b_center`, `l_halfwidth`, `b_halfwidth` (degrees), `r_out`, optional `r_in` | a range in longitude and latitude, and a radial shell |

Here r is the distance from the origin and R the distance from the z axis. If no volume
attributes are present, no cut is applied.

The catalogue may extend beyond the declared volume, and this is recommended. A flow trained on
a sample with a sharp boundary uses part of its capacity to represent the boundary, so the
catalogue should include a margin of stars outside the volume. The Plummer example draws stars
out to r = 3.5 and declares r = 3. Points drawn from the flows outside the declared volume are
discarded before the potential is fitted.

### Labels

For a model conditioned on per-star labels θ, such as metallicity, absolute magnitude or a
population index, the file also contains the labels. They are written with
`deeppot.utils.save_theta`, and `df.theta_names` in `options.json` selects the labels to use.

### Measurement uncertainties

The denoising stage (`deeppot.denoising`) requires the measurements and their uncertainties, in
the same row order as `eta`:

| Dataset | Shape | Content |
|---|---|---|
| `astrom` | (n, 6) | ra [deg], dec [deg], parallax [mas], pmra·cos(dec) [mas/yr], pmdec [mas/yr], radial velocity [km/s] |
| `astrom_errors` | (n, 6) | the 1σ uncertainties in the same units; the position uncertainties are treated as zero |
| `astrom_corr` | (n, 10) | optional: the ten Gaia correlation coefficients, read only by the noise-added realisations (`deeppot.realisations`) |
| `plx_lower` | (n,) | optional: a lower bound on the true parallax of each star |

`eta` must equal the output of `deeppot.astrometry.astrometry_to_galcart` applied to `astrom`,
with the velocities divided by 100 km/s, and the file must be in kpc and 100 km/s. The denoising
stage assumes this astrometric measurement model, in which the distance is derived from a
parallax.

## Mask

A mask gives, for each direction on the sky, the largest distance to which the sample is used.
It limits where sample points are drawn and where the potential is fitted (`mask_file` and
`potential_mask_file` in `config.yaml`).

| Dataset | Shape | Content |
|---|---|---|
| `max_distance` | (12 · nside²,) | the largest distance in each HEALPix pixel |

`max_distance.attrs['nside']` gives the resolution. The pixels are in NESTED order. The pixel of
a point is determined by its direction as seen from the origin: longitude atan2(y, x) and
latitude asin(z / r), in the coordinates of `eta`. The optional attribute
`max_distance.attrs['min_distance']` excludes all points closer than that distance.

`deeppot.utils.get_mask_eta(eta, fname)` returns the rows of `eta` that lie inside a mask and
can be used to check a new mask.

The mask is optional. Without one, only the declared volume of the catalogue applies.

## Intermediate files

A run writes two intermediate files under `outputs/<source>/data/`. Later stages read them, and
they are also the starting point for further analysis:

- `df_samples_n<N>.h5`: `eta` (m, 6), the shared sample of phase-space points.
- `df_gradients_n<N>.h5`: the same `eta`, with `lnp` (m,) and `dlnp_deta` (m, 6), the logarithm
  of the conditional distribution p(v | x) and its gradient at each point, combined over the
  flow ensemble, and `lnf` and `dlnf_deta`, the same quantities for the full distribution
  f(x, v). The potential fit uses only `eta` and `dlnp_deta`.
