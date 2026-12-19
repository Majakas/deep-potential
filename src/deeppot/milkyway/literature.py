"""Published values: the one home of every number taken from a paper.

    python -m deeppot.milkyway.literature [TABLE ...]      # every value on one line, with its reference

A figure, a fit or a note that needs a published number reads it from here and never types it. A new value is added here first, read
from the paper itself (abstract, table or TeX source), never from memory, in the table it belongs to, with:

    label   the paper as a figure would name it          ref    journal, arXiv number and the place in the paper
    value, err (lower, upper), sys                       r_sun  the solar radius the paper assumes (None: not found)

and whatever says where the value holds (`R`, `z`, `arm`). Values keep the paper's own solar radius and are never
rescaled. Signs follow the package's conventions (docs/contributing.md, "Azimuth"): speeds are positive in the Galaxy's sense of
rotation, and a paper that prints the other sign has that noted in `sense`. `TABLES` says for every table how it was
read; a table marked "not re-read" was carried over from an earlier compilation and wants a check against the papers
before one of its values is quoted in a text. What a paper shows only in a figure is not here, unless the figure is
vector graphics and its curve was read from the drawn path against the tick marks, which the row's `ref` then says.

Not here, because they are models that code evaluates and not values to compare with: the analytic Milky Way
potentials (`parametric_potential.MW2022`, `reference_potentials`) and the dust maps (`galactic_context`).
"""

# The Sun's place and motion as the fits and figures assume them, heliocentric x towards the Galactic centre: `r0` the
# distance to the centre (kpc), `v_gc` the velocity of the centre relative to the Sun (km/s), as fixed in Kalda et al.
# (2025, Sect. 2), who cite GRAVITY Collaboration (2022, A&A, "Mass distribution in the Galactic Center based on
# interferometric astrometry of multiple stellar orbits"); `z_sun` the Sun's height above the plane (kpc), the library's
# `utils.DEFAULT_Z_SUN`, whose paper the repo does not record. The Sun's acceleration is in SOLAR_ACCELERATION.
SUN = dict(
    r0=dict(label='GRAVITY Collaboration (2022)', value=8.277, err=(.04, .04), ref='via Kalda et al. (2025), Sect. 2'),
    v_gc=dict(label='GRAVITY Collaboration (2022)', value=(9.3, 251.5, 8.59), err=(1.3, 1., .28), ref='via Kalda et al. (2025), Sect. 2'),
    z_sun=dict(label='source not recorded', value=.0208, err=(.0003, .0003), ref=None))

# The Sun's acceleration in Galactic components (a_X towards the Galactic centre, a_Y along the rotation at the Sun,
# a_Z towards the NGP), km/s/Myr (= mm/s/yr). `frame`: 'quasars' is the barycentre's acceleration relative to the
# remote quasars (the glide of their proper motions), an inertial frame; 'galactic centre' is -grad Phi at the Sun of
# a potential fitted to stellar kinematics, which lives in the frame of the Galactic centre, so a uniform acceleration
# of the centre is not in it. `modulus` is |a| as printed, `corr` the printed correlations of the components.
SOLAR_ACCELERATION = (
    dict(label='Gaia Collaboration, Klioner et al. (2021)', frame='quasars', value=(7.32, -.14, -.43), err=(.51, .52, .60),
         modulus=(7.33, .51), corr=dict(XY=.036, XZ=-.014, YZ=-.079), where='Gaia EDR3', r_sun=None,
         ref='A&A 649, A9 (arXiv:2012.02036), Table 2, galactic components'),
    dict(label='Gaia Collaboration, Klioner et al. (2026)', frame='quasars', value=(8.46, -.27, -.48), err=(.20, .24, .29),
         modulus=(8.48, .20), corr=dict(XY=.00, XZ=-.04, YZ=-.16), where='Gaia DR4', r_sun=None,
         ref='arXiv:2612.06165, Table 2, galactic components'),
    dict(label='Kalda & Green (2025)', frame='galactic centre', value=(7.02, -.01, -.042), err=(.03, .03, .007),
         where='a mean over the solar neighbourhood (caption of the "scalar values" figure)', r_sun=8.277,
         ref='arXiv:2507.03742, Table 3 (Sect. 4.2.1)'),
    dict(label='Putney et al. (2025)', frame='galactic centre', value=(6.56, -.31, -.12), err=(.04, .03, .03),
         where='at the Sun', r_sun=8.122, ref='arXiv:2512.09989 (ClearPotential), Sect. 4.2',
         sense='printed as (-6.56, 0.31, -0.12) mm/s/yr in their Galactocentric x, y, z (Sect. 2: the Sun at +x, +y '
               'against the rotation), turned here to Galactic components'))

# Local mass densities in M_sun/pc^3: `quantity` total, baryons or dark matter, `where` the volume the value is for
# (r spherical, R cylindrical, z height; kpc). A dark-matter value is a total minus a baryon model, so it carries that
# model: McKee et al. (2015) for Lim et al., Kalda & Green and McKee itself, MWPotential2014's disc for Putney et al.
LOCAL_DENSITY = (
    dict(label='McKee et al. (2015)', quantity='dark matter', value=.013, err=(.003, .003), where='at the Sun', r_sun=None,
         ref='ApJ 814, 13 (arXiv:1509.05334), abstract'),
    dict(label='McKee et al. (2015)', quantity='total', value=.097, err=(.013, .013), where='at the Sun', r_sun=None,
         ref='ApJ 814, 13 (arXiv:1509.05334), abstract'),
    dict(label='McKee et al. (2015)', quantity='baryons', value=.084, err=(.012, .012), where='in the plane at the Sun', r_sun=None,
         ref='ApJ 814, 13 (arXiv:1509.05334), Sect. 6 (TeX label eq:rhobo; the error inflated to 15%)'),
    dict(label='Lim et al. (2023)', quantity='dark matter', value=.0123, err=(.0013, .0013), where='spherical average at r = r_sun',
         r_sun=8.122, ref='arXiv:2305.13358, Table 2'),
    dict(label='Lim et al. (2023)', quantity='dark matter', value=.0083, err=(.0047, .0047), where='at the Sun', r_sun=8.122,
         ref='arXiv:2305.13358, Table 2'),
    dict(label='Kalda & Green (2025)', quantity='total', value=.086, err=(.010, .010),
         where='|R - R0| < 0.2, 0.1 < r < 0.8, |z| < 0.05 (r, z about the Sun)', r_sun=8.277, ref='arXiv:2507.03742, Sect. 4.4'),
    dict(label='Kalda & Green (2025)', quantity='baryons', value=.079, err=(.007, .007),
         where='|R - R0| < 0.2, 0.1 < r < 0.8, |z| < 0.05 (r, z about the Sun)', r_sun=8.277, ref='arXiv:2507.03742, Sect. 4.4'),
    dict(label='Kalda & Green (2025)', quantity='dark matter', value=.007, err=(.011, .011),
         where='|R - R0| < 0.2, 0.1 < r < 0.8, |z| < 0.05 (r, z about the Sun)', r_sun=8.277, ref='arXiv:2507.03742, Sect. 4.4'),
    dict(label='Putney et al. (2025)', quantity='dark matter', value=.0084, err=(.0008, .0008), where='spherical average at r = r_sun',
         r_sun=8.122, ref='arXiv:2512.09989 (ClearPotential), Sect. 4.3'),
    dict(label='Putney et al. (2025)', quantity='dark matter', value=.0063, err=(.0125, .0125), where='azimuthal average at R = R_sun',
         r_sun=8.122, ref='arXiv:2512.09989 (ClearPotential), Sect. 4.3'),
    dict(label='Putney et al. (2025)', quantity='dark matter', value=-.0171, err=(.0143, .0143), where='at the Sun',
         r_sun=8.122, ref='arXiv:2512.09989 (ClearPotential), Sect. 4.3'),
    # Reviews. Bland-Hawthorn & Gerhard quote McKee et al. (2015) as is (their own R0 is 8.2 +- 0.1; McKee's numbers are
    # not rescaled), and no review gives a total independent of McKee et al. de Salas & Widmark give ranges spanned by the
    # studies they compile, no recommended value (`range`, in place of value and err); their title is "Dark matter local
    # density determination: recent observations and future prospects".
    dict(label='Bland-Hawthorn & Gerhard (2016)', quantity='total', value=.097, err=(.013, .013), where='in the plane at the Sun (McKee et al. 2015)',
         r_sun=None, ref='ARA&A 54, 529 (arXiv:1602.07702), Sect. 5.4.2 "Local mass budget"'),
    dict(label='Bland-Hawthorn & Gerhard (2016)', quantity='dark matter', value=.013, err=(.003, .003), where='in the plane at the Sun (McKee et al. 2015)',
         r_sun=None, ref='ARA&A 54, 529 (arXiv:1602.07702), Sect. 5.4.2 "Local mass budget"'),
    dict(label='de Salas & Widmark (2021)', quantity='dark matter', range=(.011, .016), where='local analyses (0.4-0.6 GeV/cm^3)', r_sun=None,
         ref='Rep. Prog. Phys. 84, 104901 (arXiv:2012.11477), abstract, Sects. 4.4 and 7'),
    dict(label='de Salas & Widmark (2021)', quantity='dark matter', range=(.008, .013), where='global analyses (0.3-0.5 GeV/cm^3)', r_sun=None,
         ref='Rep. Prog. Phys. 84, 104901 (arXiv:2012.11477), abstract, Sects. 4.4 and 7'))

# The local baryons of McKee et al. (2015, Tables 1 and 2) as Lim et al. (2023, App. A, Table 3) tabulate them, with a
# radial scale length added to each component and 10% given to a surface density McKee quotes without error. A row is
# (component, Sigma_0 in M_sun/pc^2, its error, h_z in kpc, h_R in kpc, profile): 'gauss' is
# rho = Sigma_0 / (sqrt(pi) h_z) exp(-z^2 / h_z^2) exp(-(R - r_sun) / h_R), 'exp' is Sigma_0 / (2 h_z) exp(-|z| / h_z) exp(...),
# z the height above the plane. (Lim et al.'s Eq. for 'exp' omits the 2, their tabulated rho_0 and McKee's include it.)
BARYONS_LOCAL = dict(
    label='McKee et al. (2015), as Lim et al. (2023)', r_sun=8.122,
    ref='arXiv:2305.13358, App. A, Table 3; Sigma_0 and h_z from ApJ 814, 13 (arXiv:1509.05334), Tables 1 and 2',
    rows=(('HI CNM', 6.21, 1.24, .127, 18.24, 'gauss'), ('H2', 1.00, .3, .105, 2.57, 'gauss'),
          ('HI WNM1', 2.51, .25, .318, 18.24, 'gauss'), ('HI WNM2', 2.14, .21, .403, 18.24, 'exp'),
          ('HII', 1.80, .1, 1.590, 2.50, 'exp'), ('M dwarfs', 17.30, 2.3, .400, 2.35, 'exp'),
          ('5 < M_V < 8', 5.80, .58, .400, 2.35, 'exp'), ('4 < M_V < 5', 2.20, .22, .384, 2.35, 'exp'),
          ('M_V < 3', .50, .05, .140, 2.35, 'exp'), ('3 < M_V < 4', .80, .08, .236, 2.35, 'exp'),
          ('brown dwarfs', 1.20, .40, .400, 2.35, 'exp'), ('giants', .40, .04, .344, 2.35, 'exp'),
          ('white dwarfs', 4.90, .80, .430, 2.35, 'exp'), ('neutron stars', .20, .05, .400, 2.35, 'exp'),
          ('black holes', .10, .02, .400, 2.35, 'exp')))

# Spiral arms of Reid et al. as log-spiral segments, {year: (their solar radius, rows)}: Table 2 of Reid et al. (2014,
# arXiv:1401.5377) and of Reid et al. (2019, arXiv:1910.03357). Their azimuth beta is 0 at the Sun and grows with
# rotation; `galactic_context.spiral_xy` turns a row into a track.
ARMS = {
    '2014': (8.34, [
        ('Scutum', 3, 101, 27.6, 5., 19.8, 19.8),
        ('Sagittarius', -2, 68, 25.6, 6.6, 6.9, 6.9),
        ('Local', -8, 27, 8.9, 8.4, 12.8, 12.8),
        ('Perseus', -21, 88, 14.2, 9.9, 9.4, 9.4),
        ('Outer', -6, 56, 18.6, 13., 13.8, 13.8)]),
    '2019': (8.15, [
        ('3-kpc', 15, 18, 15, 3.52, -4.2, -4.2),
        ('Norma', 5, 54, 18, 4.46, -1., 19.5),
        ('Scutum', 0, 104, 23, 4.91, 14.1, 12.1),
        ('Sagittarius', 2, 97, 24, 6.04, 17.1, 1.),
        ('Local', -8, 34, 9, 8.26, 11.4, 11.4),
        ('Perseus', -23, 115, 40, 8.87, 10.3, 8.7),
        ('Outer', -16, 71, 18, 12.24, 3., 9.4)])}

# Tasso et al. 2026 (arXiv:2611.39982), Sec. IV.2 and Table 3: the disk's mid-plane from element abundances.
# z0 = A(R) sin(phi_T - phi_LoN(R)) + z_off, A = h12 [(R - R_w) / (12 kpc - R_w)]^alpha beyond R_w, and with a twist
# phi_LoN = lon + beta (R - R_t) beyond R_t. Lengths in kpc, angles in degrees. Their azimuth phi_T is 0 at the Sun
# and grows with Galactic rotation, so phi_T = 180 deg - phi in this package's right-handed phi (docs/contributing.md, "Azimuth").
WARPS = {
    'tasso2026': dict(h12=.387, R_w=6.44, alpha=1.57, lon=-8.6, z_off=-.0242, r_sun=8.275),
    'tasso2026_twisted': dict(h12=.376, R_w=5.27, alpha=2.17, lon=-16.2, R_t=12.3, beta=4.15, z_off=-.0354, r_sun=8.275)}

# Circular-velocity curves: (R kpc, v_c km/s, lower error, upper error), statistical errors only, each at the solar
# radius `r_sun` and the Sun's Galactocentric velocity along rotation `v_sun_y` (km/s) its paper assumes (not rescaled
# here). Every paper takes v_sun_y as r_sun times the proper motion of Sgr A* (v_sun_y / r_sun = 30.24 to 30.39 km/s/kpc;
# Reid et al. fit it), so a curve moved to another r_sun moves by about 30 km/s per kpc. `tracer` names the stars and
# the method, `where` the stars' azimuth range about the Sun-centre line. Red giants with the Jeans equation (Eilers, Ou;
# Ou uses Eilers's cuts), Cepheids with the Jeans equation (Feng, asymmetric drift about 1.6 km/s), masers in high-mass
# star-forming regions (Reid: 1 kpc windows every 0.25 kpc, so only every fourth row is independent; the values include
# the paper's +4.3 km/s for the masers' mean lag). Read from the arXiv TeX sources: Eilers and Ou on 2026-12-10 (their
# v_sun_y and wedges on 2026-12-17), Feng and Reid on 2026-12-17. Dillamore et al. (2026) is a model, not a measurement
# (`kind`): the posterior of a fixed baryon model plus an Einasto halo, fitted to where halo moving groups sit at the
# bar's resonances, best constrained at R of 15-20 kpc, with v_c(R0) set by its prior of 234 +- 6 km/s (Sect. 3.2.3; Sect. 4.1:
# 'the posterior on v_c(R_0) itself is very similar to its prior'). Its curve is in a figure only, read on 2026-12-17 from
# the vector paths of Fig. 7 (the e-print's figures/dr4_potential.pdf), left panel: the median's polyline and the 16-84% band's
# polygon (200 radii from 0.1 to 35 kpc), against the tick marks (fit residuals 1e-7 pt), interpolated to every 0.25 kpc
# from 2 to 20 kpc.
# Read so, it gives 233.9 -5.5 +5.3 at R0 and 214.4 -3.1 +3.5 at 20 kpc, against Table 2's 233.7 -5.3 +5.5 and
# 214.9 -3.6 +3.4: the figure and the table differ by up to 0.5 km/s, the reading by about 0.05.
ROTATION_CURVES = {
    'Eilers et al. (2019)': dict(
        ref='ApJ 871, 120 (arXiv:1810.09466v2), Table 1', r_sun=8.122, systematics='2-5%',
        v_sun_y=245.8, tracer='red giants, Jeans equation', where='+-30 deg, |z| < 0.5 kpc or within 6 deg of the plane',
        v_sun_ref='Sect. 3 (Spectrophotometric Parallaxes): (-11.1, 245.8, 7.8), from Sgr A* (Reid & Brunthaler 2004)',
        rows=((5.27, 226.83, 1.91, 1.90), (5.74, 230.80, 1.43, 1.35), (6.23, 231.20, 1.70, 1.10), (6.73, 229.88, 1.44, 1.32),
              (7.22, 229.61, 1.37, 1.11), (7.82, 229.91, .92, .88), (8.19, 228.86, .80, .67), (8.78, 226.50, 1.07, .95),
              (9.27, 226.20, .72, .62), (9.76, 225.94, .42, .52), (10.26, 225.68, .44, .40), (10.75, 224.73, .38, .41),
              (11.25, 224.02, .33, .54), (11.75, 223.86, .40, .39), (12.25, 222.23, .51, .37), (12.74, 220.77, .54, .46),
              (13.23, 220.92, .57, .40), (13.74, 217.47, .64, .51), (14.24, 217.31, .77, .66), (14.74, 217.60, .65, .68))),
    'Ou et al. (2024)': dict(
        ref='MNRAS 528, 693 (arXiv:2303.12838v2), Table 1', r_sun=8.178, systematics='2-4%',
        v_sun_y=247.3, tracer='red giants, Jeans equation', where="+-30 deg, Eilers et al.'s cuts",
        v_sun_ref='Sect. Circular velocity curve: (5.1, 247.3, 7.8), from Sgr A* (Reid & Brunthaler 2004)',
        rows=((6.27, 231.07, 1.00, 1.28), (6.78, 230.93, .97, .97), (7.28, 232.87, .79, 1.13), (7.86, 234.14, .62, .63),
              (8.19, 232.83, .55, .56), (8.71, 231.27, .66, .54), (9.23, 230.47, .46, .44), (9.72, 229.16, .43, .54),
              (10.24, 229.37, .50, .25), (10.74, 227.95, .34, .53), (11.23, 227.09, .46, .44), (11.73, 227.15, .45, .35),
              (12.23, 226.90, .41, .39), (12.73, 225.61, .53, .64), (13.22, 224.95, .69, .66), (13.72, 222.79, .53, .68),
              (14.22, 222.13, .64, 1.04), (14.73, 220.08, .89, .65))),
    'Feng et al. (2026)': dict(
        ref='arXiv:2512.21780, Table 1', r_sun=8.275, systematics='up to about 3% from the wedge (Systematic Uncertainties)',
        v_sun_y=250.2, tracer='classical Cepheids, Jeans equation', where='+-30 deg, R > 6 kpc, |z| < 0.5 kpc',
        v_sun_ref='Sect. 6D positions and velocities: (11.1, 250.2, 7.9), from Sgr A* (Reid & Brunthaler 2004)',
        rows=((6.58, 242.92, 1.25, 1.25), (7.49, 239.31, 1.33, 1.33), (8.48, 236.54, .86, .86), (9.50, 232.36, 1.32, 1.32),
              (10.52, 229.97, 1.13, 1.13), (11.42, 233.57, 1.39, 1.39), (12.50, 233.38, 1.30, 1.30), (13.50, 237.05, 1.53, 1.53),
              (14.46, 237.11, 1.31, 1.31), (15.21, 237.00, 2.22, 2.22), (15.88, 231.03, 1.95, 1.95), (17.58, 224.03, 1.91, 1.91))),
    'Reid et al. (2019)': dict(
        ref='ApJ 885, 131 (arXiv:1910.03357), Table 4, Theta_masers', r_sun=8.15, systematics=None,
        v_sun_y=247., tracer='masers, VLBI parallaxes', where='all azimuths',
        v_sun_ref='abstract and fit A5: Theta_0 + V_sun = 247 +- 4, R_0 = 8.15 +- 0.15, fitted',
        rows=((4.00, 224.06, 2.72, 2.72), (4.25, 227.82, 1.81, 1.81), (4.50, 228.10, 1.63, 1.63), (4.75, 230.36, 1.62, 1.62),
              (5.00, 233.51, 1.40, 1.40), (5.25, 234.60, 1.52, 1.52), (5.50, 236.25, 1.42, 1.42), (5.75, 239.46, 1.19, 1.19),
              (6.00, 239.88, 1.22, 1.22), (6.25, 240.30, 1.14, 1.14), (6.50, 240.38, 1.07, 1.07), (6.75, 239.32, 1.17, 1.17),
              (7.00, 238.53, 1.24, 1.24), (7.25, 238.01, 1.41, 1.41), (7.50, 234.57, 1.41, 1.41), (7.75, 232.82, 1.08, 1.08),
              (8.00, 232.83, 1.00, 1.00), (8.25, 232.67, 1.00, 1.00), (8.50, 233.04, 1.05, 1.05), (8.75, 231.99, 1.33, 1.33),
              (9.00, 230.78, 1.66, 1.66), (9.25, 231.41, 1.24, 1.24), (9.50, 231.52, 1.15, 1.15), (9.75, 232.08, 1.21, 1.21),
              (10.00, 232.46, 1.22, 1.22), (10.25, 233.21, 1.69, 1.69), (10.50, 232.89, 3.15, 3.15), (11.50, 232.01, 6.11, 6.11),
              (11.75, 225.85, 3.38, 3.38), (12.00, 225.85, 3.38, 3.38), (12.25, 224.66, 3.76, 3.76))),
    'Dillamore et al. (2026)': dict(
        ref='arXiv:2612.25297v1, Fig. 7 (left), read from its vector paths; Table 2 for v_c(R0) and v_c(20 kpc)',
        r_sun=8.277, systematics=None, kind='model', band='16-84% of the posterior',
        v_sun_y=251.5, tracer='halo moving groups at the bar resonances; Hunter et al. (2024) baryons fixed, Einasto halo',
        where='spherical halo, axisymmetric model', prior='v_c(R0) = 234 +- 6 km/s (Sect. 3.2.3)',
        v_sun_ref='Sect. 2 (Data): (v_R, v_phi, v_z) = (-11.1, 251.5, 7.25), left-handed, L_z of the disc positive',
        rows=((2.00, 191.8, 8.6, 9.9), (2.25, 193.3, 8.9, 9.9), (2.50, 196.0, 9.2, 9.7), (2.75, 200.0, 9.4, 9.3), (3.00, 204.4, 9.4, 8.9),
              (3.25, 208.4, 9.0, 8.6), (3.50, 211.4, 8.8, 8.4), (3.75, 214.3, 8.3, 8.4), (4.00, 217.1, 8.1, 8.3), (4.25, 219.7, 7.9, 8.1),
              (4.50, 221.9, 7.7, 7.9), (4.75, 223.8, 7.8, 7.7), (5.00, 225.4, 7.8, 7.4), (5.25, 226.9, 7.8, 7.2), (5.50, 228.0, 7.6, 7.2),
              (5.75, 229.1, 7.5, 6.8), (6.00, 230.1, 7.2, 6.5), (6.25, 230.9, 7.0, 6.2), (6.50, 231.6, 6.9, 6.1), (6.75, 232.2, 6.6, 6.0),
              (7.00, 232.7, 6.3, 5.9), (7.25, 233.1, 6.2, 5.8), (7.50, 233.5, 6.2, 5.8), (7.75, 233.6, 5.8, 5.8), (8.00, 233.7, 5.5, 5.7),
              (8.25, 233.9, 5.5, 5.4), (8.50, 234.0, 5.4, 5.2), (8.75, 233.9, 5.4, 5.1), (9.00, 233.8, 5.2, 4.9), (9.25, 233.7, 5.1, 4.7),
              (9.50, 233.5, 5.0, 4.6), (9.75, 233.2, 4.8, 4.5), (10.00, 232.9, 4.7, 4.3), (10.25, 232.7, 4.6, 4.2), (10.50, 232.3, 4.5, 4.0),
              (10.75, 231.9, 4.3, 3.8), (11.00, 231.6, 4.2, 3.7), (11.25, 231.1, 4.1, 3.6), (11.50, 230.7, 3.9, 3.5), (11.75, 230.2, 3.7, 3.4),
              (12.00, 229.7, 3.6, 3.3), (12.25, 229.3, 3.5, 3.1), (12.50, 228.8, 3.3, 3.1), (12.75, 228.3, 3.2, 3.0), (13.00, 227.8, 3.1, 2.8),
              (13.25, 227.3, 2.9, 2.7), (13.50, 226.8, 2.8, 2.6), (13.75, 226.4, 2.7, 2.5), (14.00, 225.9, 2.5, 2.5), (14.25, 225.4, 2.4, 2.4),
              (14.50, 224.9, 2.3, 2.4), (14.75, 224.4, 2.2, 2.3), (15.00, 223.9, 2.1, 2.2), (15.25, 223.4, 2.1, 2.1), (15.50, 222.9, 2.1, 2.0),
              (15.75, 222.4, 2.0, 1.9), (16.00, 221.9, 2.1, 1.8), (16.25, 221.5, 2.1, 1.9), (16.50, 221.0, 2.1, 1.8), (16.75, 220.5, 2.0, 1.9),
              (17.00, 219.9, 1.9, 2.1), (17.25, 219.4, 1.9, 2.3), (17.50, 219.0, 2.0, 2.4), (17.75, 218.5, 2.1, 2.4), (18.00, 218.0, 2.2, 2.4),
              (18.25, 217.6, 2.3, 2.5), (18.50, 217.1, 2.4, 2.6), (18.75, 216.7, 2.5, 2.7), (19.00, 216.3, 2.7, 2.8), (19.25, 215.8, 2.8, 3.0),
              (19.50, 215.3, 2.9, 3.2), (19.75, 214.8, 3.0, 3.4), (20.00, 214.4, 3.1, 3.5)))}

# Local vertical force at the solar radius: K_z / 2 pi G in M_sun/pc^2 at height z (kpc) above the plane, with lower and
# upper errors. `quantity` is 'force' where the paper measures K_z (or quotes a surface density that its
# one-dimensional model makes equal to K_z / 2 pi G), and 'surface density' where it integrates a mass model, which
# differs from the force by the rotation-curve term: a figure of |a_z| / 2 pi G draws the 'force' rows only.
KZ_LOCAL = (
    dict(label='Kuijken & Gilmore (1991)', ref='ApJ 367, L9, abstract', z=1.1, value=71., err=(6., 6.), quantity='force', r_sun=None),
    dict(label='Holmberg & Flynn (2004)', ref='MNRAS 352, 440 (astro-ph/0405155), Sect. 4', z=.8, value=65., err=(6., 6.), quantity='force', r_sun=None),
    dict(label='Holmberg & Flynn (2004)', ref='MNRAS 352, 440 (astro-ph/0405155), abstract', z=1.1, value=74., err=(6., 6.), quantity='force', r_sun=None),
    dict(label='Zhang et al. (2013)', ref='ApJ 772, 108 (arXiv:1209.0256), abstract', z=1., value=67., err=(6., 6.), quantity='force', r_sun=8.),
    # Eq. 28; the paper gives a formal 2.5% on the normalisation and no +- at R0: the error here is that 2.5%
    dict(label='Bovy & Rix (2013)', ref='ApJ 779, 115 (arXiv:1309.0809), Eq. 28', z=1.1, value=67., err=(1.7, 1.7), quantity='force', r_sun=8.),
    dict(label='Bienayme et al. (2014)', ref='A&A 571, A92 (arXiv:1406.6896), Sect. 4.1', z=.35, value=44.2, err=(2.9, 2.3), quantity='force', r_sun=8.5),
    dict(label='Bienayme et al. (2014)', ref='A&A 571, A92 (arXiv:1406.6896), abstract', z=1., value=68.5, err=(1., 1.), quantity='force', r_sun=8.5),
    dict(label='Bienayme et al. (2014)', ref='A&A 571, A92 (arXiv:1406.6896), abstract', z=2., value=96.9, err=(2.2, 2.2), quantity='force', r_sun=8.5),
    dict(label='Guo et al. (2020)', ref='MNRAS 495, 4828 (arXiv:2005.12018), Sect. 5.1', z=1., value=74.7, err=(1.4, 1.4), quantity='force', r_sun=8.34),
    dict(label='Bovy & Rix (2013)', ref='ApJ 779, 115 (arXiv:1309.0809), abstract', z=1.1, value=68., err=(4., 4.), quantity='surface density', r_sun=8.),
    dict(label='Nitschai et al. (2021)', ref='ApJ 916, 112 (arXiv:2106.05286), abstract', z=1.1, value=55.5, err=(1.7, 1.7), quantity='surface density', r_sun=8.178),
    dict(label='Horta et al. (2024)', ref='ApJ 962, 165 (arXiv:2312.07664), abstract', z=1.1, value=72., err=(9., 6.), quantity='surface density', r_sun=8.275))

# Pattern speeds in km/s/kpc, positive in the Galaxy's sense of rotation. `bar` and `spiral` (one speed for the whole
# spiral pattern) are the compilation of Kalda et al. (2025), Fig. "literature comparisons", by method; an error of 0 means none was quoted. `bar_reviews`: the ranges reviews give for the bar.
# `arms` are speeds of single arms from open clusters, at the Galactocentric radius `R` (kpc) the row names.
PATTERN_SPEEDS = dict(
    bar=(
        dict(label='Monari et al. (2017)', method='R-v_phi', values=(51.7,), errs=(0.,)),
        dict(label='Ramos et al. (2018)', method='R-v_phi', values=(54.,), errs=(0.,)),
        dict(label='Monari et al. (2019)', method='R-v_phi', values=(39.,), errs=(0.,)),
        dict(label='Asano et al. (2020)', method='R-v_phi', values=(42.5,), errs=(2.5,)),
        dict(label='Chiba & Schoenrich (2021)', method='R-v_phi', values=(35.5,), errs=(.8,)),
        dict(label='Lucchini et al. (2024)', method='R-v_phi', values=(40.,), errs=(0.,)),
        dict(label='Bovy et al. (2019)', method='inner Milky Way', values=(41.,), errs=(3.,)),
        dict(label='Clarke et al. (2019)', method='inner Milky Way', values=(37.5,), errs=(3.,)),
        dict(label='Clarke & Gerhard (2022)', method='inner Milky Way', values=(33.29,), errs=(1.81,)),
        dict(label='Gaia Collaboration et al. (2023)', method='inner Milky Way', values=(38.1,), errs=(2.,)),
        dict(label='Leung et al. (2023)', method='inner Milky Way', values=(40.08,), errs=(1.78,)),
        dict(label='Sanders et al. (2019)', method='inner Milky Way', values=(41.,), errs=(3.,)),
        dict(label='Horta et al. (2025)', method='inner Milky Way', values=(24.,), errs=(3.,)),
        dict(label='Zhang et al. (2024)', method='inner Milky Way', values=(34.1,), errs=(2.4,)),
        dict(label='Perez-Villegas et al. (2017)', method='UV plane', values=(39.,), errs=(0.,)),
        dict(label='Hunt & Bovy (2018)', method='UV plane', values=(35.75,), errs=(0.,)),
        dict(label='Binney (2020)', method='UV plane', values=(36.,), errs=(0.,)),
        dict(label='Khalil et al. (2024)', method='UV plane', values=(37.,), errs=(0.,)),
        dict(label='Trick et al. (2021)', method='action-angle', values=(46.5, 34.5, 51.5), errs=(1.5, 1.5, .5)),
        dict(label='Kawata et al. (2021)', method='action-angle', values=(34., 42.), errs=(0., 0.)),
        dict(label='Trick (2022)', method='action-angle', values=(38.5,), errs=(0.,)),
        dict(label='Dillamore et al. (2023)', method='halo', values=(37.5,), errs=(2.5,)),
        # Dillamore et al. (2024)'s 35, which that compilation has, is dropped: it is assumed, not fitted
        # (arXiv:2402.14907, abstract: "At a bar pattern speed of 35 ..."). Their fit, Dillamore et al. (2025,
        # arXiv:2503.02926, abstract only), is 31.9 +1.8 -1.9.
        dict(label='Dillamore et al. (2025)', method='halo', values=(31.9,), errs=(1.9,), ref='arXiv:2503.02926, abstract (31.9 +1.8 -1.9)')),
    # The ranges reviews give for the bar, read from their TeX sources on 2026-12-17 (`range`, or `value` and `err`).
    bar_reviews=(
        dict(label='Hunt & Vasiliev (2025)', range=(34., 42.), r_sun=None,
             what='"notable clustering in the approximate range of 34 <~ Omega_b <~ 42 km/s/kpc, but no clear consensus within that range"',
             ref='New Astron. Rev. 100, 101721 (arXiv:2501.04075), Sect. 4.8'),
        dict(label='Shen & Zheng (2020)', range=(35., 40.), r_sun=None, what='"appear to converge to ~35-40"',
             ref='RAA 20, 159 (arXiv:2012.10130), end of Sect. 2.4'),
        dict(label='Bland-Hawthorn & Gerhard (2016)', value=43., err=9., r_sun=8.2, what='adopted, from R_CR = 4.5-7 kpc',
             ref='ARA&A 54, 529 (arXiv:1602.07702), Sect. 4.4')),
    spiral=(
        dict(label='Michtchenko et al. (2018)', method='UV plane', values=(28.,), errs=(0.,)),
        dict(label='Dias et al. (2019)', method='open clusters', values=(28.2,), errs=(2.1,)),
        dict(label='Eilers et al. (2020)', method='<v_R>', values=(12.,), errs=(0.,)),
        dict(label='Khalil et al. (2024)', method='<v_R>', values=(13.1, 16.4), errs=(0., 0.))),
    # Castro-Ginard et al. 2021 (A&A 652, A162; arXiv:2105.04590v1), Table 2, clusters of 10-50 Myr, at the R_G,ref of
    # their Table 1. Joshi & Malhotra 2023 (AJ 166, 170; arXiv:2212.09384v3), Table 2, 10-50 Myr: the paper gives no
    # radius, so each row takes Castro-Ginard et al.'s radius of the same arm (`R_from` says so).
    arms=(
        dict(label='Castro-Ginard et al. (2021)', arm='Scutum', value=49.81, err=1.90, R=6.02, R_from='own Table 1'),
        dict(label='Castro-Ginard et al. (2021)', arm='Sagittarius', value=26.10, err=4.05, R=7.10, R_from='own Table 1'),
        dict(label='Castro-Ginard et al. (2021)', arm='Local', value=33.76, err=.94, R=8.69, R_from='own Table 1'),
        dict(label='Castro-Ginard et al. (2021)', arm='Perseus', value=17.82, err=2.98, R=10.88, R_from='own Table 1'),
        dict(label='Joshi & Malhotra (2023)', arm='Scutum', value=51.99, err=4.15, R=6.02, R_from='Castro-Ginard et al. (2021)'),
        dict(label='Joshi & Malhotra (2023)', arm='Sagittarius', value=29.56, err=.94, R=7.10, R_from='Castro-Ginard et al. (2021)'),
        dict(label='Joshi & Malhotra (2023)', arm='Local', value=32.86, err=.64, R=8.69, R_from='Castro-Ginard et al. (2021)'),
        dict(label='Joshi & Malhotra (2023)', arm='Perseus', value=18.97, err=.76, R=10.88, R_from='Castro-Ginard et al. (2021)')))


# The long bar, for a sketch on a face-on map, from Wegg, Gerhard & Portail (2015, MNRAS 450, 4050; arXiv:1504.01401):
# `angle` (degrees) between its major axis and the Sun-centre line, the middle of their range "(28-33) deg" (abstract
# and Sect. 5.4; a range, not value +- error), its near end at positive longitude (in the repo's azimuth,
# phi = 180 - angle); `half_length` 5.0 +- 0.2 kpc for the two-component bar (abstract; 4.6 +- 0.3 for the thin
# component alone), the error being the spread between their length estimators. They place the Sun at R0 = 8.3 kpc.
BAR = dict(angle=30.5, angle_range=(28., 33.), half_length=5., half_length_err=.2, r_sun=8.3,
           label='Wegg et al. (2015)', ref='MNRAS 450, 4050 (arXiv:1504.01401), abstract and Sects. 5.4, 5.5')

# Measured angles (degrees) between the bar's major axis and the Sun-centre line, the near end at positive longitude
# (in the repo's azimuth, phi = 180 - angle). `structure` says what was fitted: 'bulge' for the barred bulge inside
# about 2-3 kpc, 'long bar' for the thin component beyond it. `value` with `err` (None: none quoted; a (stat, sys)
# pair where the paper separates them), or `range` where the paper gives a range and no value. Only fits: papers that
# adopt an angle (Portail et al. 2017; Clarke & Gerhard 2022; Hey et al. 2023; Vislosky et al. 2024), read it off a
# map by eye (Bovy et al. 2019, about 25; Anders et al. 2019, about 40; Queiroz et al. 2021, about 20; Zhang et al.
# 2024, 25, "crude") or take it over (Lopez-Corredoira et al. 2007: 43 +- 7 of Hammersley et al. 2000) are left out.
# `r_sun` is the paper's solar radius in kpc (None: not read). Each number was read from the arXiv abstract or TeX
# source on 2026-12-14; journal versions were not compared, and a journal reference is given only where arXiv
# prints one.
BAR_ANGLES = (
    dict(label='Stanek et al. (1997)', structure='bulge', tracer='red clump, OGLE', range=(20., 30.), r_sun=8.,
         ref='arXiv:astro-ph/9605162, DOI 10.1086/303702, abstract (20-26 deg for their preferred sigma_RC = 0.2 mag)'),
    dict(label='Bissantz & Gerhard (2002)', structure='bulge', tracer='COBE L band, clump giants', range=(15., 30.), r_sun=8.,
         ref='MNRAS 330, 591, arXiv:astro-ph/0110368, abstract (best models 20-25 deg)'),
    dict(label='Rattenbury et al. (2007)', structure='bulge', tracer='red clump, OGLE-II', range=(24., 27.), r_sun=8.,
         ref='MNRAS 378, 1064, arXiv:0704.1614, abstract'),
    dict(label='Cabrera-Lavers et al. (2007)', structure='bulge', tracer='red clump, near infrared', value=12.6, err=3.2, r_sun=None,
         ref='A&A 465, 825, arXiv:astro-ph/0702109, abstract (the triaxial bulge, to |b| < 7.5 deg)'),
    dict(label='Cabrera-Lavers et al. (2007)', structure='long bar', tracer='red clump, near infrared', value=43.1, err=1.8, r_sun=None,
         ref='A&A 465, 825, arXiv:astro-ph/0702109, abstract (|b| < 2 deg; refitted as 27.4 +- 1.6 by Lopez-Corredoira et al. 2026)'),
    dict(label='Cao et al. (2013)', structure='bulge', tracer='red clump, OGLE-III', value=29.4, err=None, r_sun=8.13,
         ref='MNRAS 434, 595, arXiv:1303.6430, abstract (best-fit model E3; R0 fitted)'),
    dict(label='Wegg & Gerhard (2013)', structure='bulge', tracer='red clump, VVV', value=27., err=2., r_sun=8.3,
         ref='arXiv:1308.0593, DOI 10.1093/mnras/stt1376, abstract (the error systematic; R0 as Wegg et al. 2015 quote it)'),
    dict(label='Wegg et al. (2015)', structure='long bar', tracer='red clump, UKIDSS, VVV, 2MASS, GLIMPSE', range=(28., 33.), r_sun=8.3,
         ref='arXiv:1504.01401, DOI 10.1093/mnras/stv745, abstract and Sect. "Bar Angle" (the row of BAR)'),
    dict(label='Simion et al. (2017)', structure='bulge', tracer='red giants and red clump, VVV', value=19.5, err=None, r_sun=8.,
         ref='arXiv:1707.06660, DOI 10.1093/mnras/stx1832, results (best fit; 34.4 with the red clump width left free; abstract: "at least 20")'),
    dict(label='Sanders et al. (2019)', structure='bulge', tracer='red clump, VVV', value=23., err=None, r_sun=8.23,
         ref='arXiv:1903.02008, DOI 10.1093/mnras/stz1630 (found with R0 = 8.23 kpc, ignoring |z| < 380 pc; they then adopt 27 deg and 8.12 kpc)'),
    dict(label='Coleman et al. (2020)', structure='bulge', tracer='red clump, VVV', range=(18., 32.), r_sun=None,
         ref='MNRAS 495, 3350, arXiv:1911.04714, abstract'),
    dict(label='Grady et al. (2020)', structure='bulge', tracer='Miras, Gaia DR2', value=21., err=None, r_sun=8.3,
         ref='arXiv:1912.02816, DOI 10.1093/mnras/stz3617, abstract ("~21", the younger Miras)'),
    dict(label='Du et al. (2020)', structure='bulge', tracer='RR Lyrae, OGLE-IV', value=27., err=None, r_sun=8.178,
         ref='arXiv:2007.01102, DOI 10.1093/mnras/staa2601 ("~27")'),
    dict(label='Deka et al. (2022)', structure='bulge', tracer='delta Scuti stars, OGLE-IV', value=22.006, err=2.078, r_sun=8.034,
         ref='arXiv:2208.13497, DOI 10.1093/mnras/stac1596, abstract (R0 fitted)'),
    dict(label='Gaia Collaboration, Drimmel et al. (2023)', structure='bulge', tracer='red giants, Gaia DR3 v_phi', value=19.5, err=2.5, r_sun=8.277,
         ref='A&A 674, A37, arXiv:2206.06207, conclusions (1.5 < R <= 2.8 kpc; the kinematics section prints 19.2 +- 1.5)'),
    dict(label='Iwanek et al. (2023)', structure='bulge', tracer='Miras, OGLE', value=20.2, err=(.6, .7), r_sun=7.66,
         ref='arXiv:2212.00035, DOI 10.3847/1538-4365/acad7a, abstract (stat, sys; R0 fitted)'),
    dict(label='Prudil et al. (2025)', structure='bulge', tracer='metal-rich RR Lyrae', value=18., err=5., r_sun=None,
         ref='A&A 695, A211, arXiv:2501.03497, abstract'),
    dict(label='Lopez-Corredoira et al. (2026)', structure='long bar', tracer='M giants, Miras, red clump', value=27.4, err=1.5, r_sun=8.2,
         ref='arXiv:2603.19367, abstract (weighted average over 10 < l < 24 deg)'))

# Precession rate of the warp's line of nodes in km/s/kpc, positive in the Galaxy's sense of rotation (prograde): each
# paper's sign is turned into this one, and `sense` records what the paper says. `err` is the statistical error
# (lower, upper), `sys` the quoted systematic one (0: none quoted). `R` is the range of Galactocentric radius (kpc) the
# rate stands for and `R_from` where that range is read; None for an end the paper does not state. A rate quoted at one
# radius has R = (r, r). Read from the arXiv abstract, full text or TeX source on 2026-12-10; rates that a paper shows
# only in a figure are not here, nor are He (2023, ApJL 954, L9: 6.8 at 13 kpc, no error quoted) and two submitted
# papers (Turner & McMillan 2026, arXiv:2611.34625; Peng & He 2024, arXiv:2412.20344).
WARP_PRECESSION = (
    dict(label='Poggio et al. (2020)', ref='Nat. Astron. 4, 590 (arXiv:1912.10471), abstract and Eq. 1', value=10.86, err=(.03, .03), sys=3.20,
         R=(8., 14.), R_from='sample of Poggio et al. (2018, arXiv:1805.03171): "from 8 to 14 kpc"; the 2020 paper states no range',
         tracer='giants', sense='prograde, stated', r_sun=8.122),
    dict(label='Cheng et al. (2020)', ref='ApJ 905, 49 (arXiv:2010.10398), abstract', value=13.57, err=(.18, .20), sys=0.,
         R=(8.87, 17.78), R_from='fitted start and end radius of the warp; the fit uses R > 8 kpc',
         tracer='Gaia DR2 6D stars and APOGEE', sense='prograde; printed negative in their frame', r_sun=8.12),
    dict(label='Chrobakova & Lopez-Corredoira (2021)', ref='ApJ 912, 130 (arXiv:2105.04348), abstract', value=4., err=(4., 6.), sys=0.,
         R=(12., 16.), R_from='"Galactocentric radius 12 < R < 16 kpc"',
         tracer='Gaia DR2 RVS stars', sense='positive, compared with Poggio et al.; no explicit statement', r_sun=None),
    dict(label='Dehnen et al. (2023)', ref='MNRAS 523, 1556 (arXiv:2305.09343), Table 1 and Sect. 5', value=12.4, err=(1.6, 1.6), sys=0.,
         R=(12., 12.), R_from='guiding-centre radius 12 kpc', tracer='classical Cepheids', sense='prograde, stated', r_sun=None),
    dict(label='Dehnen et al. (2023)', ref='MNRAS 523, 1556 (arXiv:2305.09343), Table 1 and Sect. 5', value=5.9, err=(1.3, 1.3), sys=0.,
         R=(14., 16.), R_from='guiding-centre radius 14 kpc, "remaining roughly at this level beyond"; outermost point 16 kpc',
         tracer='classical Cepheids', sense='prograde, stated', r_sun=None),
    dict(label='Huang et al. (2024)', ref='Nat. Astron. 8, 1294 (arXiv:2407.00319), abstract', value=-2.1, err=(.5, .5), sys=.6,
         R=(7.5, 25.), R_from='"over the Galactocentric radius [7.5, 25] kpc"',
         tracer='classical Cepheids, line of nodes against age', sense='retrograde, stated; disputed by Dehnen et al. (arXiv:2407.06341)', r_sun=8.178),
    dict(label='Jonsson & McMillan (2024)', ref='A&A 688, A38 (arXiv:2405.09624), Table 1', value=13.26, err=(.11, .11), sys=0.,
         R=(7., 16.), R_from='radii at which the warp height is fitted',
         tracer='Gaia DR3 stars with line-of-sight velocities', sense='prograde; printed negative in their frame', r_sun=8.122),
    dict(label='Zhou et al. (2024)', ref='ApJ 965, 132 (arXiv:2402.15782), abstract', value=4.9, err=(1.6, 1.6), sys=0.,
         R=(12., 14.), R_from='quoted at 13 kpc; recommended range 12-14 kpc', tracer='classical Cepheids', sense='prograde, stated', r_sun=8.),
    dict(label='Cabrera-Gadea et al. (2024)', ref='MNRAS 528, 4409 (arXiv:2401.13736), abstract and Table 4', value=9.2, err=(3.1, 3.1), sys=0.,
         R=(12., None), R_from='mean over rings at R > 12 kpc', tracer='classical Cepheids',
         sense='prograde; printed negative in their frame', r_sun=8.277),
    dict(label='Zhou et al. (2025)', ref='ApJ 989, 213 (arXiv:2507.06494), abstract', value=4.86, err=(.88, .88), sys=2.14,
         R=(12.5, None), R_from='"beyond 12.5 kpc"', tracer='classical Cepheids', sense='prograde, stated', r_sun=8.277),
    dict(label='Cabrera-Gadea et al. (2025)', ref='A&A 701, A136 (arXiv:2410.22427), abstract', value=13., err=(2., 2.), sys=0.,
         R=(12., None), R_from='"for R > 12 kpc"', tracer='thin-disc RR Lyrae', sense='prograde, stated', r_sun=None))

# Published maps drawn as contours beside the fit. The paper's own data file is kept with the study that draws it;
# here are its reference and its definition. The
# over-density is the ratio of two kernel density estimates of the stars in the plane minus 1, with bandwidths `local`
# and `mean` (kpc), on a grid of `step` kpc; `axes` is the frame of the file; `kernel` the estimator's kernel, a
# bandwidth being the kernel's half-width h. Read from the authors' repository and the text of its notebook on
# 2026-12-13; the file is checked against the paper's figure (same orientation and features). The kernel was read from
# the paper's Appendix B.1 on 2026-12-16 (the repository holds the maps, not the code that made them).
MAPS = dict(
    poggio2021=dict(label='Poggio et al. (2021)', quantity='over-density of upper-main-sequence stars in the plane, Gaia EDR3',
                    local=.3, mean=2., step=.1, axes='heliocentric X towards the Galactic centre, Y towards rotation (kpc); exactly 0 outside the sample',
                    kernel='epanechnikov_product',      # K(u_X) K(u_Y), K(u) = 3/4 (1 - u^2) for |u| < 1, u = offset / h; Sigma = sum / (N h^2)
                    ref='arXiv:2103.01970, Fig. 5 of v2 ("Figure 1B" in the notebook), kernel Appendix B.1; file overdens_grid_locscale03.npy of '
                        'github.com/epoggio/Spiral_arms_EDR3, commit 38a62ee'))

# Pitch angles of the spiral arms (degrees) as fitted by logarithmic spirals, ln R = const + (phi - phi_0) tan(pitch)
# in the repo's azimuth: positive for a trailing arm, whose radius grows against the rotation. One row per paper and
# tracer: `value`, `err` for one pitch of the whole pattern, or `arms` {name: (pitch, err)} (err None: none printed),
# arms named as the paper names them. `m` is the number of arms of a global model. Rows that also place the arm carry
# what the paper gives for that, in the paper's own solar radius: Drimmel et al.'s `ln_R0` (R0 in kpc: the arm's radius
# at the Sun's azimuth) with the azimuth range fitted, in the repo's phi. Reid et al.'s per-arm pitch angles are in
# ARMS. Each number was checked against the paper's TeX source on arXiv on 2026-12-13, Vallee's against the abstract.
PITCH_ANGLES = (
    dict(label='Vallée (2015)', tracer='meta-analysis', value=13.1, err=.6, r_sun=None,
         ref='MNRAS 450, 4277, arXiv:1505.01202, abstract (printed as -13.1 deg: inwards)'),
    dict(label='Drimmel & Spergel (2001)', tracer='dust emission', m=4, value=12.5, err=None, r_sun=8.,
         ref='ApJ 556, 181, arXiv:astro-ph/0101259, Sect. 6.2 ("approximately"; far infrared)'),
    dict(label='Drimmel & Spergel (2001)', tracer='K-band light', m=2, value=15.6, err=None, r_sun=8.,
         ref='ApJ 556, 181, arXiv:astro-ph/0101259, Sect. 5.2 (a fit to the K band alone, quoted from an earlier fit)'),
    dict(label='Eilers et al. (2020)', tracer='red giants, mean v_R', m=2, value=12., err=None, r_sun=8.122,
         ref='arXiv:2003.01132, abstract ("approximately"; a dynamical model of the mean Galactocentric radial velocity); Sect. 4.1 prints p = 0.2101 +- 0.0002 rad for a pattern speed '
             'of 12 km/s/kpc and 0.2210 +- 0.0002 for 2'),
    dict(label='Levine et al. (2006)', tracer='HI, outer disk', arms={'1': (24., None), '2': (24., None), '3': (25., None), '4': (21., None)},
         r_sun=8.5, ref='Science, DOI 10.1126/science.1128455, arXiv:astro-ph/0605728, Table 1'),
    dict(label='Hou & Han (2014)', tracer='HII regions, clouds, masers',
         arms={'1': (9.87, None), '2': (10.51, None), '3': (10.01, None), '4': (8.14, None), 'Local': (2.71, None)}, r_sun=8.3,
         ref='A&A 569, A125, arXiv:1407.7331, Table 1, four-arm model, all three tracers, R_0 = 8.3 kpc and Theta_0 = 239 km/s'),
    dict(label='Castro-Ginard et al. (2021)', tracer='open clusters, masers',
         arms={'Scutum': (14.9, 1.6), 'Sagittarius': (10.6, .8), 'Local': (8.9, 1.3), 'Perseus': (9.8, .9)}, r_sun=8.178,
         ref='A&A 652, A162, arXiv:2105.04590, Table 1'),
    dict(label='Xu et al. (2023)', tracer='masers',
         arms={'Norma': (15., 1.1), 'Sagittarius': (1.3, 5.1), 'Carina': (21.4, 4.6), 'Local': (11.3, 1.9), 'Perseus': (11., 1.1), 'Outer': (3.6, 4.1)},
         r_sun=8.15, ref='ApJ 947, 54, arXiv:2304.10690, Table 2'),
    dict(label='Xu et al. (2023)', tracer='O-B2 stars', arms={'Carina': (17.5, .9), 'Local': (10., 2.5), 'Perseus': (1.9, .3), 'Outer': (-3.9, .5)},
         r_sun=8.15, ref='ApJ 947, 54, arXiv:2304.10690, Table 2 (the Outer arm over their beta -30 to 5 deg; -1.1 +- 1.4 over 5 to 30 deg)'),
    dict(label='Drimmel et al. (2025)', tracer='classical Cepheids',
         arms={'Scutum': (10.4, 1.4), 'Sagittarius-Carina': (14.7, 1.2), 'Orion': (15.8, 2.1), 'Perseus': (21.5, 3.1)},
         ln_R0={'Scutum': (1.56, .026), 'Sagittarius-Carina': (2., .008), 'Orion': (2.25, .028), 'Perseus': (2.47, .04)}, phi_range=(180., 270.),
         r_sun=8.277, ref='A&A 698, A230, arXiv:2406.09127, Table 2 (recommended values; R = R0 exp[tan(pitch) (phi - 180 deg)])'))

# Inputs to controlled satellite encounters and timing comparisons. Model
# settings have no measurement error. Cartesian vectors are Galactocentric,
# Sun on -X and +Z towards the NGP. A winding time is not a crossing age.
# Keep the two Sgr clocks distinct. The decay in Yamsiri et al. uses simulation
# time, not time since transit. The LMC mass is one grid choice in their Eq. (3)
# convention, not a posterior estimate.
SATELLITES = dict(
    sgr_crossing=dict(
        label='Bland-Hawthorn & Tepper-García (2021)', r_sun=8.2, err=None,
        xyz_kpc=(-18., 0., 0.), vxyz_kms=(0., 0., -330.),
        ref='arXiv:2009.02434, p. 6, perturber orbit and initial conditions, downward perpendicular crossing'),
    sgr_pulse=dict(
        label='Yamsiri et al. (2026)', r_sun=8., err=None,
        mass_msun=2e10, crossing_approx_myr=100., decay_start_myr=150., decay_tau_myr=30.,
        ref='arXiv:2602.05296v1, Sect. 2, Eq. (2) and following paragraph, R_sun in Sect. 3.1'),
    sgr_age=dict(
        label='Yamsiri et al. (2026)', r_sun=8., err=None, age_range_myr=(700., 1200.),
        ref='arXiv:2602.05296v1, abstract and Sect. 6 item 1, corrugations and Outer arm, R_sun in Sect. 3.1'),
    phase_spiral_winding=dict(
        label='Antoja et al. (2023)', r_sun=8.277, err=None,
        mean_gyr=.5, range_gyr=(.3, .9), fraction_in_range=.8,
        ref='A&A 673, A115, arXiv:2212.11987, p. 10, Gaia DR3 winding times across determinations '
            '(not a confidence interval), R_sun on p. 2'),
    phase_spiral_lag=dict(
        label='Asano & Antoja (2026)', r_sun=None, err=None,
        approx_lag_gyr=.3, approx_guiding_radius_kpc=8.,
        ref='A&A 708, A226, arXiv:2510.11801v2, abstract and conclusions, estimated delay '
            'with disc self-gravity, simulation guiding radius rather than an adopted R_sun'),
    lmc_today=dict(
        label='Sheng et al. (2024)', r_sun=8.29,
        xyz_kpc=(-1.06, -41.05, -27.83), vxyz_kms=(-57.60, -225.96, 221.16),
        err=dict(xyz_kpc=(.33, 1.89, 1.28), vxyz_kms=(7.99, 12.60, 16.68)),
        ref='arXiv:2404.08975v2, Table 1, component standard errors'),
    lmc_hernquist=dict(
        label='Sheng et al. (2024)', r_sun=8.29, err=None,
        mass_msun=1.5e11, r_match_kpc=8.7, vc_approx_kms=92., gamma=1.,
        ref='arXiv:2404.08975v2, Sect. 3.1 Eq. (3) and grid, Sect. 3.2 after Eq. (6), R_sun in Table 1'))

TABLES = dict(
    SATELLITES=dict(table=SATELLITES, what='satellite encounter models, phase spiral times and LMC phase space (R_sun in kpc)',
                    read='from the papers on 2026-12-15, Sgr geometry from indexed paper text'),
    SUN=dict(table=SUN, what="the Sun's position and motion", read='carried over from Kalda et al. (2025), not re-read; z_sun has no source on record'),
    SOLAR_ACCELERATION=dict(table=SOLAR_ACCELERATION, what="the Sun's acceleration, Galactic components (km/s/Myr)",
                            read="from the papers' TeX sources on arXiv, 2026-12-17"),
    LOCAL_DENSITY=dict(table=LOCAL_DENSITY, what='local total, baryon and dark-matter densities (M_sun/pc^3)',
                       read="from the papers' TeX sources on arXiv, 2026-12-17 (the reviews too)"),
    BARYONS_LOCAL=dict(table=BARYONS_LOCAL, what='the local baryon model of McKee et al. (2015) by component',
                       read="from the TeX source of Lim et al. (2023), checked against McKee et al.'s Tables 1 and 2, 2026-12-17"),
    ARMS=dict(table=ARMS, what='spiral arms of Reid et al. (2014, 2019) as log-spiral segments', read='transcribed from the papers before 2026-12, date not recorded'),
    WARPS=dict(table=WARPS, what="the warped mid-plane of Tasso et al. (2026)", read='from the paper, 2026-12-08'),
    BAR=dict(table=BAR, what="the long bar's angle and half-length", read='from the paper, 2026-12-10'),
    BAR_ANGLES=dict(table=BAR_ANGLES, what="measured angles of the bar's major axis to the Sun-centre line (degrees)",
                    read="from the arXiv abstracts and TeX sources, 2026-12-14"),
    PATTERN_SPEEDS=dict(table=PATTERN_SPEEDS, what='pattern speeds of the bar, the spiral pattern and single arms (km/s/kpc)',
                        read='bar and spiral: the compilation of Kalda et al. (2025), not re-read, except ten bar rows checked against '
                             'their papers on 2026-12-17 (Dillamore et al. 2024 replaced, the rest matched); bar reviews: from the '
                             "papers' TeX sources, 2026-12-17; arms: from the papers, 2026-12-10"),
    WARP_PRECESSION=dict(table=WARP_PRECESSION, what="precession rate of the warp's line of nodes (km/s/kpc)", read='from the papers, 2026-12-10'),
    ROTATION_CURVES=dict(table=ROTATION_CURVES, what='circular-velocity curves (kpc, km/s)', read='from the papers, 2026-12-10 and 2026-12-17; Dillamore et al. from its figure, 2026-12-17'),
    KZ_LOCAL=dict(table=KZ_LOCAL, what='local vertical force K_z / 2 pi G (M_sun/pc^2)', read='from the papers, 2026-12-10'),
    MAPS=dict(table=MAPS, what='published maps of the plane drawn as contours', read="from the authors' repository and its notebook, 2026-12-13"),
    PITCH_ANGLES=dict(table=PITCH_ANGLES, what='pitch angles of the spiral arms (degrees, positive for a trailing arm)',
                      read="from the papers' TeX sources on arXiv, 2026-12-13; Vallee (2015) from the abstract"))


def rows(names=None):
    """Every published value as (table, label, what, value, reference): one flat view of the tables, for reading and tests."""
    pm = lambda row: f"{row['value']:g} -{row['err'][0]:g} +{row['err'][1]:g}" + (f" (sys {row['sys']:g})" if row.get('sys') else '')
    span = lambda R: f"R = {R[0]:g} kpc" if R[0] == R[1] else f"R {R[0]:g}-{R[1]:g} kpc" if R[1] else f"R > {R[0]:g} kpc"
    out = [('SUN', row['label'], key, f"{row['value']} +- {row['err']}", row['ref']) for key, row in SUN.items()]
    out += [('SATELLITES', row['label'], name,
             ', '.join(f'{k}={v}' for k, v in row.items() if k not in ('label', 'ref')), row['ref'])
            for name, row in SATELLITES.items()]
    out += [('ARMS', f'Reid et al. ({year})', arm[0], f'R_ref {arm[4]:g} kpc, pitch {arm[5]:g}/{arm[6]:g} deg, R_sun {r_sun:g}', 'Table 2')
            for year, (r_sun, arms) in ARMS.items() for arm in arms]
    out += [('WARPS', 'Tasso et al. (2026)', name, ', '.join(f'{k} {v:g}' for k, v in w.items()), 'arXiv:2611.39982, Sec. IV.2 and Table 3') for name, w in WARPS.items()]
    out += [('BAR', BAR['label'], 'angle to the Sun-centre line (deg)', '{:g}-{:g}'.format(*BAR['angle_range']), BAR['ref']),
            ('BAR', BAR['label'], 'half-length (kpc)', f"{BAR['half_length']:g} +- {BAR['half_length_err']:g}", BAR['ref'])]
    angle = lambda row: '{:g}-{:g}'.format(*row['range']) if 'range' in row else f"{row['value']:g}" + (
        '' if row['err'] is None else ' +- {:g} (stat) +- {:g} (sys)'.format(*row['err']) if isinstance(row['err'], tuple) else f" +- {row['err']:g}")
    out += [('BAR_ANGLES', row['label'], f"{row['structure']}, {row['tracer']}" + (f" (R_sun {row['r_sun']:g})" if row['r_sun'] else ''), angle(row), row['ref'])
            for row in BAR_ANGLES]
    out += [('PATTERN_SPEEDS', row['label'], f"{kind}, {row['method']}", f'{v:g} +- {e:g}' if e else f'{v:g}', row.get('ref', 'Kalda et al. (2025), literature figure'))
            for kind in ('bar', 'spiral') for row in PATTERN_SPEEDS[kind] for v, e in zip(row['values'], row['errs'])]
    out += [('PATTERN_SPEEDS', row['label'], f"bar, review: {row['what']}", '{:g}-{:g}'.format(*row['range']) if 'range' in row else f"{row['value']:g} +- {row['err']:g}",
             row['ref']) for row in PATTERN_SPEEDS['bar_reviews']]
    out += [('PATTERN_SPEEDS', row['label'], f"{row['arm']} arm, R = {row['R']:g} kpc ({row['R_from']})", f"{row['value']:g} +- {row['err']:g}", 'Table 2')
            for row in PATTERN_SPEEDS['arms']]
    out += [('WARP_PRECESSION', row['label'], f"{span(row['R'])}, {row['tracer']}", pm(row), row['ref']) for row in WARP_PRECESSION]
    out += [('ROTATION_CURVES', label, f'R = {R:g} kpc (R_sun {c["r_sun"]:g}, v_sun_y {c["v_sun_y"]:g})', f'{v:g} -{lo:g} +{hi:g}', c['ref']) for label, c in ROTATION_CURVES.items() for R, v, lo, hi in c['rows']]
    out += [('KZ_LOCAL', row['label'], f"{row['quantity']} at z = {row['z']:g} kpc", pm(row), row['ref']) for row in KZ_LOCAL]
    out += [('SOLAR_ACCELERATION', row['label'], f"a_X, a_Y, a_Z, {row['frame']} ({row['where']})",
             ', '.join(f'{v:g} +- {e:g}' for v, e in zip(row['value'], row['err'])), row['ref']) for row in SOLAR_ACCELERATION]
    out += [('LOCAL_DENSITY', row['label'], f"{row['quantity']}, {row['where']}", '{:g}-{:g}'.format(*row['range']) if 'range' in row else pm(row), row['ref'])
            for row in LOCAL_DENSITY]
    out += [('BARYONS_LOCAL', BARYONS_LOCAL['label'], f'{name} ({profile})', f'Sigma_0 {S:g} +- {e:g}, h_z {h:g}, h_R {hR:g}', BARYONS_LOCAL['ref'])
            for name, S, e, h, hR, profile in BARYONS_LOCAL['rows']]
    out += [('MAPS', m['label'], m['quantity'], f"kernels of {m['local']:g} and {m['mean']:g} kpc, grid {m['step']:g} kpc", m['ref']) for m in MAPS.values()]
    pitch = lambda v, e: f'{v:g}' + (f' +- {e:g}' if e else '')
    out += [('PITCH_ANGLES', row['label'], row['tracer'] + (f", m = {row['m']}" if row.get('m') else '') + (f" (R_sun {row['r_sun']:g})" if row['r_sun'] else ''),
             pitch(row['value'], row['err']) if 'value' in row else ', '.join(f'{name} {pitch(*v)}' for name, v in row['arms'].items()), row['ref'])
            for row in PITCH_ANGLES]
    return [r for r in out if not names or r[0] in names]


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:] or TABLES:
        print(f"\n{name}: {TABLES[name]['what']}. Read: {TABLES[name]['read']}.")
        for _, label, what, value, ref in rows((name,)):
            print(f'  {label:38s} {value:28s} {what}  [{ref}]')
