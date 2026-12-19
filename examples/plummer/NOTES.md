# A Plummer sphere, recovered from its own stars

The smallest complete run. It draws 262,144 stars from a Plummer sphere (units G = M = a = 1),
fits the method to them without any knowledge of the model, and compares the potential it finds
with the true one. Use it to check an installation and to see what a run directory holds before
starting your own. [docs/running.md](../../docs/running.md) explains each piece.

## Running it

With the Python environment active (see `env/README.md`):

```bash
./run.sh                  # GPU 0
DPOT_GPU=1 ./run.sh       # another GPU
```

It takes about 20 minutes on one recent GPU. Most of that is the two flows; compiling each step
takes longer than some of the steps themselves. Rerunning resumes: every step skips what exists.

`run.sh` does three things:

1. `make_data.py` writes `data/plummer.h5`, the training file
   ([docs/data_format.md](../../docs/data_format.md)).
2. `dpot-run all_bestfit` runs the workflow: two flows, a shared sample of 131,072 points, each
   flow's gradients there, their combination, and two potentials fitted to it.
3. `compare.py` evaluates the fitted potentials on shells and writes `outputs/compare.png`.

## What to expect

`compare.py` prints the median error over 0.3 < r < 2.5. Two runs of these settings gave

| | first run | second run |
|---|---|---|
| radial acceleration | 6.2% | 5.9% |
| density, ∇²Φ / 4πG | 14.8% | 14.7% |

and a figure in which the fitted force follows the true curve through its minimum and the density
follows the truth over two decades. Training is not bit-reproducible, so your digits will differ
by about this much.

The error is the flows'. A potential fitted to the exact gradients of the Plummer distribution
function, at the same points and with the same settings, has errors of 0.2% and 1%. The flows here
are small and trained briefly, and they return gradients about 5% too shallow in position and 2%
in velocity. Flows with a quarter of the training steps and under half the parameters are 33% too
shallow in position, and the force is then 36% off; a smaller flow trained twice as long as here
gave 3% in the force and 12% in the density, for 1.7 times the training time. A potential is only
as good as the gradients it is fitted to. For a real analysis the flow architecture is searched
(`docs/running.md`, "Choosing hyperparameters") and the ensembles are larger.

## What is special about this system

- **Units.** `gaia_units: false` in `config.yaml`: the data are not in kpc and 100 km/s.
- **The frame.** The sphere is at rest and centred on the origin, so `frameshift_opts` in
  `options.json` sets the rotation, the centre and the frame's velocity to zero and trains none of
  them. A rotating system leaves `omega` trainable.
- **The volume.** Stars are drawn to r = 3.5 and the file declares r < 3. The shell between is
  padding, so the flows do not have to learn a sharp edge.
- **No selection.** Every star is observed. The method would give the same potential for any
  selection that depends on position alone, because it models the velocities at each position
  and not the number of stars there.

## The outputs

```
data/plummer.h5                              the catalogue
outputs/bestfit/models/df/flow_<i>/          the flows
outputs/bestfit/data/df_samples_n2.h5        the shared sample
outputs/bestfit/data/df_gradients_n2.h5      the combined gradients the potentials are fitted to
outputs/bestfit/models/Phi_n2/Phi_<i>/       the potentials
outputs/bestfit/logs/                        one log per step
outputs/provenance/                          the configuration this run used
outputs/compare.png                          the comparison
```
