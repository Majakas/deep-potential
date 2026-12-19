# Example: a Plummer sphere

This directory is a small, complete run. It draws 262,144 stars from a Plummer sphere (units
G = M = a = 1), fits the potential from the stars alone, and compares the result with the
analytic potential. It can be used to check an installation and to see the structure of a run
directory. [docs/running.md](../../docs/running.md) describes each part of a run in detail.

## Usage

Activate the Python environment (see [env/README.md](../../env/README.md)), then:

```bash
./run.sh                  # uses GPU 0
DPOT_GPU=1 ./run.sh       # uses another GPU
```

The run takes about 20 minutes on one recent GPU, most of which is spent training the two flows.
Each step is skipped if its output exists, so repeating the command resumes an interrupted run.

`run.sh` performs three steps:

1. `make_data.py` writes the catalogue `data/plummer.h5`
   ([docs/data_format.md](../../docs/data_format.md)).
2. `dpot-run all_bestfit` runs the workflow: two flows, a shared sample of 131,072 points, the
   gradients of each flow at those points, their combination, and two potentials fitted to the
   combined gradients.
3. `compare.py` evaluates the fitted potentials on spherical shells and writes
   `outputs/compare.png`.

## Expected results

`compare.py` prints the median relative error over 0.3 < r < 2.5. Two runs with these settings
gave:

| Quantity | Run 1 | Run 2 |
|---|---|---|
| Radial acceleration | 6.2% | 5.9% |
| Density, ∇²Φ / 4πG | 14.8% | 14.7% |

In the figure, the fitted acceleration follows the analytic curve through its minimum, and the
fitted density follows the analytic density over two orders of magnitude. Training is not
bit-reproducible, so the values differ between runs by about the amount shown in the table.

### Accuracy

The error is dominated by the flows. A potential fitted to the exact gradients of the Plummer
distribution function, at the same points and with the same settings, has errors of 0.2% in the
acceleration and 1% in the density. The flows in this example are small and trained for a short
time, and their gradients are about 5% too shallow in position and 2% too shallow in velocity.

For comparison, flows with less than half the parameters and a quarter of the training steps
gave position gradients 33% too shallow and an acceleration error of 36%. A smaller flow trained
for twice as many epochs gave 3% in the acceleration and 12% in the density, at 1.7 times the
training time. In an analysis of real data, the flow architecture is selected by a search
([docs/running.md](../../docs/running.md), "Hyperparameter search") and the ensembles are
larger.

## Settings specific to this example

- Units: `gaia_units: false` in `config.yaml`, because the data are not in kpc and 100 km/s.
- Frame: the sphere is at rest and centred on the origin, so `frameshift_opts` in `options.json`
  sets the rotation rate, the centre and the velocity of the frame to zero and does not train
  them. For a rotating system, `omega` is left trainable.
- Volume: stars are drawn out to r = 3.5, and the catalogue declares the volume r < 3. The shell
  in between is a margin, so that the flows do not have to represent a sharp boundary.
- Selection: every star is observed. The method gives the same potential for any selection that
  depends on position alone, because it models the velocity distribution at each position and
  not the number of stars there.

## Outputs

```
data/plummer.h5                              the catalogue
outputs/bestfit/models/df/flow_<i>/          the flows
outputs/bestfit/data/df_samples_n2.h5        the shared sample
outputs/bestfit/data/df_gradients_n2.h5      the combined gradients used to fit the potentials
outputs/bestfit/models/Phi_n2/Phi_<i>/       the potentials
outputs/bestfit/logs/                        one log per step
outputs/provenance/                          the configuration used by this run
outputs/compare.png                          the comparison figure
```

In a run of your own, the notes on its purpose and status are kept in a `NOTES.md` in the run
directory.
