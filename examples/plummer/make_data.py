"""Draw a Plummer sphere as a Deep Potential training file.

Units are G = M = a = 1. The stars are drawn out to `--r-pad`, and the file declares the
volume `r < --r-out`: the shell between the two is padding, which keeps the flows from
having to learn a sharp edge. Sampling and the potential fit use the declared volume only.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from deeppot.plummer.plummer_sphere import UnitPlummerSphere


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=262144, help="number of stars")
    parser.add_argument("--r-out", type=float, default=3.0, help="radius of the declared volume")
    parser.add_argument("--r-pad", type=float, default=3.5, help="radius the stars are drawn to")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/plummer.h5"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    eta = UnitPlummerSphere(r_max=args.r_pad).sample_df(args.n, rng=rng).astype("f4")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out, "w") as f:
        dset = f.create_dataset("eta", data=eta)            # (n, 6): x, y, z, v_x, v_y, v_z
        dset.attrs["volume_type"] = "sphere"
        dset.attrs["r_out"] = args.r_out
        f.create_dataset("weights", data=np.ones(args.n, dtype="f4"))
    print(f"wrote {args.out}: {args.n} stars, {np.mean(np.linalg.norm(eta[:, :3], axis=1) < args.r_out):.1%} "
          f"inside r < {args.r_out}")


if __name__ == "__main__":
    main()
