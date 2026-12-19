"""Build a small, self-contained input set for the denoising smoke run.

Takes the 6D mock subset in tests/data/denoising_smoke and shrinks the flow to something that trains in seconds. The
numbers it produces mean nothing; only that the whole path runs does.
"""
import argparse
import json
from pathlib import Path

import h5py

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "denoising_smoke"


def subset(fin, fout, n):
    with h5py.File(fin, "r") as f, h5py.File(fout, "w") as g:
        for k in f:
            d = g.create_dataset(k, data=f[k][:n])
            if k == "eta":
                d.attrs.update(dict(f["eta"].attrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=DATA)
    ap.add_argument("--n-train", type=int, default=4096)
    ap.add_argument("--n-test", type=int, default=20000)
    args = ap.parse_args()

    train = args.source / "train.h5"
    test = args.source / "test.h5"
    options = args.source / "options_base.json"
    for p in (train, test, options):
        if not p.exists():
            raise SystemExit(f"missing input: {p}")

    (args.out / "data").mkdir(parents=True, exist_ok=True)
    subset(train, args.out / "data" / "train.h5", args.n_train)
    subset(test, args.out / "data" / "test.h5", args.n_test)

    opt = json.loads(options.read_text())
    for key in ("spatial_flow_opts", "conditional_velocity_flow_opts"):
        o = opt["df"][key]
        o["n_epochs"], o["batch_size"] = 20, 256
        o["vector_field_opts"] = {"type": "FourierTimeResMLP", "width": 32, "depth": 2,
                                  "time_embedding_dim": 8}
    (args.out / "options.json").write_text(json.dumps(opt, indent=2))

    (args.out / "config.yaml").write_text("""\
data: {train: data/train.h5, truth_test: data/test.h5}
options: options.json
out: run
em: {n_iterations: 3, seed: 12345, n_diag_stars: 512}
estep: {n_draws: 4, star_chunk: 2048, log_prob_batch: 2048}
mstep: {budget_frac: 0.25}
eval: {n_points: 2048, grad_batch_size: 1024}
""")
    print(f"smoke inputs written to {args.out}")


if __name__ == "__main__":
    main()
