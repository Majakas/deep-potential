# Environments

One conda environment, in two steps, because **JAX's accelerator wheel differs by GPU vendor**
and everything else is identical.

```
env/
├── environment.yml    conda env: python and the accelerator-independent stack
├── jax-cuda.txt       JAX for NVIDIA GPUs
└── jax-rocm.txt       JAX for AMD GPUs
```

## Creating the environment

```bash
# 1. Base env (same everywhere)
mamba env create -f env/environment.yml -n py312jax
conda activate py312jax

# 2. The accelerator-specific JAX wheel: pick ONE
pip install -r env/jax-cuda.txt     # NVIDIA
pip install -r env/jax-rocm.txt     # AMD

# 3. The library itself, editable
pip install -e '.[workflow,optuna,dev]'
```

Step 3 is what makes `import deeppot` work from any directory, with no `sys.path`
manipulation. If you skip it, nothing else will work.

JAX's CUDA and ROCm builds do not coexist in one environment. If you run on both kinds of GPU,
make a second environment for the other one at the same package versions, so results from the
two are produced by the same code.

## Where the environment is activated

The workflow never activates an environment itself. Each profile's `env.sh` sources a
`site.sh` beside it when one exists, and that file, which is yours and untracked, holds the
activation and any module lines (`workflow/profiles/README.md`). So what differs between
machines is declared in two places, here and in the profile, and nowhere in the Snakefile.

## Verifying

```bash
python -c "import jax; print(jax.devices())"          # must list a GPU, not just CPU
cd /tmp && python -c "import deeppot; print(deeppot.provenance())"
```

The second command deliberately runs from `/tmp`: if it works there, the install is real
rather than an accident of the working directory.

## Pinning for a paper

The versions in `environment.yml` are floors, not pins. Record the exact resolved environment
next to published results:

```bash
conda env export --no-builds > environment.lock.yml
pip freeze                   > requirements.lock.txt
```
