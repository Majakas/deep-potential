# Environment

Deep Potential runs in a conda environment that is created in three steps. The JAX package
depends on the GPU vendor and is installed separately; all other packages are the same on every
machine.

```
env/
├── environment.yml    conda environment: Python and the packages that do not depend on the GPU
├── jax-cuda.txt       JAX for NVIDIA GPUs
└── jax-rocm.txt       JAX for AMD GPUs
```

## Installation

```bash
# 1. Base environment
mamba env create -f env/environment.yml -n py312jax
conda activate py312jax

# 2. JAX for the GPU vendor: install one of the two
pip install -r env/jax-cuda.txt     # NVIDIA
pip install -r env/jax-rocm.txt     # AMD

# 3. The library, in editable mode
pip install -e '.[workflow,optuna,dev]'
```

Step 3 is required: it makes `deeppot` importable from any directory.

The CUDA and ROCm builds of JAX cannot be installed in the same environment. To run on both
kinds of GPU, create a second environment with the same package versions.

## Activation in the workflow

The workflow does not activate an environment. The `env.sh` of each profile sources a file
`site.sh` in the same directory, if it exists. This file is not tracked and contains the
activation command and any module commands of the machine (see
[workflow/profiles/README.md](../workflow/profiles/README.md)).

## Verification

```bash
python -c "import jax; print(jax.devices())"          # should list a GPU
cd /tmp && python -c "import deeppot; print(deeppot.provenance())"
```

The second command is run from another directory to confirm that the package is installed and
not only importable from the repository root.

## Recording the environment for a publication

`environment.yml` gives minimum versions, not exact ones. To record the exact environment used
for published results:

```bash
conda env export --no-builds > environment.lock.yml
pip freeze                   > requirements.lock.txt
```
