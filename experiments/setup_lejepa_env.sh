#!/usr/bin/env bash
# Build the environment used by the SLURM scripts.

set -euo pipefail

ENV_DIR=${ENV_DIR:-/scratch/${USER}/lejepa-official-py312}

/usr/bin/python3.12 -m venv "${ENV_DIR}"
unset PYTHONPATH
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/scratch/${USER}/pip-cache}
export TMPDIR=${TMPDIR:-/scratch/${USER}/pip-tmp}
mkdir -p "${PIP_CACHE_DIR}" "${TMPDIR}"
"${ENV_DIR}/bin/python" -m pip install --upgrade pip
"${ENV_DIR}/bin/python" -m pip install \
    --index-url https://download.pytorch.org/whl/cu126 \
    torch torchvision
"${ENV_DIR}/bin/python" -m pip install \
    setuptools-scm vcs-versioning hatchling
"${ENV_DIR}/bin/python" -m pip install \
    --no-build-isolation --no-deps \
    -r experiments/requirements-lejepa.txt
"${ENV_DIR}/bin/python" -m pip install \
    "datasets>=2.20" "pyarrow>=20" scipy pandas scikit-learn \
    lightning torchmetrics hydra-core omegaconf loguru tabulate rich \
    requests-cache prettytable submitit "timm>=0.9.9" zstandard typer transformers \
    wandb hydra-submitit-launcher matplotlib richuru opt-einsum \
    opencv-python-headless kornia "minari[hdf5]>=0.5.3" pylance pytest
