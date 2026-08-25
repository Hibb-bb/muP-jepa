#!/usr/bin/env bash
#SBATCH --account=p32626
#SBATCH --partition=data-transfer
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=lejepa-official-data
#SBATCH --output=/projects/p32626/muP-jepa/experiments/logs/%x-%j.out

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
DATASET=${DATASET:-imagenette}
DATA_ROOT=${DATA_ROOT:-/scratch/${USER}/lejepa-official-data}

export PYTHONNOUSERSITE=1
unset PYTHONPATH
if [[ -z "${HF_TOKEN:-}" ]]; then
    for token_file in "${HOME}/.cache/huggingface/token" "${HOME}/.huggingface/token"; do
        if [[ -s "${token_file}" ]]; then
            export HF_TOKEN
            HF_TOKEN=$(<"${token_file}")
            break
        fi
    done
fi
export HF_HOME=${HF_HOME:-/scratch/${USER}/huggingface}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${DATA_ROOT}}

mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}"
cd "${REPO_ROOT}"
srun "${PYTHON}" experiments/prepare_lejepa_data.py \
    --dataset "${DATASET}" \
    --data-root "${DATA_ROOT}"
