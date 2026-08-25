#!/usr/bin/env bash
#SBATCH --account=p32626
#SBATCH --partition=gengpu-long
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=lejepa
#SBATCH --output=/projects/p32626/muP-jepa/experiments/logs/%x-%j.out

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}

if [[ ! -x "${PYTHON}" ]]; then
    echo "Python environment not found: ${PYTHON}" >&2
    exit 1
fi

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
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export WANDB_DIR=${WANDB_DIR:-/scratch/${USER}/wandb}
export TORCH_HOME=${TORCH_HOME:-/scratch/${USER}/torch}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

mkdir -p "${HF_DATASETS_CACHE}" "${WANDB_DIR}" "${TORCH_HOME}"
cd "${REPO_ROOT}"

srun "${PYTHON}" experiments/lejepa_pretrain.py "$@"
