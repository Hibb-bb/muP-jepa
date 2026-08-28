#!/usr/bin/env bash
#SBATCH --account=p32626
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --job-name=lejepa
#SBATCH --output=/projects/p32626/muP-jepa/experiments/logs/%x-%j.out

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
GIT=${GIT:-/usr/bin/git}
SRUN=${SRUN:-/usr/bin/srun}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}

if [[ ! -x "${PYTHON}" ]]; then
    echo "Python environment not found: ${PYTHON}" >&2
    exit 1
fi
if [[ ! -x "${SRUN}" ]]; then
    echo "srun executable not found: ${SRUN}" >&2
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
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

mkdir -p "${HF_DATASETS_CACHE}" "${WANDB_DIR}" "${TORCH_HOME}"
cd "${REPO_ROOT}"
if [[ ! -x "${GIT}" ]]; then
    echo "Git executable not found: ${GIT}" >&2
    exit 1
fi
current_commit=$("${GIT}" rev-parse HEAD)
if [[ -n "${EXPECTED_COMMIT}" && "${current_commit}" != "${EXPECTED_COMMIT}" ]]; then
    echo "Expected experiment commit ${EXPECTED_COMMIT}, found ${current_commit}" >&2
    exit 1
fi
if [[ -n "$("${GIT}" status --porcelain -- experiments tests)" ]]; then
    echo "Refusing to train with uncommitted experiment or test changes" >&2
    exit 1
fi
export LEJEPA_EXPERIMENT_COMMIT="${current_commit}"

output_dir=""
args=("$@")
for ((index = 0; index < ${#args[@]}; index++)); do
    if [[ "${args[index]}" == "--output-dir" && $((index + 1)) -lt ${#args[@]} ]]; then
        output_dir=${args[index + 1]}
        break
    fi
done

monitor_pid=""
stop_gpu_monitor() {
    if [[ -n "${monitor_pid}" ]]; then
        kill "${monitor_pid}" 2>/dev/null || true
        wait "${monitor_pid}" 2>/dev/null || true
    fi
}
trap stop_gpu_monitor EXIT

if [[ -n "${output_dir}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    mkdir -p "${output_dir}"
    gpu_sample_seconds=${GPU_SAMPLE_SECONDS:-5}
    nvidia-smi \
        --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu \
        --format=csv \
        --loop="${gpu_sample_seconds}" >"${output_dir}/gpu-utilization.csv" 2>&1 &
    monitor_pid=$!
fi

"${SRUN}" "${PYTHON}" experiments/lejepa_pretrain.py "$@"
