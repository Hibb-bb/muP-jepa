#!/usr/bin/env bash
# Compare DataLoader settings sequentially inside one H100 allocation.
# Keeping all cases on one node removes most node and filesystem variability.
#SBATCH --account=p32626
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --job-name=lejepa-loaderbench
#SBATCH --output=/projects/p32626/muP-jepa/experiments/logs/lejepa-loaderbench-%j.out

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
DATA_ROOT=${DATA_ROOT:-/scratch/${USER}/imagenet-1k-hf}
RUN_ROOT=${RUN_ROOT:-/scratch/${USER}/lejepa-official-runs}
RUN_TAG=${RUN_TAG:-loaderbench-${SLURM_JOB_ID}}
MAX_STEPS=${MAX_STEPS:-300}
M_SLICES=${M_SLICES:-512}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}
GIT=${GIT:-/usr/bin/git}

if [[ ! -x "${PYTHON}" ]]; then
    echo "Python environment not found: ${PYTHON}" >&2
    exit 1
fi
if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "ImageNet cache not found: ${DATA_ROOT}" >&2
    exit 1
fi
if [[ -z "${EXPECTED_COMMIT}" ]]; then
    echo "EXPECTED_COMMIT is required for a reproducible benchmark" >&2
    exit 1
fi
if [[ ! -x "${GIT}" ]]; then
    echo "Git executable not found: ${GIT}" >&2
    exit 1
fi

mkdir -p "${REPO_ROOT}/experiments/logs" "${RUN_ROOT}"
cd "${REPO_ROOT}"
current_commit=$("${GIT}" rev-parse HEAD)
if [[ "${current_commit}" != "${EXPECTED_COMMIT}" ]]; then
    echo "Expected experiment commit ${EXPECTED_COMMIT}, found ${current_commit}" >&2
    exit 1
fi
if [[ -n "$("${GIT}" status --porcelain -- experiments tests)" ]]; then
    echo "Refusing to benchmark with uncommitted experiment or test changes" >&2
    exit 1
fi
export EXPECTED_COMMIT
export GPU_SAMPLE_SECONDS=1
export WANDB_MODE=disabled

run_case() {
    local workers=$1
    local prefetch_factor=$2
    local label=$3
    local tag=$4
    local run_name="hf-imagenet-${label}-M${M_SLICES}-w${workers}-p${prefetch_factor}-${tag}"
    local output_dir="${RUN_ROOT}/${run_name}"
    local status

    echo "Starting ${run_name}"
    if bash experiments/slurm/lejepa_gpu.sbatch \
        --dataset hf-imagenet \
        --data-root "${DATA_ROOT}" \
        --output-dir "${output_dir}" \
        --run-name "${run_name}" \
        --model vit_tiny_patch16_224 \
        --parametrization mup \
        --proj-dim 64 \
        --lamb 0.05 \
        --m-slices "${M_SLICES}" \
        --n-points 17 \
        --t-max 5 \
        --global-views 2 \
        --local-views 6 \
        --epochs 100 \
        --max-steps "${MAX_STEPS}" \
        --batch-size 128 \
        --eval-batch-size 256 \
        --workers "${workers}" \
        --prefetch-factor "${prefetch_factor}" \
        --pin-memory \
        --learning-rate 4e-4 \
        --warmup-steps 500 \
        --schedule-steps 0 \
        --checkpoint-every-steps 1000000 \
        --stats-samples 4096 \
        --val-check-interval 0 \
        --limit-val-batches 0 \
        --throughput-log-every 25 \
        --wandb-mode disabled; then
        echo "Finished ${run_name}"
    else
        status=$?
        echo "Training command failed for ${run_name} with status ${status}" >&2
        return "${status}"
    fi
}

# Every measured process uses seed zero and therefore sees the same first
# MAX_STEPS batches.  Warm that exact prefix once so later cases are not favored
# merely because an earlier case populated the node's filesystem cache.
run_case 16 2 loaderwarm "warmcache-${SLURM_JOB_ID}"

failed_cases=0
for workers in 16 24 32; do
    for prefetch_factor in 2 4; do
        if ! run_case "${workers}" "${prefetch_factor}" loaderbench "${RUN_TAG}"; then
            echo "FAILED loader case workers=${workers} prefetch=${prefetch_factor}" >&2
            failed_cases=$((failed_cases + 1))
        fi
    done
done

echo "Measured loader cases failed: ${failed_cases}"

"${PYTHON}" experiments/analyze_lejepa_loader.py \
    "${RUN_ROOT}" \
    --run-name-contains "${RUN_TAG}" \
    --output "${RUN_ROOT}/loader-selection-${RUN_TAG}.json"
