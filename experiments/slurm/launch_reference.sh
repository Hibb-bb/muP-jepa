#!/usr/bin/env bash
# Launch the small-model LeJEPA integration test or lambda-reference sweep.
#
# Usage:
#   bash experiments/slurm/launch_reference.sh smoke
#   bash experiments/slurm/launch_reference.sh sweep
#
# Environment overrides:
#   DATASET=imagenette|hf-imagenet|imagefolder
#   DATA_ROOT=/path/to/cache-or-imagefolder
#   WANDB_MODE=online|offline|disabled
#   MAX_STEPS=...
#   PARTITION=...
#   GPU_TYPE=h100|a100
#   TIME_LIMIT=HH:MM:SS
#   VAL_CHECK_INTERVAL=training steps

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
MODE=${1:-smoke}
DATASET=${DATASET:-imagenette}
DATA_ROOT=${DATA_ROOT:-/scratch/${USER}/lejepa-official-data}
MODEL=${MODEL:-vit_tiny_patch16_224}
PARAMETRIZATION=${PARAMETRIZATION:-mup}
M_SLICES=${M_SLICES:-1024}
BATCH_SIZE=${BATCH_SIZE:-128}
LEARNING_RATE=${LEARNING_RATE:-4e-4}
WANDB_MODE=${WANDB_MODE:-online}
PARTITION=${PARTITION:-gengpu-long}
GPU_TYPE=${GPU_TYPE:-h100}
if [[ -z "${TIME_LIMIT:-}" ]]; then
    if [[ "${MODE}" == "smoke" ]]; then
        TIME_LIMIT=01:00:00
    else
        TIME_LIMIT=04:00:00
    fi
fi
if [[ -z "${VAL_CHECK_INTERVAL:-}" ]]; then
    if [[ "${MODE}" == "smoke" ]]; then
        VAL_CHECK_INTERVAL=0
    else
        VAL_CHECK_INTERVAL=500
    fi
fi
RUN_ROOT=${RUN_ROOT:-/scratch/${USER}/lejepa-official-runs}
SBATCH_SCRIPT="${REPO_ROOT}/experiments/slurm/lejepa_gpu.sbatch"

mkdir -p "${REPO_ROOT}/experiments/logs" "${RUN_ROOT}"

submit_one() {
    local paper_lambda=$1
    local max_steps=$2
    local label=$3
    local lambda_name=${paper_lambda//./p}
    local run_name="${label}-${PARAMETRIZATION}-lambda${lambda_name}"
    local output_dir="${RUN_ROOT}/${run_name}"
    local job_id
    job_id=$(sbatch \
        --parsable \
        --partition="${PARTITION}" \
        --gres="gpu:${GPU_TYPE}:1" \
        --time="${TIME_LIMIT}" \
        --job-name="${run_name}" \
        --output="${REPO_ROOT}/experiments/logs/${run_name}-%j.out" \
        "${SBATCH_SCRIPT}" \
        --dataset "${DATASET}" \
        --data-root "${DATA_ROOT}" \
        --output-dir "${output_dir}" \
        --run-name "${run_name}" \
        --model "${MODEL}" \
        --parametrization "${PARAMETRIZATION}" \
        --proj-dim 64 \
        --lamb "${paper_lambda}" \
        --m-slices "${M_SLICES}" \
        --n-points 17 \
        --t-max 5 \
        --global-views 2 \
        --local-views 6 \
        --epochs 100 \
        --max-steps "${max_steps}" \
        --batch-size "${BATCH_SIZE}" \
        --workers 4 \
        --learning-rate "${LEARNING_RATE}" \
        --val-check-interval "${VAL_CHECK_INTERVAL}" \
        --wandb-mode "${WANDB_MODE}" \
        --wandb-project LeJEPA-GOAT)
    echo "${run_name}: ${job_id}"
}

case "${MODE}" in
    smoke)
        submit_one 0.05 "${MAX_STEPS:-100}" "${DATASET}-smoke"
        ;;
    sweep)
        steps=${MAX_STEPS:-2000}
        for paper_lambda in 0.005 0.01 0.02 0.04 0.08 0.16; do
            submit_one "${paper_lambda}" "${steps}" "${DATASET}-reference"
        done
        ;;
    *)
        echo "Unknown mode '${MODE}'. Use smoke or sweep." >&2
        exit 2
        ;;
esac
