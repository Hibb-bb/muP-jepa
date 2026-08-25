#!/usr/bin/env bash
# Launch LeJEPA smoke tests, worker benchmarks, or lambda calibration sweeps.
#
# Usage:
#   bash experiments/slurm/launch_reference.sh smoke
#   bash experiments/slurm/launch_reference.sh workers
#   bash experiments/slurm/launch_reference.sh refine
#   bash experiments/slurm/launch_reference.sh sweep
#
# Important environment overrides:
#   DATASET=imagenette|hf-imagenet|imagefolder
#   DATA_ROOT=/path/to/cache-or-imagefolder
#   WORKERS=8
#   M_SLICES=512
#   MAX_STEPS=5000
#   WARMUP_STEPS=500
#   LEARNING_RATE=4e-4
#   VAL_CHECK_INTERVAL=500
#   LIMIT_VAL_BATCHES=16
#   WANDB_MODE=online|offline|disabled
#   PARTITION=gengpu-long
#   GPU_TYPE=h100|a100
#   TIME_LIMIT=HH:MM:SS

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
MODE=${1:-smoke}
DATASET=${DATASET:-imagenette}
DATA_ROOT=${DATA_ROOT:-/scratch/${USER}/lejepa-official-data}
MODEL=${MODEL:-vit_tiny_patch16_224}
PARAMETRIZATION=${PARAMETRIZATION:-mup}
if [[ -z "${M_SLICES+x}" ]]; then
    case "${MODE}" in
        workers|refine) M_SLICES=512 ;;
        *) M_SLICES=1024 ;;
    esac
fi
BATCH_SIZE=${BATCH_SIZE:-128}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-256}
LEARNING_RATE=${LEARNING_RATE:-4e-4}
WORKERS=${WORKERS:-8}
PREFETCH_FACTOR=${PREFETCH_FACTOR:-2}
WARMUP_STEPS=${WARMUP_STEPS:-500}
SCHEDULE_STEPS=${SCHEDULE_STEPS:-0}
CHECKPOINT_EVERY_STEPS=${CHECKPOINT_EVERY_STEPS:-500}
STATS_SAMPLES=${STATS_SAMPLES:-4096}
WANDB_MODE=${WANDB_MODE:-online}
PARTITION=${PARTITION:-gengpu-long}
GPU_TYPE=${GPU_TYPE:-h100}
MEMORY=${MEMORY:-48G}
RUN_ROOT=${RUN_ROOT:-/scratch/${USER}/lejepa-official-runs}
RUN_TAG=${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
SBATCH_SCRIPT="${REPO_ROOT}/experiments/slurm/lejepa_gpu.sbatch"

if [[ -z "${TIME_LIMIT:-}" ]]; then
    case "${MODE}" in
        smoke|workers) TIME_LIMIT=01:00:00 ;;
        refine) TIME_LIMIT=08:00:00 ;;
        *) TIME_LIMIT=04:00:00 ;;
    esac
fi
if [[ -z "${VAL_CHECK_INTERVAL:-}" ]]; then
    case "${MODE}" in
        smoke|workers) VAL_CHECK_INTERVAL=0 ;;
        *) VAL_CHECK_INTERVAL=500 ;;
    esac
fi
if [[ -z "${LIMIT_VAL_BATCHES:-}" ]]; then
    case "${MODE}" in
        refine) LIMIT_VAL_BATCHES=16 ;;
        *) LIMIT_VAL_BATCHES=0 ;;
    esac
fi

mkdir -p "${REPO_ROOT}/experiments/logs" "${RUN_ROOT}"

submit_one() {
    local paper_lambda=$1
    local max_steps=$2
    local label=$3
    local workers=$4
    local cpus=${CPUS_PER_TASK:-${workers}}
    local lambda_name=${paper_lambda//./p}
    local run_name="${label}-${PARAMETRIZATION}-M${M_SLICES}-lambda${lambda_name}-w${workers}-${RUN_TAG}"
    local output_dir="${RUN_ROOT}/${run_name}"
    local job_id
    local -a pin_memory_arg=(--pin-memory)
    local -a resume_arg=()
    if [[ "${PIN_MEMORY:-1}" == "0" ]]; then
        pin_memory_arg=(--no-pin-memory)
    fi
    if [[ -n "${RESUME_FROM:-}" ]]; then
        resume_arg=(--resume-from "${RESUME_FROM}")
    fi
    job_id=$(sbatch \
        --parsable \
        --partition="${PARTITION}" \
        --gres="gpu:${GPU_TYPE}:1" \
        --cpus-per-task="${cpus}" \
        --mem="${MEMORY}" \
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
        --eval-batch-size "${EVAL_BATCH_SIZE}" \
        --workers "${workers}" \
        --prefetch-factor "${PREFETCH_FACTOR}" \
        "${pin_memory_arg[@]}" \
        --learning-rate "${LEARNING_RATE}" \
        --warmup-steps "${WARMUP_STEPS}" \
        --schedule-steps "${SCHEDULE_STEPS}" \
        --checkpoint-every-steps "${CHECKPOINT_EVERY_STEPS}" \
        --stats-samples "${STATS_SAMPLES}" \
        --val-check-interval "${VAL_CHECK_INTERVAL}" \
        --limit-val-batches "${LIMIT_VAL_BATCHES}" \
        "${resume_arg[@]}" \
        --wandb-mode "${WANDB_MODE}" \
        --wandb-project LeJEPA-GOAT)
    echo "${run_name}: ${job_id} (${output_dir})"
}

case "${MODE}" in
    smoke)
        submit_one 0.05 "${MAX_STEPS:-100}" "${DATASET}-smoke" "${WORKERS}"
        ;;
    workers)
        steps=${MAX_STEPS:-300}
        for worker_count in 4 8 16; do
            submit_one 0.015 "${steps}" "${DATASET}-workerbench" "${worker_count}"
        done
        ;;
    refine)
        steps=${MAX_STEPS:-5000}
        for paper_lambda in 0.0125 0.015 0.0175; do
            submit_one "${paper_lambda}" "${steps}" "${DATASET}-refine" "${WORKERS}"
        done
        ;;
    sweep)
        steps=${MAX_STEPS:-2000}
        for paper_lambda in 0.005 0.01 0.02 0.04 0.08 0.16; do
            submit_one "${paper_lambda}" "${steps}" "${DATASET}-reference" "${WORKERS}"
        done
        ;;
    *)
        echo "Unknown mode '${MODE}'. Use smoke, workers, refine, or sweep." >&2
        exit 2
        ;;
esac
