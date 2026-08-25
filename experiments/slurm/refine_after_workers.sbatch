#!/usr/bin/env bash
# Submit the focused lambda grid after all worker benchmarks have succeeded.
# The dependency is supplied when this controller is submitted.
#SBATCH --account=p32626
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --job-name=lejepa-refine-launch
#SBATCH --output=/projects/p32626/muP-jepa/experiments/logs/lejepa-refine-launch-%j.out

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
RUN_ROOT=${RUN_ROOT:-/scratch/${USER}/lejepa-official-runs}
WORKER_TAG=${WORKER_TAG:-workers-20260825}
REFINE_TAG=${REFINE_TAG:-refine-20260825}
DATA_ROOT=${DATA_ROOT:-/scratch/${USER}/imagenet-1k-hf}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}

cd "${REPO_ROOT}"
current_commit=$(git rev-parse HEAD)
if [[ -n "${EXPECTED_COMMIT}" && "${current_commit}" != "${EXPECTED_COMMIT}" ]]; then
    echo "Expected experiment commit ${EXPECTED_COMMIT}, found ${current_commit}" >&2
    exit 1
fi
if ! git diff --quiet -- experiments; then
    echo "Refusing to launch from an experiment worktree with uncommitted changes" >&2
    exit 1
fi

selection_file="${RUN_ROOT}/worker-selection-${WORKER_TAG}.json"
"${PYTHON}" experiments/analyze_lejepa_workers.py \
    "${RUN_ROOT}" \
    --run-name-contains "${WORKER_TAG}" \
    --output "${selection_file}"

selected_workers=$("${PYTHON}" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["workers"])' \
    "${selection_file}")
case "${selected_workers}" in
    4|8|16) ;;
    *)
        echo "Invalid selected worker count: ${selected_workers}" >&2
        exit 1
        ;;
esac

export RUN_ROOT DATA_ROOT
export RUN_TAG="${REFINE_TAG}"
export WORKERS="${selected_workers}"
export PARTITION=gengpu
export GPU_TYPE=h100
export TIME_LIMIT=08:00:00
export DATASET=hf-imagenet
export M_SLICES=512
export LEARNING_RATE=4e-4
export MAX_STEPS=5000
export WARMUP_STEPS=500
export VAL_CHECK_INTERVAL=500
export LIMIT_VAL_BATCHES=16
export WANDB_MODE=online

bash experiments/slurm/launch_reference.sh refine
