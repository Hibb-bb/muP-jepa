#!/usr/bin/env bash
# Select the fastest successful loader configuration and launch the corrected
# 5,000-step paper-loss lambda sweep. Submit with afterok:<loader-job-id>.
#SBATCH --account=p32626
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --job-name=lejepa-paper-sweep-launch
#SBATCH --output=/projects/p32626/muP-jepa/experiments/logs/lejepa-paper-sweep-launch-%j.out

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
GIT=${GIT:-/usr/bin/git}
RUN_ROOT=${RUN_ROOT:-/scratch/${USER}/lejepa-official-runs}
DATA_ROOT=${DATA_ROOT:-/scratch/${USER}/imagenet-1k-hf}
LOADER_TAG=${LOADER_TAG:-}
SWEEP_TAG=${SWEEP_TAG:-}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}

if [[ -z "${LOADER_TAG}" || -z "${SWEEP_TAG}" || -z "${EXPECTED_COMMIT}" ]]; then
    echo "LOADER_TAG, SWEEP_TAG, and EXPECTED_COMMIT are required" >&2
    exit 1
fi
if [[ ! -x "${GIT}" ]]; then
    echo "Git executable not found: ${GIT}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
current_commit=$("${GIT}" rev-parse HEAD)
if [[ "${current_commit}" != "${EXPECTED_COMMIT}" ]]; then
    echo "Expected experiment commit ${EXPECTED_COMMIT}, found ${current_commit}" >&2
    exit 1
fi
if [[ -n "$("${GIT}" status --porcelain -- experiments tests)" ]]; then
    echo "Refusing to launch with uncommitted experiment or test changes" >&2
    exit 1
fi

selection_file="${RUN_ROOT}/loader-selection-${LOADER_TAG}.json"
if [[ ! -s "${selection_file}" ]]; then
    echo "Loader selection not found: ${selection_file}" >&2
    exit 1
fi

selected_workers=$("${PYTHON}" -c \
    'import json,sys; x=json.load(open(sys.argv[1])); print(x["selected"]["workers"])' \
    "${selection_file}")
selected_prefetch=$("${PYTHON}" -c \
    'import json,sys; x=json.load(open(sys.argv[1])); print(x["selected"]["prefetch_factor"])' \
    "${selection_file}")
selected_commit=$("${PYTHON}" -c \
    'import json,sys; x=json.load(open(sys.argv[1])); print(x["selected"]["experiment_git_commit"])' \
    "${selection_file}")
selected_loss=$("${PYTHON}" -c \
    'import json,sys; x=json.load(open(sys.argv[1])); print(x["selected"]["loss_convention"])' \
    "${selection_file}")
selected_m=$("${PYTHON}" -c \
    'import json,sys; x=json.load(open(sys.argv[1])); print(x["selected"]["m_slices"])' \
    "${selection_file}")

case "${selected_workers}" in
    16|24|32) ;;
    *)
        echo "Invalid selected worker count: ${selected_workers}" >&2
        exit 1
        ;;
esac
case "${selected_prefetch}" in
    2|4) ;;
    *)
        echo "Invalid selected prefetch factor: ${selected_prefetch}" >&2
        exit 1
        ;;
esac
if [[ "${selected_commit}" != "${EXPECTED_COMMIT}" ]]; then
    echo "Selected benchmark used ${selected_commit}, expected ${EXPECTED_COMMIT}" >&2
    exit 1
fi
if [[ "${selected_loss}" != "paper_per_view_convex" ]]; then
    echo "Selected benchmark used unexpected loss: ${selected_loss}" >&2
    exit 1
fi
if [[ "${selected_m}" != "512" ]]; then
    echo "Selected benchmark used M=${selected_m}, expected M=512" >&2
    exit 1
fi

echo "Selected workers=${selected_workers}, prefetch=${selected_prefetch}"

export REPO_ROOT PYTHON GIT RUN_ROOT DATA_ROOT EXPECTED_COMMIT
export RUN_TAG="${SWEEP_TAG}"
export WORKERS="${selected_workers}"
export PREFETCH_FACTOR="${selected_prefetch}"
export CPUS_PER_TASK="${selected_workers}"
export PARTITION=gengpu
export GPU_TYPE=h100
export MEMORY=96G
export TIME_LIMIT=08:00:00
export DATASET=hf-imagenet
export M_SLICES=512
export LEARNING_RATE=4e-4
export MAX_STEPS=5000
export WARMUP_STEPS=500
export SCHEDULE_STEPS=0
export CHECKPOINT_EVERY_STEPS=500
export VAL_CHECK_INTERVAL=500
export LIMIT_VAL_BATCHES=16
export WANDB_MODE=online

bash experiments/slurm/launch_reference.sh sweep
