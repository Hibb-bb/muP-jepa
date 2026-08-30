#!/usr/bin/env bash
# Resume one completed, commit-matched multi-LR cell into a new output directory.
# The new max step is a total optimizer step, not an additional-step count.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
COMPUTE_REPO_ROOT=${COMPUTE_REPO_ROOT:-}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
SBATCH=${SBATCH:-/usr/bin/sbatch}
RUN_ROOT=${RUN_ROOT:-/scratch/${USER}/lejepa-official-runs}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}
SOURCE_RUN_DIR=${SOURCE_RUN_DIR:-}
NEW_MAX_STEPS=${NEW_MAX_STEPS:-}
RUN_TAG=${RUN_TAG:-paperloss-extension-$(date -u +%Y%m%dT%H%M%SZ)}
WANDB_MODE=${WANDB_MODE:-online}
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: EXPECTED_COMMIT=<40-char commit> SOURCE_RUN_DIR=<absolute-run-dir> \
       NEW_MAX_STEPS=<total-step-multiple-of-500> [RUN_TAG=<unique-tag>] \
       bash experiments/slurm/extend_multilr_run.sh [--dry-run]

NEW_MAX_STEPS must exceed the completed source stop by at least three validation
intervals (1,500 steps in the locked protocol) and be at least 6500. The
launcher requires exactly one source final.ckpt, resumes full state, writes to
a fresh output directory, and atomically records the source checkpoint/job ID.
EOF
}

case "${1:-}" in
    "") ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
if (($# > 1)); then
    usage >&2
    exit 2
fi

die() {
    echo "extend_multilr_run.sh: $*" >&2
    exit 1
}

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || \
    die "EXPECTED_COMMIT must be an exact 40-character lowercase Git commit"
[[ "${SOURCE_RUN_DIR}" = /* && -d "${SOURCE_RUN_DIR}" ]] || \
    die "SOURCE_RUN_DIR must be an existing absolute directory"
[[ "${NEW_MAX_STEPS}" =~ ^[0-9]+$ ]] && \
    ((NEW_MAX_STEPS >= 6500 && NEW_MAX_STEPS % 500 == 0)) || \
    die "NEW_MAX_STEPS must be a multiple of 500 and at least 6500"
[[ "${RUN_TAG}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "invalid RUN_TAG"
((${#RUN_TAG} <= 56)) || die "RUN_TAG must be at most 56 characters"
case "${WANDB_MODE}" in
    online|offline|disabled) ;;
    *) die "WANDB_MODE must be online, offline, or disabled" ;;
esac
[[ -x "${PYTHON}" ]] || die "Python environment not found: ${PYTHON}"
[[ -x "${SBATCH}" ]] || die "sbatch executable not found: ${SBATCH}"

cd "${REPO_ROOT}"
source experiments/slurm/source_guard.sh
if [[ -z "${COMPUTE_REPO_ROOT}" ]]; then
    COMPUTE_REPO_ROOT="/scratch/${USER}/lejepa-source-worktrees/${EXPECTED_COMMIT}"
fi
[[ "${COMPUTE_REPO_ROOT}" = /* ]] || die "COMPUTE_REPO_ROOT must be absolute"

prepare_compute_worktree() {
    mkdir -p "$(dirname "${COMPUTE_REPO_ROOT}")"
    if [[ ! -e "${COMPUTE_REPO_ROOT}" ]]; then
        git worktree add --detach "${COMPUTE_REPO_ROOT}" "${EXPECTED_COMMIT}"
    fi
    [[ -f "${COMPUTE_REPO_ROOT}/.git" ]] || die "compute source is not a linked worktree"
    [[ "$(git -C "${COMPUTE_REPO_ROOT}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || \
        die "compute worktree commit mismatch"
    if git -C "${COMPUTE_REPO_ROOT}" symbolic-ref -q HEAD >/dev/null; then
        die "compute worktree must have detached HEAD"
    fi
    verify_source_checkout "${COMPUTE_REPO_ROOT}" "${EXPECTED_COMMIT}"
    local git_dir head_value
    git_dir=$(sed -n 's/^gitdir: //p' "${COMPUTE_REPO_ROOT}/.git")
    [[ -n "${git_dir}" && -f "${git_dir}/HEAD" ]] || die "invalid linked-worktree metadata"
    head_value=$(<"${git_dir}/HEAD")
    [[ "${head_value}" == "${EXPECTED_COMMIT}" ]] || \
        die "Git-free fallback would not resolve EXPECTED_COMMIT"
}

if ((DRY_RUN)); then
    actual_commit=$(git rev-parse HEAD)
    [[ "${actual_commit}" == "${EXPECTED_COMMIT}" ]] || die "HEAD does not match EXPECTED_COMMIT"
    if [[ -n "$(git status --porcelain -- experiments tests)" ]]; then
        echo "DRY RUN: the real launcher will refuse uncommitted experiment/test changes" >&2
    fi
    echo "DRY RUN: real job will use detached compute source ${COMPUTE_REPO_ROOT}" >&2
else
    verify_source_checkout "${REPO_ROOT}" "${EXPECTED_COMMIT}"
    prepare_compute_worktree
fi

source_info=$("${PYTHON}" - "${SOURCE_RUN_DIR}" "${EXPECTED_COMMIT}" "${NEW_MAX_STEPS}" <<'PY'
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

run = Path(sys.argv[1])
expected_commit = sys.argv[2]
new_stop = int(sys.argv[3])
config_path = run / "config.json"
if not config_path.is_file():
    raise SystemExit(f"missing source config: {config_path}")
config = json.loads(config_path.read_text())
expected = {
    "dataset": "hf-imagenet",
    "model": "vit_tiny_patch16_224",
    "parametrization": "mup",
    "loss_convention": "paper_per_view_convex",
    "m_slices": 512,
    "proj_dim": 64,
    "workers": 32,
    "prefetch_factor": 2,
    "pin_memory": True,
    "batch_size": 128,
    "eval_batch_size": 256,
    "global_views": 2,
    "local_views": 6,
    "n_points": 17,
    "t_max": 5.0,
    "drop_path_rate": 0.1,
    "mup_lr_reference": 192,
    "epochs": 100,
    "seed": 0,
    "warmup_steps": 500,
    "schedule_steps": 0,
    "weight_decay": 0.05,
    "final_lr_ratio": 0.001,
    "checkpoint_every_steps": 500,
    "val_check_interval": 500,
    "limit_val_batches": 16,
    "stats_samples": 4096,
    "log_every": 25,
    "throughput_log_every": 25,
}
for key, value in expected.items():
    if config.get(key) != value:
        raise SystemExit(f"source config {key}={config.get(key)!r}, expected {value!r}")
if config.get("experiment_git_commit") != expected_commit:
    raise SystemExit("source run commit does not match EXPECTED_COMMIT")
old_stop = int(config.get("resolved_stop_steps", -1))
if old_stop < 5000 or new_stop <= old_stop:
    raise SystemExit(f"new total stop {new_stop} must exceed completed source stop {old_stop}")
validation_interval = int(config["val_check_interval"])
minimum_increment = 3 * validation_interval
if new_stop - old_stop < minimum_increment:
    raise SystemExit(
        f"extension must add at least three validation intervals "
        f"({minimum_increment} steps); requested {new_stop - old_stop}"
    )
if int(config.get("resolved_schedule_steps", -1)) < new_stop:
    raise SystemExit("source cosine horizon is shorter than requested extension")
checkpoints = list(run.rglob("final.ckpt"))
if len(checkpoints) != 1:
    raise SystemExit(f"expected exactly one source final.ckpt, found {len(checkpoints)}")
if checkpoints[0].stat().st_size <= 0:
    raise SystemExit("source final.ckpt is empty")
metric_paths = list(run.rglob("metrics.csv"))
if not metric_paths:
    raise SystemExit("source run has no metrics.csv")
metrics = max(metric_paths, key=lambda path: path.stat().st_mtime)
with metrics.open(newline="") as handle:
    rows = list(csv.DictReader(handle))
ranks = [
    (int(float(row.get("step") or 0)), float(row["repr/r_eff"]))
    for row in rows
    if row.get("repr/r_eff") not in (None, "")
]
if not ranks or ranks[-1][0] < old_stop - 1 or not math.isfinite(ranks[-1][1]):
    raise SystemExit("source final effective-rank diagnostic is incomplete/non-finite")
fields = (
    str(config["run_name"]),
    str(config["data_root"]),
    str(config["learning_rate"]),
    str(config["lamb"]),
    str(old_stop),
    str(checkpoints[0].resolve()),
)
if any("\t" in field or "\n" in field for field in fields):
    raise SystemExit("source metadata contains an unsafe tab/newline")
print("\t".join(fields))
PY
)
IFS=$'\t' read -r source_name data_root learning_rate paper_lambda old_stop checkpoint <<<"${source_info}"
[[ -n "${checkpoint}" ]] || die "failed to resolve source checkpoint"

extension_name="${source_name}-extend${old_stop}to${NEW_MAX_STEPS}-${RUN_TAG}"
((${#extension_name} <= 180)) || die "extension run name is too long; use a shorter RUN_TAG"
output_dir="${RUN_ROOT}/${extension_name}"
launch_dir="${RUN_ROOT}/launches/${RUN_TAG}"
[[ ! -e "${output_dir}" ]] || die "extension output already exists: ${output_dir}"
[[ ! -e "${launch_dir}" ]] || die "RUN_TAG already reserved: ${launch_dir}"

command=(
    "${SBATCH}"
    --parsable
    --partition=gengpu
    --gres=gpu:h100:1
    --cpus-per-task=32
    --mem=96G
    --time=08:00:00
    --job-name="${extension_name}"
    --output="${REPO_ROOT}/experiments/logs/${extension_name}-%j.out"
    --export="ALL,EXPECTED_COMMIT=${EXPECTED_COMMIT},REPO_ROOT=${COMPUTE_REPO_ROOT},PYTHON=${PYTHON},GPU_SAMPLE_SECONDS=5"
    "${COMPUTE_REPO_ROOT}/experiments/slurm/lejepa_gpu.sbatch"
    --dataset hf-imagenet
    --data-root "${data_root}"
    --output-dir "${output_dir}"
    --run-name "${extension_name}"
    --resume-from "${checkpoint}"
    --model vit_tiny_patch16_224
    --parametrization mup
    --proj-dim 64
    --lamb "${paper_lambda}"
    --m-slices 512
    --n-points 17
    --t-max 5
    --global-views 2
    --local-views 6
    --epochs 100
    --max-steps "${NEW_MAX_STEPS}"
    --batch-size 128
    --eval-batch-size 256
    --workers 32
    --prefetch-factor 2
    --pin-memory
    --learning-rate "${learning_rate}"
    --weight-decay 0.05
    --warmup-steps 500
    --schedule-steps 0
    --final-lr-ratio 0.001
    --checkpoint-every-steps 500
    --stats-samples 4096
    --log-every 25
    --throughput-log-every 25
    --val-check-interval 500
    --limit-val-batches 16
    --wandb-mode "${WANDB_MODE}"
    --wandb-project LeJEPA-GOAT
)

if ((DRY_RUN)); then
    printf 'DRY RUN:'
    printf ' %q' "${command[@]}"
    printf '\nsource checkpoint: %s\nnew output: %s\n' "${checkpoint}" "${output_dir}"
    exit 0
fi

extension_reserved=0
handle_extension_exit() {
    local status=$?
    if ((extension_reserved)) && ((status != 0)); then
        printf 'PARTIAL_FAILURE(exit=%s)\t%s\n' "${status}" \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${launch_dir}/status.tsv.tmp.$$"
        mv "${launch_dir}/status.tsv.tmp.$$" "${launch_dir}/status.tsv"
        echo "Extension stopped after reservation; inspect ${launch_dir}." >&2
        echo "Do not reuse its RUN_TAG/output. Resolve any SUBMITTING job by exact run_name." >&2
    fi
    return "${status}"
}
trap handle_extension_exit EXIT

mkdir -p "${REPO_ROOT}/experiments/logs" "${RUN_ROOT}/launches"
if ! mkdir "${launch_dir}"; then
    die "RUN_TAG was concurrently reserved: ${launch_dir}"
fi
extension_reserved=1
mkdir "${launch_dir}/submissions"
printf 'RESERVED\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${launch_dir}/status.tsv"
{
    printf 'key\tvalue\n'
    printf 'run_tag\t%s\n' "${RUN_TAG}"
    printf 'expected_commit\t%s\n' "${EXPECTED_COMMIT}"
    printf 'compute_repo_root\t%s\n' "${COMPUTE_REPO_ROOT}"
    printf 'source_run_dir\t%s\n' "${SOURCE_RUN_DIR}"
    printf 'source_checkpoint\t%s\n' "${checkpoint}"
    printf 'source_stop\t%s\n' "${old_stop}"
    printf 'new_total_stop\t%s\n' "${NEW_MAX_STEPS}"
    printf 'output_dir\t%s\n' "${output_dir}"
} >"${launch_dir}/manifest.tsv.tmp.$$"
mv "${launch_dir}/manifest.tsv.tmp.$$" "${launch_dir}/manifest.tsv"
printf '%s\n' \
    'If the submission record says SUBMITTING without a job ID, use its exact RUN_NAME:' \
    '  squeue -h --name RUN_NAME -o "%i %T %j"' \
    '  sacct -X --name RUN_NAME -o JobID,State,JobName' \
    'Cancel only a verified duplicate. Never reuse this RUN_TAG/output; retry with a fresh tag.' \
    >"${launch_dir}/RECOVERY.txt"
mkdir "${output_dir}"
printf '%s\n' "${launch_dir}" >"${output_dir}/.lejepa-launch-reservation"

record="${launch_dir}/submissions/${extension_name}.tsv"
printf 'state\tjob_id\trun_name\nSUBMITTING\t\t%s\n' "${extension_name}" >"${record}.tmp.$$"
mv "${record}.tmp.$$" "${record}"
submission=$("${command[@]}")
job_id=${submission%%;*}
if [[ ! "${job_id}" =~ ^[0-9]+$ ]]; then
    printf 'state\tjob_id\trun_name\nAMBIGUOUS\t\t%s\n' "${extension_name}" >"${record}.tmp.$$"
    mv "${record}.tmp.$$" "${record}"
    die "could not parse sbatch job id from: ${submission}"
fi
printf 'state\tjob_id\trun_name\nSUBMITTED\t%s\t%s\n' "${job_id}" "${extension_name}" >"${record}.tmp.$$"
mv "${record}.tmp.$$" "${record}"
printf 'COMPLETE\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${launch_dir}/status.tsv.tmp.$$"
mv "${launch_dir}/status.tsv.tmp.$$" "${launch_dir}/status.tsv"
extension_reserved=0
echo "submitted extension ${extension_name}: job ${job_id}"
echo "manifest: ${launch_dir}"
