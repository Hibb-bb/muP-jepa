#!/usr/bin/env bash
# Launch the focused corrected-loss/M=512 multi-LR equilibrium map.
#
# New scientific cells:
#   LR 2.5e-4: lambda 0.05, 0.075, 0.10, 0.15, 0.20
#   LR 4.0e-4: lambda 0.075 only (four completed runs are verified and reused)
#   LR 6.4e-4: lambda 0.05, 0.075, 0.10, 0.15, 0.20
#
# Every scientific job is held behind a checked 1,000-step LR=6.4e-4 gate.
# Nothing is submitted when --dry-run is supplied.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
COMPUTE_REPO_ROOT=${COMPUTE_REPO_ROOT:-}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
SBATCH=${SBATCH:-/usr/bin/sbatch}
RUN_ROOT=${RUN_ROOT:-/scratch/${USER}/lejepa-official-runs}
DATA_ROOT=${DATA_ROOT:-/scratch/${USER}/imagenet-1k-hf}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}
REUSE_COMMIT=${REUSE_COMMIT:-96b55d44f4920e10a38012527a00bbf6fed97d6b}
REUSE_TAG=${REUSE_TAG:-paperloss-sweep-20260829T072304Z}
RUN_TAG=${RUN_TAG:-paperloss-multilr-$(date -u +%Y%m%dT%H%M%SZ)}
requested_max_steps=${MAX_STEPS:-5000}
requested_gate_steps=${GATE_STEPS:-1000}
MAX_STEPS=5000
GATE_STEPS=1000
WANDB_MODE=${WANDB_MODE:-online}
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: EXPECTED_COMMIT=<40-char commit> [RUN_TAG=<unique-tag>] \
       bash experiments/slurm/launch_multilr_equilibrium.sh [--dry-run]

The real launch refuses a dirty experiment/test checkout and requires HEAD to
equal EXPECTED_COMMIT. --dry-run prints the complete submission plan but does
not call sbatch; it still verifies the existing middle-LR runs. A real launch
creates or verifies a clean detached worktree under /scratch for Git-free
compute nodes, atomically reserves RUN_TAG, and records partial submissions in
RUN_ROOT/launches/RUN_TAG.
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
    echo "launch_multilr_equilibrium.sh: $*" >&2
    exit 1
}

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || \
    die "EXPECTED_COMMIT must be an exact 40-character lowercase Git commit"
[[ "${REUSE_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || \
    die "REUSE_COMMIT must be an exact 40-character lowercase Git commit"
[[ "${RUN_TAG}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || \
    die "RUN_TAG may contain only letters, digits, dot, underscore, and hyphen"
((${#RUN_TAG} <= 56)) || die "RUN_TAG must be at most 56 characters"
[[ "${requested_max_steps}" == "5000" ]] || \
    die "initial-stage MAX_STEPS is locked to 5000; use the extension launcher afterward"
[[ "${requested_gate_steps}" == "1000" ]] || \
    die "initial-stage GATE_STEPS is locked to 1000"
case "${WANDB_MODE}" in
    online|offline|disabled) ;;
    *) die "WANDB_MODE must be online, offline, or disabled" ;;
esac
[[ -x "${PYTHON}" ]] || die "Python environment not found: ${PYTHON}"
[[ -x "${SBATCH}" ]] || die "sbatch executable not found: ${SBATCH}"
[[ -d "${DATA_ROOT}" ]] || die "ImageNet cache not found: ${DATA_ROOT}"
[[ -f "${REPO_ROOT}/experiments/slurm/lejepa_gpu.sbatch" ]] || \
    die "production batch entry point is missing"
[[ -f "${REPO_ROOT}/experiments/slurm/lejepa_high_lr_gate.sbatch" ]] || \
    die "high-LR gate entry point is missing"

cd "${REPO_ROOT}"
source experiments/slurm/source_guard.sh
if [[ -z "${COMPUTE_REPO_ROOT}" ]]; then
    COMPUTE_REPO_ROOT="/scratch/${USER}/lejepa-source-worktrees/${EXPECTED_COMMIT}"
fi
[[ "${COMPUTE_REPO_ROOT}" = /* ]] || die "COMPUTE_REPO_ROOT must be absolute"

prepare_compute_worktree() {
    local parent
    parent=$(dirname "${COMPUTE_REPO_ROOT}")
    mkdir -p "${parent}"
    if [[ ! -e "${COMPUTE_REPO_ROOT}" ]]; then
        git worktree add --detach "${COMPUTE_REPO_ROOT}" "${EXPECTED_COMMIT}"
    fi
    [[ -f "${COMPUTE_REPO_ROOT}/.git" ]] || \
        die "compute source must be a linked worktree with a .git pointer: ${COMPUTE_REPO_ROOT}"
    [[ "$(git -C "${COMPUTE_REPO_ROOT}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || \
        die "compute worktree is not at ${EXPECTED_COMMIT}: ${COMPUTE_REPO_ROOT}"
    if git -C "${COMPUTE_REPO_ROOT}" symbolic-ref -q HEAD >/dev/null; then
        die "compute worktree must have a detached HEAD: ${COMPUTE_REPO_ROOT}"
    fi
    verify_source_checkout "${COMPUTE_REPO_ROOT}" "${EXPECTED_COMMIT}"
    local git_dir head_value
    git_dir=$(sed -n 's/^gitdir: //p' "${COMPUTE_REPO_ROOT}/.git")
    [[ -n "${git_dir}" && -f "${git_dir}/HEAD" ]] || \
        die "cannot resolve compute worktree metadata from ${COMPUTE_REPO_ROOT}/.git"
    head_value=$(<"${git_dir}/HEAD")
    [[ "${head_value}" == "${EXPECTED_COMMIT}" ]] || \
        die "Git-free fallback would not resolve the expected detached commit"
}

if ((DRY_RUN)); then
    command -v git >/dev/null 2>&1 || die "git is required for a login-node dry run"
    actual_commit=$(git rev-parse HEAD)
    [[ "${actual_commit}" == "${EXPECTED_COMMIT}" ]] || \
        die "EXPECTED_COMMIT=${EXPECTED_COMMIT}, but HEAD=${actual_commit}"
    if [[ -n "$(git status --porcelain -- experiments tests)" ]]; then
        echo "DRY RUN: the real launcher will refuse the current uncommitted experiment/test changes" >&2
    fi
    echo "DRY RUN: real jobs will use detached compute source ${COMPUTE_REPO_ROOT}" >&2
else
    verify_source_checkout "${REPO_ROOT}" "${EXPECTED_COMMIT}"
    prepare_compute_worktree
fi

echo "Verifying completed middle-LR runs tagged ${REUSE_TAG} at ${REUSE_COMMIT}"
"${PYTHON}" - "${RUN_ROOT}" "${REUSE_TAG}" "${REUSE_COMMIT}" "${DATA_ROOT}" <<'PY'
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path


root = Path(sys.argv[1])
reuse_tag = sys.argv[2]
reuse_commit = sys.argv[3]
data_root = sys.argv[4]
expected_lambdas = (0.05, 0.10, 0.15, 0.20)
matches: dict[float, list[tuple[Path, dict]]] = {value: [] for value in expected_lambdas}

if not root.is_dir():
    raise SystemExit(f"run root does not exist: {root}")
for run_dir in root.iterdir():
    config_path = run_dir / "config.json"
    if not run_dir.is_dir() or not config_path.is_file():
        continue
    config = json.loads(config_path.read_text())
    if reuse_tag not in str(config.get("run_name", run_dir.name)):
        continue
    if config.get("experiment_git_commit") != reuse_commit:
        continue
    if not math.isclose(float(config.get("learning_rate", -1)), 4e-4):
        continue
    for expected_lambda in expected_lambdas:
        if math.isclose(float(config.get("lamb", -1)), expected_lambda):
            matches[expected_lambda].append((run_dir, config))

expected_config = {
    "dataset": "hf-imagenet",
    "data_root": data_root,
    "model": "vit_tiny_patch16_224",
    "parametrization": "mup",
    "loss_convention": "paper_per_view_convex",
    "m_slices": 512,
    "proj_dim": 64,
    "workers": 32,
    "prefetch_factor": 2,
    "batch_size": 128,
    "eval_batch_size": 256,
    "global_views": 2,
    "local_views": 6,
    "n_points": 17,
    "t_max": 5.0,
    "drop_path_rate": 0.1,
    "mup_lr_reference": 192,
    "pin_memory": True,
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
loss_names = ("train/inv_step", "train/sigreg_step", "train/lejepa_step")

for expected_lambda in expected_lambdas:
    candidates = matches[expected_lambda]
    if len(candidates) != 1:
        raise SystemExit(
            f"expected exactly one reusable lambda={expected_lambda:g} run; "
            f"found {len(candidates)}"
        )
    run_dir, config = candidates[0]
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise SystemExit(
                f"{run_dir}: config {key}={config.get(key)!r}, expected {expected!r}"
            )
    if int(config.get("resolved_stop_steps", -1)) != 5000:
        raise SystemExit(f"{run_dir}: expected exactly 5000 resolved steps")
    metric_paths = list(run_dir.rglob("metrics.csv"))
    final_checkpoints = list(run_dir.rglob("final.ckpt"))
    if not metric_paths or not final_checkpoints:
        raise SystemExit(f"{run_dir}: missing metrics.csv or final.ckpt")
    metrics_path = max(metric_paths, key=lambda path: path.stat().st_mtime)
    with metrics_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for name in loss_names:
        values = [
            (int(float(row.get("step") or 0)), float(row[name]))
            for row in rows
            if row.get(name) not in (None, "")
        ]
        if not values or values[-1][0] < 4999:
            raise SystemExit(f"{run_dir}: {name} did not reach step 4999")
        if any(not math.isfinite(value) for _, value in values):
            raise SystemExit(f"{run_dir}: {name} contains a non-finite value")
    ranks = [
        (int(float(row.get("step") or 0)), float(row["repr/r_eff"]))
        for row in rows
        if row.get("repr/r_eff") not in (None, "")
    ]
    traces = [
        (int(float(row.get("step") or 0)), float(row["repr/trace"]))
        for row in rows
        if row.get("repr/trace") not in (None, "")
    ]
    if not ranks or not traces or ranks[-1][0] < 4999 or traces[-1][0] < 4999:
        raise SystemExit(f"{run_dir}: final rank/trace diagnostics are incomplete")
    if not math.isfinite(ranks[-1][1]) or not math.isfinite(traces[-1][1]):
        raise SystemExit(f"{run_dir}: final rank/trace is non-finite")
    print(f"reuse lambda={expected_lambda:g}: {run_dir}")
PY

lr_specs=("2.5e-4:2p5em4" "4e-4:4em4" "6.4e-4:6p4em4")
lambda_specs=("0.05:0p05" "0.075:0p075" "0.10:0p10" "0.15:0p15" "0.20:0p20")
scientific_script="${COMPUTE_REPO_ROOT}/experiments/slurm/lejepa_gpu.sbatch"
gate_script="${COMPUTE_REPO_ROOT}/experiments/slurm/lejepa_high_lr_gate.sbatch"
log_root="${REPO_ROOT}/experiments/logs"
gate_name="hf-imagenet-paper-multilr-gate-mup-M512-lr6p4em4-lambda0p20-w32-${RUN_TAG}"
gate_output="${RUN_ROOT}/${gate_name}"
new_run_count=0
planned_outputs=("${gate_output}")

for lr_spec in "${lr_specs[@]}"; do
    lr=${lr_spec%%:*}
    lr_name=${lr_spec#*:}
    for lambda_spec in "${lambda_specs[@]}"; do
        paper_lambda=${lambda_spec%%:*}
        lambda_name=${lambda_spec#*:}
        if [[ "${lr}" == "4e-4" && "${paper_lambda}" != "0.075" ]]; then
            continue
        fi
        run_name="hf-imagenet-paper-multilr-mup-M512-lr${lr_name}-lambda${lambda_name}-w32-${RUN_TAG}"
        planned_outputs+=("${RUN_ROOT}/${run_name}")
        ((new_run_count += 1))
    done
done
((new_run_count == 11)) || die "internal error: expected 11 new scientific cells, got ${new_run_count}"

for output_dir in "${planned_outputs[@]}"; do
    [[ ! -e "${output_dir}" ]] || die "refusing to reuse existing output path: ${output_dir}"
done

launch_dir="${RUN_ROOT}/launches/${RUN_TAG}"
launch_reserved=0
write_launch_status() {
    local status=$1
    local temporary="${launch_dir}/status.tmp.$$"
    printf '%s\t%s\n' "${status}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${temporary}"
    mv "${temporary}" "${launch_dir}/status.tsv"
}
record_submission() {
    local role=$1
    local run_name=$2
    local state=$3
    local job_id=$4
    local temporary="${launch_dir}/submissions/${run_name}.tmp.$$"
    printf 'role\trun_name\tstate\tjob_id\tupdated_utc\n%s\t%s\t%s\t%s\t%s\n' \
        "${role}" "${run_name}" "${state}" "${job_id}" \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${temporary}"
    mv "${temporary}" "${launch_dir}/submissions/${run_name}.tsv"
}
handle_launch_exit() {
    local status=$?
    if ((launch_reserved)) && ((status != 0)); then
        write_launch_status "PARTIAL_FAILURE(exit=${status})"
        echo "Launch stopped after a partial reservation/submission." >&2
        echo "Recovery records: ${launch_dir}" >&2
        echo "Inspect plan.tsv and submissions/*.tsv; query Slurm by exact run_name." >&2
        echo "Do not rerun this RUN_TAG. After resolving/cancelling ambiguous jobs, use a fresh tag." >&2
    fi
    return "${status}"
}
trap handle_launch_exit EXIT

if ((!DRY_RUN)); then
    mkdir -p "${log_root}" "${RUN_ROOT}"
    mkdir -p "${RUN_ROOT}/launches"
    if ! mkdir "${launch_dir}"; then
        die "RUN_TAG is already reserved; inspect ${launch_dir} and use a fresh RUN_TAG"
    fi
    launch_reserved=1
    mkdir "${launch_dir}/submissions"
    write_launch_status RESERVED
    {
        printf 'key\tvalue\n'
        printf 'run_tag\t%s\n' "${RUN_TAG}"
        printf 'expected_commit\t%s\n' "${EXPECTED_COMMIT}"
        printf 'compute_repo_root\t%s\n' "${COMPUTE_REPO_ROOT}"
        printf 'reuse_tag\t%s\n' "${REUSE_TAG}"
        printf 'reuse_commit\t%s\n' "${REUSE_COMMIT}"
        printf 'max_steps\t%s\n' "${MAX_STEPS}"
        printf 'gate_steps\t%s\n' "${GATE_STEPS}"
    } >"${launch_dir}/metadata.tsv.tmp.$$"
    mv "${launch_dir}/metadata.tsv.tmp.$$" "${launch_dir}/metadata.tsv"
    {
        printf 'role\trun_name\toutput_dir\tlearning_rate\tlambda\tsteps\tdependency\n'
        printf 'gate\t%s\t%s\t6.4e-4\t0.20\t%s\t-\n' \
            "${gate_name}" "${gate_output}" "${GATE_STEPS}"
        for lr_spec in "${lr_specs[@]}"; do
            lr=${lr_spec%%:*}
            lr_name=${lr_spec#*:}
            for lambda_spec in "${lambda_specs[@]}"; do
                paper_lambda=${lambda_spec%%:*}
                lambda_name=${lambda_spec#*:}
                if [[ "${lr}" == "4e-4" && "${paper_lambda}" != "0.075" ]]; then
                    continue
                fi
                run_name="hf-imagenet-paper-multilr-mup-M512-lr${lr_name}-lambda${lambda_name}-w32-${RUN_TAG}"
                printf 'scientific\t%s\t%s\t%s\t%s\t%s\tafterok:GATE_JOB_ID\n' \
                    "${run_name}" "${RUN_ROOT}/${run_name}" "${lr}" \
                    "${paper_lambda}" "${MAX_STEPS}"
            done
        done
    } >"${launch_dir}/plan.tsv.tmp.$$"
    mv "${launch_dir}/plan.tsv.tmp.$$" "${launch_dir}/plan.tsv"
    printf '%s\n' \
        'If status is PARTIAL_FAILURE, inspect submissions/*.tsv.' \
        'A SUBMITTING record is ambiguous. For its exact RUN_NAME, run:' \
        '  squeue -h --name RUN_NAME -o "%i %T %j"' \
        '  sacct -X --name RUN_NAME -o JobID,State,JobName' \
        'Cancel only a verified duplicate job ID. Never delete/reuse this reservation or output plan.' \
        'After resolving ambiguity, launch missing work with a fresh RUN_TAG.' \
        'For a completed but nonconverged cell, use extend_multilr_run.sh and its final.ckpt.' \
        >"${launch_dir}/RECOVERY.txt.tmp.$$"
    mv "${launch_dir}/RECOVERY.txt.tmp.$$" "${launch_dir}/RECOVERY.txt"
    for output_dir in "${planned_outputs[@]}"; do
        mkdir "${output_dir}"
        printf '%s\n' "${launch_dir}" >"${output_dir}/.lejepa-launch-reservation"
    done
    write_launch_status SUBMITTING
fi

last_job_id=""
dry_job_counter=0
submit_training() {
    local script=$1
    local dependency=$2
    local run_name=$3
    local output_dir=$4
    local learning_rate=$5
    local paper_lambda=$6
    local max_steps=$7
    local time_limit=$8
    local role=scientific
    local export_spec="ALL,EXPECTED_COMMIT=${EXPECTED_COMMIT},REPO_ROOT=${COMPUTE_REPO_ROOT},PYTHON=${PYTHON},GPU_SAMPLE_SECONDS=5"
    local -a command=(
        "${SBATCH}"
        --parsable
        --partition=gengpu
        --gres=gpu:h100:1
        --cpus-per-task=32
        --mem=96G
        --time="${time_limit}"
        --job-name="${run_name}"
        --output="${log_root}/${run_name}-%j.out"
    )
    if [[ -n "${dependency}" ]]; then
        command+=(--dependency="${dependency}")
        command+=(--kill-on-invalid-dep=yes)
    fi
    if [[ "${script}" == "${gate_script}" ]]; then
        role=gate
        export_spec+=",GATE_EXPECTED_LR=${learning_rate},GATE_EXPECTED_LAMBDA=${paper_lambda},GATE_EXPECTED_STEPS=${max_steps}"
    fi
    command+=(
        --export="${export_spec}"
        "${script}"
        --dataset hf-imagenet
        --data-root "${DATA_ROOT}"
        --output-dir "${output_dir}"
        --run-name "${run_name}"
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
        --max-steps "${max_steps}"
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
        printf '\n'
        ((dry_job_counter += 1))
        last_job_id="dryrun-${dry_job_counter}"
        return
    fi

    local submission
    record_submission "${role}" "${run_name}" SUBMITTING ""
    submission=$("${command[@]}")
    last_job_id=${submission%%;*}
    [[ "${last_job_id}" =~ ^[0-9]+$ ]] || \
        die "could not parse sbatch job id from: ${submission}"
    record_submission "${role}" "${run_name}" SUBMITTED "${last_job_id}"
    echo "submitted ${run_name}: job ${last_job_id} (${output_dir})"
}

echo "Submitting checked high-LR gate: LR=6.4e-4, lambda=0.20, steps=${GATE_STEPS}"
submit_training "${gate_script}" "" "${gate_name}" "${gate_output}" \
    6.4e-4 0.20 "${GATE_STEPS}" 01:00:00
gate_job_id=${last_job_id}

echo "Submitting ${new_run_count} scientific cells behind afterok:${gate_job_id}"
for lr_spec in "${lr_specs[@]}"; do
    lr=${lr_spec%%:*}
    lr_name=${lr_spec#*:}
    for lambda_spec in "${lambda_specs[@]}"; do
        paper_lambda=${lambda_spec%%:*}
        lambda_name=${lambda_spec#*:}
        if [[ "${lr}" == "4e-4" && "${paper_lambda}" != "0.075" ]]; then
            continue
        fi
        run_name="hf-imagenet-paper-multilr-mup-M512-lr${lr_name}-lambda${lambda_name}-w32-${RUN_TAG}"
        output_dir="${RUN_ROOT}/${run_name}"
        submit_training "${scientific_script}" "afterok:${gate_job_id}" \
            "${run_name}" "${output_dir}" "${lr}" "${paper_lambda}" \
            "${MAX_STEPS}" 08:00:00
    done
done

echo "Launch tag: ${RUN_TAG}"
echo "Gate job: ${gate_job_id}"
echo "Reused middle-LR tag: ${REUSE_TAG} (${REUSE_COMMIT})"
echo "New scientific jobs: ${new_run_count}"
if ((!DRY_RUN)); then
    write_launch_status COMPLETE
    launch_reserved=0
    echo "Launch manifest: ${launch_dir}"
fi
