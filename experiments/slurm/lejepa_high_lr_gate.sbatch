#!/usr/bin/env bash
# Run a short high-LR LeJEPA prefix and fail the dependency gate unless its
# basic numerical and representation diagnostics are healthy.
#SBATCH --account=p32626
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --job-name=lejepa-high-lr-gate
#SBATCH --output=/projects/p32626/muP-jepa/experiments/logs/%x-%j.out

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/projects/p32626/muP-jepa}
PYTHON=${PYTHON:-/scratch/${USER}/lejepa-official-py312/bin/python}
GATE_EXPECTED_LR=${GATE_EXPECTED_LR:-}
GATE_EXPECTED_LAMBDA=${GATE_EXPECTED_LAMBDA:-}
GATE_EXPECTED_STEPS=${GATE_EXPECTED_STEPS:-}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-}

if [[ -z "${GATE_EXPECTED_LR}" || -z "${GATE_EXPECTED_LAMBDA}" || \
      -z "${GATE_EXPECTED_STEPS}" || ! "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Gate expectations and an exact 40-character EXPECTED_COMMIT are required" >&2
    exit 2
fi
[[ "${GATE_EXPECTED_LR}" == "6.4e-4" ]] || {
    echo "The initial gate LR is locked to 6.4e-4" >&2
    exit 2
}
[[ "${GATE_EXPECTED_LAMBDA}" == "0.20" ]] || {
    echo "The initial gate lambda is locked to 0.20" >&2
    exit 2
}
[[ "${GATE_EXPECTED_STEPS}" == "1000" ]] || {
    echo "The initial gate length is locked to 1000 steps" >&2
    exit 2
}

output_dir=""
args=("$@")
for ((index = 0; index < ${#args[@]}; index++)); do
    if [[ "${args[index]}" == "--output-dir" && $((index + 1)) -lt ${#args[@]} ]]; then
        output_dir=${args[index + 1]}
        break
    fi
done
if [[ -z "${output_dir}" ]]; then
    echo "The high-LR gate requires --output-dir" >&2
    exit 2
fi

# Use the exact production batch entry point so the gate and scientific jobs
# have identical source checks, environment isolation, and GPU monitoring.
bash "${REPO_ROOT}/experiments/slurm/lejepa_gpu.sbatch" "$@"

"${PYTHON}" - "${output_dir}" "${GATE_EXPECTED_LR}" \
    "${GATE_EXPECTED_LAMBDA}" "${GATE_EXPECTED_STEPS}" "${EXPECTED_COMMIT}" <<'PY'
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path


output = Path(sys.argv[1])
expected_lr = float(sys.argv[2])
expected_lambda = float(sys.argv[3])
expected_steps = int(sys.argv[4])
expected_commit = sys.argv[5]


def fail(message: str) -> None:
    raise SystemExit(f"high-LR gate failed: {message}")


config_path = output / "config.json"
if not config_path.is_file():
    fail(f"missing {config_path}")
config = json.loads(config_path.read_text())

expected_config = {
    "dataset": "hf-imagenet",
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
for key, expected in expected_config.items():
    if config.get(key) != expected:
        fail(f"config {key}={config.get(key)!r}, expected {expected!r}")
if not math.isclose(float(config.get("learning_rate", -1)), expected_lr):
    fail(f"learning_rate={config.get('learning_rate')!r}, expected {expected_lr}")
if not math.isclose(float(config.get("lamb", -1)), expected_lambda):
    fail(f"lambda={config.get('lamb')!r}, expected {expected_lambda}")
if int(config.get("resolved_stop_steps", -1)) != expected_steps:
    fail(
        f"resolved_stop_steps={config.get('resolved_stop_steps')!r}, "
        f"expected {expected_steps}"
    )
if config.get("experiment_git_commit") != expected_commit:
    fail(
        f"experiment_git_commit={config.get('experiment_git_commit')!r}, "
        f"expected {expected_commit}"
    )
if int(config.get("resolved_schedule_steps", -1)) <= expected_steps:
    fail("the cosine schedule horizon was compressed to the diagnostic stop")

metric_paths = list(output.rglob("metrics.csv"))
if not metric_paths:
    fail("no metrics.csv was written")
metrics_path = max(metric_paths, key=lambda path: path.stat().st_mtime)
with metrics_path.open(newline="") as handle:
    rows = list(csv.DictReader(handle))


def series(name: str) -> list[tuple[int, float]]:
    values: list[tuple[int, float]] = []
    for row in rows:
        raw = row.get(name)
        if raw in (None, ""):
            continue
        try:
            step = int(float(row.get("step") or 0))
            value = float(raw)
        except ValueError:
            fail(f"non-numeric {name} value {raw!r}")
        if not math.isfinite(value):
            fail(f"non-finite {name} at step {step}: {value}")
        values.append((step, value))
    return values


loss_names = (
    "train/inv_step",
    "train/sigreg_step",
    "train/lejepa_step",
    "train/linear_probe_loss_step",
)
loss_counts = {}
for name in loss_names:
    values = series(name)
    if not values or values[-1][0] < expected_steps - 1:
        fail(f"{name} did not reach step {expected_steps - 1}")
    loss_counts[name] = len(values)

diagnostic_names = (
    "repr/r_eff",
    "repr/trace",
    "repr/eig_min",
    "repr/eig_max",
)
diagnostics = {name: series(name) for name in diagnostic_names}
for name, values in diagnostics.items():
    if len(values) < 2 or values[-1][0] < expected_steps - 1:
        fail(f"{name} needs two measurements and a final step {expected_steps - 1} value")

proj_dim = float(config["proj_dim"])
final_rank = diagnostics["repr/r_eff"][-1][1]
final_trace = diagnostics["repr/trace"][-1][1]
final_eig_min = diagnostics["repr/eig_min"][-1][1]
final_eig_max = diagnostics["repr/eig_max"][-1][1]
# This gate is run at lambda=0.20, where the completed reference run is already
# above d/3. Merely requiring r_eff >= 1 would allow a numerically finite but
# representation-collapsed run to release the expensive matrix.
rank_floor = proj_dim / 3.0
if not (rank_floor <= final_rank <= proj_dim + 1e-5):
    fail(
        f"final effective rank {final_rank} is outside the non-collapsed "
        f"gate range [{rank_floor}, {proj_dim:g}]"
    )
if not (0.5 * proj_dim <= final_trace <= 2.0 * proj_dim):
    fail(f"final covariance trace {final_trace} is outside [{0.5 * proj_dim}, {2 * proj_dim}]")
if final_eig_min < -1e-5 or final_eig_max <= 0.0:
    fail(
        f"invalid final covariance extremes: eig_min={final_eig_min}, "
        f"eig_max={final_eig_max}"
    )

# Lightning logs the probe LR as lr-AdamW-1 and the model optimizer groups as
# lr-AdamW/pg*. Validate the largest model-group LR against the configured
# warmup/cosine schedule; checking config.json alone cannot detect a scheduler
# or optimizer wiring error.
lr_names = sorted(
    name for name in (rows[0].keys() if rows else ()) if name.startswith("lr-AdamW/pg")
)
if not lr_names:
    fail("no model optimizer learning-rate columns were logged")
logged_lrs = []
for name in lr_names:
    values = series(name)
    if not values or values[-1][0] < expected_steps - 1:
        fail(f"{name} did not reach step {expected_steps - 1}")
    logged_lrs.append(values[-1][1])
warmup = int(config["resolved_warmup_steps"])
horizon = int(config["resolved_schedule_steps"])
final_ratio = float(config["final_lr_ratio"])
final_step = expected_steps - 1
if final_step < warmup:
    multiplier = 0.01 + 0.99 * (final_step + 1) / warmup
else:
    progress = min(max((final_step - warmup) / max(horizon - warmup, 1), 0.0), 1.0)
    multiplier = final_ratio + (1.0 - final_ratio) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )
expected_logged_lr = expected_lr * multiplier
actual_logged_lr = max(logged_lrs)
if not math.isclose(actual_logged_lr, expected_logged_lr, rel_tol=1e-5, abs_tol=1e-10):
    fail(
        f"largest logged model LR {actual_logged_lr} does not match scheduled "
        f"base LR {expected_logged_lr}"
    )
if actual_logged_lr < 0.95 * expected_lr:
    fail(
        f"logged model LR {actual_logged_lr} is no longer active relative to "
        f"base LR {expected_lr}"
    )

final_checkpoints = sorted(output.rglob("final.ckpt"))
if not final_checkpoints:
    fail("no full-state final.ckpt was written")

report = {
    "status": "pass",
    "experiment_git_commit": config["experiment_git_commit"],
    "learning_rate": expected_lr,
    "lambda": expected_lambda,
    "expected_steps": expected_steps,
    "metrics": str(metrics_path),
    "final_checkpoint": str(final_checkpoints[-1]),
    "loss_measurements": loss_counts,
    "rank_measurements": len(diagnostics["repr/r_eff"]),
    "final_r_eff": final_rank,
    "final_trace": final_trace,
    "final_eig_min": final_eig_min,
    "final_eig_max": final_eig_max,
    "logged_model_lrs": logged_lrs,
    "expected_logged_base_lr": expected_logged_lr,
    "actual_logged_base_lr": actual_logged_lr,
}
(output / "gate-result.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, indent=2, sort_keys=True))
PY
