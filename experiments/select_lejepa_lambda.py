#!/usr/bin/env python
"""Select lambda_ref from completed LeJEPA reference runs.

Selection follows the manuscript protocol: choose the smallest paper-lambda
whose equilibrium effective rank is at least d/3, whose final measurements
agree, whose learning rate is still active, and whose covariance trace has not
collapsed or exploded, with complete finite objective-loss telemetry. The d/2
value describes the expected equilibrated healthy range but is not a rejection
threshold. Incomplete runs are reported but never selected.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def metric_series(rows: list[dict[str, Any]], name: str) -> list[tuple[int, float]]:
    values = []
    for row in rows:
        raw = row.get(name)
        if raw in (None, ""):
            continue
        values.append((int(float(row.get("step") or 0)), float(raw)))
    return values


def optimizer_lr_series(rows: list[dict[str, Any]]) -> list[tuple[int, float]]:
    """Return the largest logged LR among the muP optimizer groups."""
    if not rows:
        return []
    columns = sorted(name for name in rows[0] if name.startswith("lr-AdamW/pg"))
    by_step: dict[int, list[float]] = {}
    for name in columns:
        for step, value in metric_series(rows, name):
            by_step.setdefault(step, []).append(value)
    return [
        (step, max(values))
        for step, values in sorted(by_step.items())
        if values
    ]


def paired_final_checkpoint(metrics_path: Path) -> Path | None:
    """Find a final checkpoint produced by the same run as metrics_path."""
    candidates = (
        metrics_path.parent / "checkpoints" / "final.ckpt",
        metrics_path.parent / "final.ckpt",
    )
    return next((path for path in candidates if path.is_file()), None)


def schedule_multiplier(config: dict[str, Any], step: int) -> float:
    warmup = int(config.get("resolved_warmup_steps", 0))
    horizon = int(config.get("resolved_schedule_steps", config.get("max_steps", 0)))
    final_ratio = float(config.get("final_lr_ratio", 1e-3))
    if warmup > 0 and step < warmup:
        return 0.01 + 0.99 * (step + 1) / warmup
    progress = (step - warmup) / max(horizon - warmup, 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_ratio + (1.0 - final_ratio) * cosine


def summarize(
    run_dir: Path,
    tolerance: float,
    equilibrium_points: int,
) -> dict[str, Any] | None:
    config_path = run_dir / "config.json"
    metric_paths = list(run_dir.rglob("metrics.csv"))
    if not config_path.is_file() or not metric_paths:
        return None
    config = load_json(config_path)
    metrics_path = max(metric_paths, key=lambda path: path.stat().st_mtime)
    rows = load_csv(metrics_path)
    ranks = metric_series(rows, "repr/r_eff")
    traces = metric_series(rows, "repr/trace")
    if not ranks or not traces:
        return None
    d = int(config["proj_dim"])
    step, r_eff = ranks[-1]
    expected_steps = int(
        config.get("resolved_stop_steps", config.get("max_steps", 0))
    )
    completed_steps = expected_steps > 0 and step >= expected_steps - 1
    paired_checkpoint = paired_final_checkpoint(metrics_path)
    final_checkpoint = str(paired_checkpoint) if paired_checkpoint else None
    completed = completed_steps and final_checkpoint is not None
    trace = traces[-1][1]
    tail = ranks[-equilibrium_points:]
    relative_changes = [
        abs(current[1] - previous[1]) / max(abs(current[1]), 1e-12)
        for previous, current in zip(tail, tail[1:])
    ]
    relative_change = max(relative_changes, default=float("inf"))
    rank_floor = d / 3
    rank_valid = math.isfinite(r_eff) and 0.0 < r_eff <= d
    rank_admissible = rank_valid and r_eff >= rank_floor
    # r_eff is scale-free. This loose guard catches near-zero and exploding
    # covariances without replacing the rank-based selection rule.
    trace_healthy = math.isfinite(trace) and 0.5 * d <= trace <= 2.0 * d
    equilibrated = len(tail) >= equilibrium_points and relative_change <= tolerance
    scheduled_lr_fraction = schedule_multiplier(config, step)
    base_lr = float(config["learning_rate"])
    logged_lrs = optimizer_lr_series(rows)
    logged_lr_step, logged_lr = logged_lrs[-1] if logged_lrs else (None, None)
    logged_lr_complete = (
        logged_lr_step is not None and logged_lr_step >= expected_steps - 1
    )
    logged_lr_finite = bool(logged_lrs) and all(
        math.isfinite(value) and value >= 0.0 for _, value in logged_lrs
    )
    logged_lr_fraction = (
        logged_lr / base_lr
        if logged_lr is not None and math.isfinite(base_lr) and base_lr > 0.0
        else None
    )
    expected_logged_lr = base_lr * scheduled_lr_fraction
    logged_lr_schedule_relative_error = (
        abs(logged_lr - expected_logged_lr) / max(abs(expected_logged_lr), 1e-30)
        if logged_lr is not None and math.isfinite(expected_logged_lr)
        else None
    )
    logged_lr_schedule_agrees = (
        logged_lr_schedule_relative_error is not None
        and logged_lr_schedule_relative_error <= 1e-4
    )
    # A decayed-to-zero LR can freeze a transient rank and mimic equilibrium.
    learning_active = (
        logged_lr_complete
        and logged_lr_finite
        and logged_lr_fraction is not None
        and logged_lr_fraction >= 0.25
        and logged_lr_schedule_agrees
    )
    loss_names = ("train/inv_step", "train/sigreg_step", "train/lejepa_step")
    loss_series = {name: metric_series(rows, name) for name in loss_names}
    losses_complete = all(
        series and series[-1][0] >= expected_steps - 1
        for series in loss_series.values()
    )
    losses_finite = losses_complete and all(
        math.isfinite(value)
        for series in loss_series.values()
        for _, value in series
    )
    eig_min = metric_series(rows, "repr/eig_min")
    eig_max = metric_series(rows, "repr/eig_max")
    return {
        "run_dir": str(run_dir),
        "metrics_path": str(metrics_path),
        "run_name": str(config.get("run_name", run_dir.name)),
        "loss_convention": str(config.get("loss_convention", "")),
        "experiment_git_commit": str(config.get("experiment_git_commit", "")),
        "lambda": float(config["lamb"]),
        "M": int(config["m_slices"]),
        "d": d,
        "step": step,
        "expected_steps": expected_steps,
        "completed_steps": completed_steps,
        "final_checkpoint": final_checkpoint,
        "completed": completed,
        "r_eff": r_eff,
        "r_eff_fraction": r_eff / d,
        "rank_floor": rank_floor,
        "rank_valid": rank_valid,
        "rank_admissible": rank_admissible,
        "trace": trace,
        "eig_min": eig_min[-1][1] if eig_min else None,
        "eig_max": eig_max[-1][1] if eig_max else None,
        "relative_rank_change": relative_change,
        "equilibrium_points": len(tail),
        "scheduled_lr_fraction_at_final_rank": scheduled_lr_fraction,
        "logged_lr_step": logged_lr_step,
        "final_logged_base_lr": logged_lr,
        "lr_fraction_at_final_rank": logged_lr_fraction,
        "expected_logged_base_lr": expected_logged_lr,
        "logged_lr_schedule_relative_error": logged_lr_schedule_relative_error,
        "logged_lr_schedule_agrees": logged_lr_schedule_agrees,
        "logged_lr_complete": logged_lr_complete,
        "logged_lr_finite": logged_lr_finite,
        "learning_active": learning_active,
        "loss_steps": {
            name: series[-1][0] if series else None
            for name, series in loss_series.items()
        },
        "final_losses": {
            name: series[-1][1] if series else None
            for name, series in loss_series.items()
        },
        "losses_complete": losses_complete,
        "losses_finite": losses_finite,
        # Backwards-compatible output key. Under the current manuscript
        # protocol d/2 is nonbinding; the mathematical upper bound d remains.
        "in_rank_band": rank_admissible,
        "trace_healthy": trace_healthy,
        "equilibrated": equilibrated,
        "eligible": (
            completed
            and rank_admissible
            and trace_healthy
            and equilibrated
            and learning_active
            and losses_finite
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--equilibrium-tolerance", type=float, default=0.05)
    parser.add_argument("--equilibrium-points", type=int, default=3)
    parser.add_argument("--m-slices", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--run-name-contains", default="")
    parser.add_argument(
        "--loss-convention",
        default="paper_per_view_convex",
        help="Exclude historical runs produced by a different objective",
    )
    parser.add_argument("--experiment-commit", default="")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = [
        row
        for path in sorted(args.run_root.iterdir())
        if path.is_dir()
        for row in [
            summarize(path, args.equilibrium_tolerance, args.equilibrium_points)
        ]
        if row is not None
        and (args.m_slices is None or row["M"] == args.m_slices)
        and (
            args.learning_rate is None
            or math.isclose(
                float(load_json(path / "config.json")["learning_rate"]),
                args.learning_rate,
            )
        )
        and (
            not args.run_name_contains
            or args.run_name_contains in row["run_name"]
        )
        and (
            not args.loss_convention
            or row["loss_convention"] == args.loss_convention
        )
        and (
            not args.experiment_commit
            or row["experiment_git_commit"] == args.experiment_commit
        )
    ]
    rows.sort(key=lambda row: row["lambda"])
    eligible = [row for row in rows if row["eligible"]]
    result = {
        "runs": rows,
        "selected": eligible[0] if eligible else None,
        "diagnosis": (
            "selected the smallest equilibrated lambda above the healthy rank floor"
            if eligible
            else "no eligible lambda; inspect completion, equilibration, rank floor, trace, and instability before raising M"
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
