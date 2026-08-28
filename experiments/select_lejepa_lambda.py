#!/usr/bin/env python
"""Select lambda_ref from completed LeJEPA reference runs.

Selection follows the manuscript protocol: choose the smallest paper-lambda
whose final effective rank is in [d/3, d/2], whose final measurements agree,
whose learning rate is still active, and whose covariance trace has not
collapsed or exploded. Incomplete runs are reported but never selected.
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
    final_checkpoints = sorted(run_dir.rglob("final.ckpt"))
    final_checkpoint = str(final_checkpoints[-1]) if final_checkpoints else None
    completed = completed_steps and final_checkpoint is not None
    trace = traces[-1][1]
    tail = ranks[-equilibrium_points:]
    relative_changes = [
        abs(current[1] - previous[1]) / max(abs(current[1]), 1e-12)
        for previous, current in zip(tail, tail[1:])
    ]
    relative_change = max(relative_changes, default=float("inf"))
    in_rank_band = d / 3 <= r_eff <= d / 2
    # r_eff is scale-free. This loose guard catches near-zero and exploding
    # covariances without replacing the rank-based selection rule.
    trace_healthy = 0.5 * d <= trace <= 2.0 * d
    equilibrated = len(tail) >= equilibrium_points and relative_change <= tolerance
    lr_fraction = schedule_multiplier(config, step)
    # A decayed-to-zero LR can freeze a transient rank and mimic equilibrium.
    learning_active = lr_fraction >= 0.25
    eig_min = metric_series(rows, "repr/eig_min")
    eig_max = metric_series(rows, "repr/eig_max")
    return {
        "run_dir": str(run_dir),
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
        "trace": trace,
        "eig_min": eig_min[-1][1] if eig_min else None,
        "eig_max": eig_max[-1][1] if eig_max else None,
        "relative_rank_change": relative_change,
        "equilibrium_points": len(tail),
        "lr_fraction_at_final_rank": lr_fraction,
        "learning_active": learning_active,
        "in_rank_band": in_rank_band,
        "trace_healthy": trace_healthy,
        "equilibrated": equilibrated,
        "eligible": (
            completed
            and in_rank_band
            and trace_healthy
            and equilibrated
            and learning_active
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
            "selected the smallest equilibrated lambda in the healthy rank band"
            if eligible
            else "no eligible lambda; inspect completion, equilibration, and instability before raising M"
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
