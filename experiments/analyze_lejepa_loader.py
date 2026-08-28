#!/usr/bin/env python
"""Summarize same-node LeJEPA DataLoader throughput benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def values(rows: list[dict[str, str]], key: str) -> list[float]:
    result = []
    for row in rows:
        raw = next(
            (value for column, value in row.items() if column.strip() == key.strip()),
            "",
        ).strip().replace(" %", "")
        if not raw or raw.lower() in {"n/a", "[n/a]"}:
            continue
        try:
            result.append(float(raw))
        except ValueError:
            continue
    return result


def latest_metrics(run_dir: Path) -> Path | None:
    candidates = list(run_dir.rglob("metrics.csv"))
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def summarize(run_dir: Path) -> dict[str, Any] | None:
    config_path = run_dir / "config.json"
    metrics_path = latest_metrics(run_dir)
    gpu_path = run_dir / "gpu-utilization.csv"
    if not config_path.is_file() or metrics_path is None:
        return None

    config = json.loads(config_path.read_text())
    throughput = values(read_rows(metrics_path), "perf/train_steps_per_second")
    gpu_utilization = (
        values(read_rows(gpu_path), " utilization.gpu [%]")
        if gpu_path.is_file()
        else []
    )
    if not throughput:
        return None

    active_gpu = [value for value in gpu_utilization if value > 0]
    logged_steps = values(read_rows(metrics_path), "step")
    expected_steps = int(config.get("resolved_stop_steps", config.get("max_steps", 0)))
    final_logged_step = int(max(logged_steps)) if logged_steps else -1
    return {
        "run_dir": str(run_dir),
        "run_name": config.get("run_name", run_dir.name),
        "workers": int(config["workers"]),
        "prefetch_factor": int(config["prefetch_factor"]),
        "m_slices": int(config["m_slices"]),
        "loss_convention": config.get("loss_convention", ""),
        "experiment_git_commit": config.get("experiment_git_commit", ""),
        "expected_steps": expected_steps,
        "final_logged_step": final_logged_step,
        "completed": final_logged_step >= expected_steps - 1,
        "throughput_samples": len(throughput),
        "median_steps_per_second": statistics.median(throughput),
        "mean_steps_per_second": statistics.fmean(throughput),
        "gpu_samples": len(gpu_utilization),
        "mean_gpu_utilization_percent": (
            statistics.fmean(gpu_utilization) if gpu_utilization else None
        ),
        "median_gpu_utilization_percent": (
            statistics.median(gpu_utilization) if gpu_utilization else None
        ),
        "active_gpu_sample_fraction": (
            len(active_gpu) / len(gpu_utilization) if gpu_utilization else None
        ),
        "mean_active_gpu_utilization_percent": (
            statistics.fmean(active_gpu) if active_gpu else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--run-name-contains", default="loaderbench")
    parser.add_argument("--throughput-tolerance", type=float, default=0.02)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    runs = []
    for run_dir in sorted(args.run_root.iterdir()):
        if not run_dir.is_dir() or args.run_name_contains not in run_dir.name:
            continue
        row = summarize(run_dir)
        if row is not None:
            runs.append(row)
    runs.sort(key=lambda row: (row["workers"], row["prefetch_factor"]))

    selected = None
    completed_runs = [row for row in runs if row["completed"]]
    if completed_runs:
        best_throughput = max(
            row["median_steps_per_second"] for row in completed_runs
        )
        near_best = [
            row
            for row in completed_runs
            if row["median_steps_per_second"]
            >= best_throughput * (1.0 - args.throughput_tolerance)
        ]
        selected = max(
            near_best,
            key=lambda row: (
                row["active_gpu_sample_fraction"] or -1.0,
                row["mean_gpu_utilization_percent"] or -1.0,
                -row["workers"],
                -row["prefetch_factor"],
            ),
        )

    result = {
        "runs": runs,
        "selected": selected,
        "selection_rule": (
            "among completed runs within "
            f"{100 * args.throughput_tolerance:.1f}% of best median throughput, "
            "maximize active-GPU sample fraction then mean GPU utilization; "
            "prefer fewer workers and lower prefetch only as final tie-breaks"
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n")
    if selected is None:
        raise SystemExit("no completed loader benchmark was available for selection")


if __name__ == "__main__":
    main()
