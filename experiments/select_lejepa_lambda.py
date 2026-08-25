#!/usr/bin/env python
"""Select lambda_ref from completed LeJEPA reference runs.

Selection follows the manuscript protocol: choose the smallest paper-lambda
whose final effective rank is in [d/3, d/2], whose last two measurements agree,
and whose covariance trace has not collapsed or exploded.
"""

from __future__ import annotations

import argparse
import csv
import json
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


def summarize(run_dir: Path, tolerance: float) -> dict[str, Any] | None:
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
    trace = traces[-1][1]
    relative_change = (
        abs(r_eff - ranks[-2][1]) / max(abs(r_eff), 1e-12)
        if len(ranks) >= 2
        else float("inf")
    )
    in_rank_band = d / 3 <= r_eff <= d / 2
    # r_eff is scale-free. This loose guard catches near-zero and exploding
    # covariances without replacing the rank-based selection rule.
    trace_healthy = 0.5 * d <= trace <= 2.0 * d
    equilibrated = relative_change <= tolerance
    return {
        "run_dir": str(run_dir),
        "lambda": float(config["lamb"]),
        "M": int(config["m_slices"]),
        "d": d,
        "step": step,
        "r_eff": r_eff,
        "r_eff_fraction": r_eff / d,
        "trace": trace,
        "relative_rank_change": relative_change,
        "in_rank_band": in_rank_band,
        "trace_healthy": trace_healthy,
        "equilibrated": equilibrated,
        "eligible": in_rank_band and trace_healthy and equilibrated,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--equilibrium-tolerance", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = [
        row
        for path in sorted(args.run_root.iterdir())
        if path.is_dir()
        for row in [summarize(path, args.equilibrium_tolerance)]
        if row is not None
    ]
    rows.sort(key=lambda row: row["lambda"])
    eligible = [row for row in rows if row["eligible"]]
    result = {
        "runs": rows,
        "selected": eligible[0] if eligible else None,
        "diagnosis": (
            "selected the smallest equilibrated lambda in the healthy rank band"
            if eligible
            else "no eligible lambda; inspect equilibration and instability before raising M"
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
