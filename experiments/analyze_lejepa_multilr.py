#!/usr/bin/env python
"""Audit corrected LeJEPA equilibrium runs across learning rates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PAPER_LOSS_CONVENTION = "paper_per_view_convex"
METRICS = (
    "repr/r_eff", "repr/trace", "repr/eig_min", "repr/eig_max",
    "repr/mean_norm", "train/inv_step", "train/sigreg_step",
    "train/lejepa_step",
)
LOSS_METRICS = ("train/inv_step", "train/sigreg_step", "train/lejepa_step")
LOCKED_CONFIG: dict[str, Any] = {
    "dataset": "hf-imagenet", "model": "vit_tiny_patch16_224",
    "parametrization": "mup", "loss_convention": PAPER_LOSS_CONVENTION,
    "m_slices": 512, "proj_dim": 64, "workers": 32,
    "prefetch_factor": 2, "pin_memory": True, "batch_size": 128,
    "eval_batch_size": 256, "global_views": 2, "local_views": 6,
    "n_points": 17, "t_max": 5.0, "drop_path_rate": 0.1,
    "mup_lr_reference": 192, "epochs": 100, "seed": 0,
    "warmup_steps": 500, "schedule_steps": 0, "weight_decay": 0.05,
    "final_lr_ratio": 0.001, "checkpoint_every_steps": 500,
    "val_check_interval": 500, "limit_val_batches": 16,
    "stats_samples": 4096, "log_every": 25, "throughput_log_every": 25,
}
FINGERPRINT_EXTRA_KEYS = (
    "data_root", "resolved_full_steps", "resolved_schedule_steps",
    "resolved_warmup_steps", "stable_pretraining_commit", "lejepa_commit",
)
DEFAULT_EXPECTED_LAMBDAS = (0.05, 0.075, 0.10, 0.15, 0.20)
DEFAULT_EXPECTED_LRS = (2.5e-4, 4e-4, 6.4e-4)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("JSON root is not an object")
    return value


def parse_source(value: str) -> tuple[str, str]:
    try:
        tag, commit = value.rsplit("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("source must be TAG=40_CHAR_COMMIT") from error
    if not tag:
        raise argparse.ArgumentTypeError("source tag cannot be empty")
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise argparse.ArgumentTypeError("source commit must be 40 lowercase hex characters")
    return tag, commit


def as_float(config: dict[str, Any], key: str) -> float:
    value = float(config[key])
    if not math.isfinite(value):
        raise ValueError(f"config {key} is non-finite: {value!r}")
    return value


def as_int(config: dict[str, Any], key: str) -> int:
    raw = config[key]
    value = int(raw)
    if isinstance(raw, float) and not raw.is_integer():
        raise ValueError(f"config {key} is not an integer: {raw!r}")
    return value


def scientific_fingerprint(config: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
    errors = []
    for key, expected in LOCKED_CONFIG.items():
        if key not in config:
            errors.append(f"locked config is missing {key}")
        elif config[key] != expected:
            errors.append(f"locked config {key}={config[key]!r}, expected {expected!r}")
    fingerprint = {
        key: config.get(key)
        for key in (*LOCKED_CONFIG.keys(), *FINGERPRINT_EXTRA_KEYS)
    }
    for key in FINGERPRINT_EXTRA_KEYS:
        if fingerprint[key] in (None, ""):
            errors.append(f"scientific fingerprint is missing {key}")
    encoded = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
    return fingerprint, errors, hashlib.sha256(encoded.encode()).hexdigest()


def schedule_multiplier(config: dict[str, Any], step: int) -> float:
    warmup = as_int(config, "resolved_warmup_steps")
    horizon = as_int(config, "resolved_schedule_steps")
    final_ratio = as_float(config, "final_lr_ratio")
    if warmup > 0 and step < warmup:
        return 0.01 + 0.99 * (step + 1) / warmup
    progress = min(max((step - warmup) / max(horizon - warmup, 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_ratio + (1.0 - final_ratio) * cosine


def segment_root(metrics_path: Path, run_dir: Path) -> Path:
    for parent in metrics_path.parents:
        if (parent / "checkpoints").is_dir():
            return parent
        if parent == run_dir:
            break
    return metrics_path.parent


def strict_number(raw: str, field: str, path: Path, row: int, errors: list[str]) -> float | None:
    try:
        return float(raw)
    except (TypeError, ValueError):
        errors.append(f"{path}: row {row} has malformed {field}={raw!r}")
        return None


def load_merged_metrics(
    run_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[str], list[str]]:
    """Merge sparse resume CSVs by step; retain source segment per point."""
    paths = sorted(
        run_dir.rglob("metrics.csv"),
        key=lambda path: (path.stat().st_mtime_ns, str(path)),
    )
    errors: list[str] = []
    warnings: list[str] = []
    merged: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    if not paths:
        return {}, ["no metrics.csv was found"], []
    for path in paths:
        try:
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                columns = reader.fieldnames or []
        except (OSError, csv.Error) as error:
            errors.append(f"cannot read {path}: {error}")
            continue
        lr_columns = [name for name in columns if name.startswith("lr-AdamW/pg")]
        for row_number, row in enumerate(rows, start=2):
            names = [name for name in (*METRICS, *lr_columns) if row.get(name) not in (None, "")]
            if not names:
                continue
            step_value = strict_number(row.get("step") or "", "step", path, row_number, errors)
            if step_value is None or not math.isfinite(step_value) or not step_value.is_integer():
                if step_value is not None:
                    errors.append(f"{path}: row {row_number} has invalid step={step_value!r}")
                continue
            step = int(step_value)
            if step < 0:
                errors.append(f"{path}: row {row_number} has negative step={step}")
                continue
            for name in names:
                value = strict_number(row[name], name, path, row_number, errors)
                if value is None:
                    continue
                point = {
                    "step": step, "value": value, "metrics_path": str(path),
                    "segment_root": str(segment_root(path, run_dir)),
                }
                previous = merged[name].get(step)
                if previous and not math.isclose(previous["value"], value, rel_tol=1e-9, abs_tol=1e-12):
                    errors.append(
                        f"conflicting {name} at step {step}: {previous['value']!r} "
                        f"in {previous['metrics_path']} vs {value!r} in {path}"
                    )
                elif previous:
                    warnings.append(f"duplicate {name} at step {step} across CSV segments")
                merged[name][step] = point
    result = {name: [points[step] for step in sorted(points)] for name, points in merged.items()}
    lr_names = sorted(name for name in result if name.startswith("lr-AdamW/pg"))
    lr_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for name in lr_names:
        for point in result[name]:
            lr_by_step[point["step"]].append(point)
    result["optimizer/base_lr"] = [
        max(points, key=lambda point: point["value"])
        for _, points in sorted(lr_by_step.items())
    ]
    return result, errors, warnings


def last(series: list[dict[str, Any]]) -> dict[str, Any] | None:
    return series[-1] if series else None


def paired_final_checkpoint(run_dir: Path, point: dict[str, Any] | None) -> str | None:
    if point is None:
        return None
    root = Path(point["segment_root"])
    checkpoints = sorted((root / "checkpoints").glob("final.ckpt"))
    if not checkpoints and root == run_dir:
        checkpoints = sorted((run_dir / "checkpoints").glob("final.ckpt"))
    return str(checkpoints[-1]) if checkpoints else None


def invalid_config_run(run_dir: Path, config: dict[str, Any], provenance: dict[str, str] | None, errors: list[str]) -> dict[str, Any]:
    return {
        "run_dir": str(run_dir), "run_name": str(config.get("run_name", run_dir.name)),
        "experiment_git_commit": str(config.get("experiment_git_commit", "")),
        "loss_convention": str(config.get("loss_convention", "")),
        "provenance": provenance, "errors": errors, "warnings": [],
        "status": "invalid", "completed": False,
        "diagnostic_usable_for_cross_lr": False,
        "admissible_for_cross_lr": False,
    }


def summarize_run(
    run_dir: Path,
    config: dict[str, Any],
    provenance: dict[str, str] | None,
    *, tail_points: int, tail_tolerance: float, active_lr_threshold: float,
    lr_schedule_tolerance: float, rank_floor_fraction: float,
    trace_ratio_bounds: tuple[float, float], minimum_steps: int,
) -> dict[str, Any]:
    fingerprint, fingerprint_errors, digest = scientific_fingerprint(config)
    try:
        lamb = as_float(config, "lamb")
        learning_rate = as_float(config, "learning_rate")
        d = as_int(config, "proj_dim")
        expected_steps = as_int(config, "resolved_stop_steps")
    except (KeyError, TypeError, ValueError) as error:
        return invalid_config_run(
            run_dir, config, provenance,
            [*fingerprint_errors, f"invalid required config: {error}"],
        )
    errors = list(fingerprint_errors)
    warnings: list[str] = []
    base = {
        "run_dir": str(run_dir), "run_name": str(config.get("run_name", run_dir.name)),
        "experiment_git_commit": str(config.get("experiment_git_commit", "")),
        "loss_convention": str(config.get("loss_convention", "")),
        "provenance": provenance, "lambda": lamb, "learning_rate": learning_rate,
        "M": int(config.get("m_slices", -1)), "d": d,
        "expected_steps": expected_steps, "scientific_fingerprint": fingerprint,
        "scientific_fingerprint_sha256": digest,
    }
    if learning_rate <= 0:
        errors.append(f"configured learning_rate must be positive, got {learning_rate}")
    if expected_steps <= 0:
        errors.append(f"resolved_stop_steps must be positive, got {expected_steps}")
    duration_sufficient = expected_steps >= minimum_steps
    if not duration_sufficient:
        errors.append(
            f"resolved_stop_steps={expected_steps} is shorter than the "
            f"scientific minimum {minimum_steps}"
        )
    series, metric_errors, metric_warnings = load_merged_metrics(run_dir)
    errors.extend(metric_errors)
    warnings.extend(metric_warnings)
    ranks = series.get("repr/r_eff", [])
    traces = series.get("repr/trace", [])
    eig_mins = series.get("repr/eig_min", [])
    eig_maxs = series.get("repr/eig_max", [])
    mean_norms = series.get("repr/mean_norm", [])
    losses = {name: series.get(name, []) for name in LOSS_METRICS}
    logged_lrs = series.get("optimizer/base_lr", [])
    rank_point = last(ranks)
    final_step = rank_point["step"] if rank_point else None
    r_eff = rank_point["value"] if rank_point else None
    if rank_point is None:
        errors.append("repr/r_eff is missing")
    rank_range_valid = bool(ranks) and all(
        math.isfinite(point["value"]) and 0.0 < point["value"] <= d
        for point in ranks
    )
    if ranks and not rank_range_valid:
        errors.append(f"repr/r_eff must satisfy 0 < r_eff <= {d} at every point")
    completed_steps = final_step is not None and expected_steps > 0 and final_step >= expected_steps - 1
    final_checkpoint = paired_final_checkpoint(run_dir, rank_point)
    completed = completed_steps and final_checkpoint is not None
    if completed_steps and final_checkpoint is None:
        errors.append("final rank is not paired with final.ckpt from the same CSV segment")
    tail = ranks[-tail_points:]
    tail_changes = [
        abs(cur["value"] - prev["value"]) / max(abs(cur["value"]), 1e-12)
        for prev, cur in zip(tail, tail[1:])
    ]
    tail_max_change = max(tail_changes, default=None)
    tail_stable = len(tail) >= tail_points and tail_max_change is not None and tail_max_change <= tail_tolerance
    final_points = {
        "trace": last(traces), "eig_min": last(eig_mins),
        "eig_max": last(eig_maxs), "mean_norm": last(mean_norms),
        "inv_loss": last(losses["train/inv_step"]),
        "sigreg_loss": last(losses["train/sigreg_step"]),
        "total_loss": last(losses["train/lejepa_step"]),
        "logged_lr": last(logged_lrs),
    }
    final_segment = rank_point["segment_root"] if rank_point else None
    final_complete = True
    for name, point in final_points.items():
        if point is None or point["step"] < expected_steps - 1:
            errors.append(f"{name} does not reach configured final step {expected_steps - 1}")
            final_complete = False
        elif point["segment_root"] != final_segment:
            errors.append(f"{name} final point is not from the completed rank segment")
            final_complete = False
    required_series = (ranks, traces, eig_mins, eig_maxs, mean_norms, *losses.values(), logged_lrs)
    all_finite = all(
        values and all(math.isfinite(point["value"]) for point in values)
        for values in required_series
    )
    if not all_finite:
        errors.append("one or more required metric streams are missing or non-finite")
    trace = final_points["trace"]["value"] if final_points["trace"] else None
    eig_min = final_points["eig_min"]["value"] if final_points["eig_min"] else None
    eig_max = final_points["eig_max"]["value"] if final_points["eig_max"] else None
    trace_to_d = trace / d if trace is not None and d > 0 else None
    eig_min_to_mean = eig_min / trace_to_d if eig_min is not None and trace_to_d and trace_to_d > 0 else None
    eig_max_to_mean = eig_max / trace_to_d if eig_max is not None and trace_to_d and trace_to_d > 0 else None
    eig_condition = eig_max / eig_min if eig_min is not None and eig_max is not None and eig_min > 0 else None
    spectrum_valid = (
        eig_min is not None and eig_max is not None and math.isfinite(eig_min)
        and math.isfinite(eig_max) and eig_min >= 0 and eig_max >= eig_min
    )
    if eig_min is not None and eig_max is not None and not spectrum_valid:
        errors.append("covariance eigenvalue extremes are invalid")
    lr_point = final_points["logged_lr"]
    logged_lr = lr_point["value"] if lr_point else None
    logged_lr_step = lr_point["step"] if lr_point else None
    reconstructed_fraction = schedule_multiplier(config, logged_lr_step) if logged_lr_step is not None else None
    reconstructed_lr = learning_rate * reconstructed_fraction if reconstructed_fraction is not None else None
    lr_relative_error = (
        abs(logged_lr - reconstructed_lr) / max(abs(reconstructed_lr), 1e-30)
        if logged_lr is not None and reconstructed_lr is not None else None
    )
    lr_schedule_errors = []
    for point in logged_lrs:
        expected = learning_rate * schedule_multiplier(config, point["step"])
        lr_schedule_errors.append(
            abs(point["value"] - expected) / max(abs(expected), 1e-30)
        )
    lr_schedule_max_error = max(lr_schedule_errors, default=None)
    logged_lr_positive = bool(logged_lrs) and all(
        math.isfinite(point["value"]) and point["value"] > 0
        for point in logged_lrs
    )
    logged_lr_fraction = logged_lr / learning_rate if logged_lr is not None and learning_rate > 0 else None
    lr_schedule_agrees = (
        lr_schedule_max_error is not None
        and lr_schedule_max_error <= lr_schedule_tolerance
    )
    lr_active = (
        logged_lr_positive and logged_lr_fraction is not None
        and logged_lr_fraction >= active_lr_threshold and lr_schedule_agrees
    )
    if logged_lrs and not logged_lr_positive:
        errors.append("every logged optimizer base LR must be finite and positive")
    if logged_lr is not None and not lr_schedule_agrees:
        errors.append(
            "logged optimizer LR disagrees with schedule; maximum relative "
            f"error={lr_schedule_max_error!r}"
        )
    rank_floor_pass = r_eff is not None and rank_range_valid and r_eff / d >= rank_floor_fraction
    trace_guard_pass = trace_to_d is not None and trace_ratio_bounds[0] <= trace_to_d <= trace_ratio_bounds[1]
    pre_fingerprint = (
        completed and final_complete and all_finite and rank_range_valid
        and spectrum_valid and tail_stable and lr_active
        and duration_sufficient
        and not metric_errors and not fingerprint_errors
    )
    return {
        **base, "metrics_paths": sorted({p["metrics_path"] for values in series.values() for p in values}),
        "errors": errors, "warnings": warnings,
        "status": "invalid" if errors else ("complete" if completed else "incomplete"),
        "final_step": final_step, "completed_steps": completed_steps,
        "duration_sufficient": duration_sufficient,
        "final_checkpoint": final_checkpoint, "completed": completed,
        "final_r_eff": r_eff, "final_r_eff_fraction": r_eff / d if r_eff is not None else None,
        "rank_range_valid": rank_range_valid,
        "r_eff_tail": [{"step": p["step"], "value": p["value"]} for p in tail],
        "tail_r_eff_mean": statistics.fmean(p["value"] for p in tail) if tail else None,
        "tail_relative_changes": tail_changes,
        "tail_max_relative_change": tail_max_change, "tail_stable": tail_stable,
        "trace": trace, "trace_to_d": trace_to_d, "eig_min": eig_min,
        "eig_max": eig_max, "eig_min_to_mean": eig_min_to_mean,
        "eig_max_to_mean": eig_max_to_mean, "eig_condition_number": eig_condition,
        "mean_norm": final_points["mean_norm"]["value"] if final_points["mean_norm"] else None,
        "final_inv_loss": final_points["inv_loss"]["value"] if final_points["inv_loss"] else None,
        "final_sigreg_loss": final_points["sigreg_loss"]["value"] if final_points["sigreg_loss"] else None,
        "final_total_loss": final_points["total_loss"]["value"] if final_points["total_loss"] else None,
        "losses_finite": all(losses[n] and all(math.isfinite(p["value"]) for p in losses[n]) for n in LOSS_METRICS),
        "final_logged_base_lr": logged_lr, "logged_lr_step": logged_lr_step,
        "logged_lr_fraction": logged_lr_fraction,
        "logged_lr_positive": logged_lr_positive, "reconstructed_lr": reconstructed_lr,
        "lr_schedule_relative_error": lr_relative_error,
        "lr_schedule_max_relative_error": lr_schedule_max_error,
        "lr_schedule_agrees": lr_schedule_agrees, "lr_active": lr_active,
        "rank_floor_pass": rank_floor_pass, "trace_guard_pass": trace_guard_pass,
        "fingerprint_matches_reference": None,
        "diagnostic_pre_fingerprint": pre_fingerprint,
        "diagnostic_usable_for_cross_lr": False,
        "admissible_for_cross_lr": False,
    }


def apply_fingerprint_reference(runs: list[dict[str, Any]]) -> str | None:
    candidates = [
        run["scientific_fingerprint_sha256"] for run in runs
        if run.get("scientific_fingerprint_sha256")
        and not any("locked config" in error for error in run.get("errors", []))
    ]
    reference = Counter(candidates).most_common(1)[0][0] if candidates else None
    for run in runs:
        matches = reference is not None and run.get("scientific_fingerprint_sha256") == reference
        run["fingerprint_matches_reference"] = matches
        if run.get("lambda") is not None and not matches:
            run.setdefault("errors", []).append("scientific fingerprint differs from reference")
            run["status"] = "invalid"
        usable = bool(run.get("diagnostic_pre_fingerprint")) and matches
        run["diagnostic_usable_for_cross_lr"] = usable
        run["admissible_for_cross_lr"] = usable and run.get("rank_floor_pass", False) and run.get("trace_guard_pass", False)
    return reference


def collect_runs(
    run_root: Path, *, sources: list[tuple[str, str]], tail_points: int,
    tail_tolerance: float, active_lr_threshold: float,
    lr_schedule_tolerance: float, rank_floor_fraction: float,
    trace_ratio_bounds: tuple[float, float], minimum_steps: int,
) -> tuple[list[dict[str, Any]], str | None]:
    runs = []
    for run_dir in sorted(run_root.iterdir()):
        config_path = run_dir / "config.json"
        if not run_dir.is_dir() or not config_path.is_file():
            continue
        try:
            config = load_json(config_path)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            if any(tag in run_dir.name for tag, _ in sources):
                runs.append(invalid_config_run(run_dir, {}, None, [f"invalid config.json: {error}"]))
            continue
        run_name = str(config.get("run_name", run_dir.name))
        tag_matches = [(tag, commit) for tag, commit in sources if tag in run_name]
        if not tag_matches:
            continue
        # The checked 1,000-step high-LR gate deliberately shares RUN_TAG with
        # the dependent 5,000-step matrix.  It is a launch-safety check, not a
        # scientific replicate, and must never enter cell means or cross-LR
        # agreement.  A passed gate writes this marker before Slurm releases
        # the matrix jobs.
        if (run_dir / "gate-result.json").is_file():
            continue
        actual_commit = str(config.get("experiment_git_commit", ""))
        exact = next(((tag, commit) for tag, commit in tag_matches if commit == actual_commit), None)
        provenance = {"tag": exact[0], "commit": exact[1]} if exact else None
        run = summarize_run(
            run_dir, config, provenance, tail_points=tail_points,
            tail_tolerance=tail_tolerance, active_lr_threshold=active_lr_threshold,
            lr_schedule_tolerance=lr_schedule_tolerance,
            rank_floor_fraction=rank_floor_fraction,
            trace_ratio_bounds=trace_ratio_bounds,
            minimum_steps=minimum_steps,
        )
        if exact is None:
            expected = sorted({commit for _, commit in tag_matches})
            run["errors"].append(
                f"tag matched but commit {actual_commit!r} is not paired; expected {expected}"
            )
            run["status"] = "invalid"
            run["diagnostic_pre_fingerprint"] = False
        if config.get("loss_convention") != PAPER_LOSS_CONVENTION:
            run["errors"].append(f"non-paper loss {config.get('loss_convention')!r} is excluded")
            run["status"] = "invalid"
            run["diagnostic_pre_fingerprint"] = False
        runs.append(run)
    reference = apply_fingerprint_reference(runs)
    runs.sort(key=lambda run: (run.get("lambda", math.inf), run.get("learning_rate", math.inf), run["run_name"]))
    return runs, reference


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def group_cells(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        if (
            run.get("loss_convention") == PAPER_LOSS_CONVENTION
            and isinstance(run.get("lambda"), float)
            and isinstance(run.get("learning_rate"), float)
        ):
            grouped[(run["lambda"], run["learning_rate"])].append(run)
    cells = []
    for (lamb, lr), cell_runs in sorted(grouped.items()):
        completed = [run for run in cell_runs if run.get("completed")]
        usable = [run for run in cell_runs if run.get("diagnostic_usable_for_cross_lr")]
        admissible = [run for run in cell_runs if run.get("admissible_for_cross_lr")]
        def mean_field(name: str) -> float | None:
            # Scientific summaries use only guarded trajectories.  Raw
            # completion counts and tail movement remain visible so a
            # transient/invalid run cannot silently contaminate a mean.
            return mean_or_none([run[name] for run in usable if run.get(name) is not None])
        cells.append({
            "lambda": lamb, "learning_rate": lr, "run_count": len(cell_runs),
            "completed_count": len(completed), "diagnostic_usable_count": len(usable),
            "admissible_count": len(admissible),
            "final_r_eff_mean": mean_field("final_r_eff"),
            "tail_r_eff_mean": mean_field("tail_r_eff_mean"),
            "tail_max_relative_change_worst": max(
                (run["tail_max_relative_change"] for run in completed if run.get("tail_max_relative_change") is not None),
                default=None,
            ),
            "trace_mean": mean_field("trace"),
            "eig_min_to_mean_worst": min(
                (run["eig_min_to_mean"] for run in usable if run.get("eig_min_to_mean") is not None), default=None,
            ),
            "eig_max_to_mean_worst": max(
                (run["eig_max_to_mean"] for run in usable if run.get("eig_max_to_mean") is not None), default=None,
            ),
            "final_inv_loss_mean": mean_field("final_inv_loss"),
            "final_sigreg_loss_mean": mean_field("final_sigreg_loss"),
            "final_total_loss_mean": mean_field("final_total_loss"),
            "final_logged_lr_mean": mean_field("final_logged_base_lr"),
            "all_usable_losses_finite": (
                all(run.get("losses_finite", False) for run in usable)
                if usable else None
            ),
            "all_usable_lr_active": (
                all(run.get("lr_active", False) for run in usable)
                if usable else None
            ),
            "commits": sorted({run.get("experiment_git_commit", "") for run in cell_runs}),
            "runs": cell_runs,
        })
    return cells


def cross_lr_agreement(cells: list[dict[str, Any]], tolerance: float) -> list[dict[str, Any]]:
    by_lambda: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        usable = [run for run in cell["runs"] if run.get("diagnostic_usable_for_cross_lr")]
        if usable:
            by_lambda[cell["lambda"]].append({
                "learning_rate": cell["learning_rate"], "replicates": len(usable),
                "mean_final_r_eff": statistics.fmean(run["final_r_eff"] for run in usable),
                "replicate_final_r_eff": [run["final_r_eff"] for run in usable],
                "all_replicates_admissible": all(run.get("admissible_for_cross_lr", False) for run in usable),
            })
    result = []
    for lamb in sorted({cell["lambda"] for cell in cells}):
        values = sorted(by_lambda.get(lamb, []), key=lambda row: row["learning_rate"])
        # Use every guarded replicate, not per-LR means.  Otherwise two widely
        # disagreeing runs at one LR can average to the rank at another LR and
        # create a false agreement result.
        ranks = [
            rank
            for row in values
            for rank in row["replicate_final_r_eff"]
        ]
        mean_rank = mean_or_none(ranks)
        span = (max(ranks) - min(ranks)) / max(abs(mean_rank), 1e-12) if len(ranks) >= 2 and mean_rank is not None else None
        agrees = span <= tolerance if span is not None else None
        all_admissible = all(row["all_replicates_admissible"] for row in values) if len(values) >= 2 else None
        result.append({
            "lambda": lamb, "usable_learning_rates": len(values),
            "per_learning_rate": values, "mean_final_r_eff_across_lr": mean_rank,
            "relative_rank_span": span, "cross_lr_agrees": agrees,
            "all_lr_admissible": all_admissible,
            "cross_lr_admissible": agrees and all_admissible if agrees is not None and all_admissible is not None else None,
        })
    return result


def grid_report(cells: list[dict[str, Any]], lambdas: list[float], lrs: list[float]) -> dict[str, Any]:
    entries, missing = [], []
    for lamb in lambdas:
        for lr in lrs:
            matches = [c for c in cells if math.isclose(c["lambda"], lamb, rel_tol=0, abs_tol=1e-12) and math.isclose(c["learning_rate"], lr, rel_tol=0, abs_tol=1e-12)]
            if not matches:
                status, count = "missing", 0
                missing.append({"lambda": lamb, "learning_rate": lr})
            else:
                cell, count = matches[0], matches[0]["run_count"]
                status = "usable" if cell["diagnostic_usable_count"] else ("complete_unusable" if cell["completed_count"] else "incomplete_or_invalid")
            entries.append({"lambda": lamb, "learning_rate": lr, "status": status, "run_count": count})
    return {"cells": entries, "missing_cells": missing}


def build_report(
    runs: list[dict[str, Any]], *, fingerprint_reference: str | None,
    tail_points: int, tail_tolerance: float, active_lr_threshold: float,
    lr_schedule_tolerance: float, cross_lr_tolerance: float,
    rank_floor_fraction: float, trace_ratio_bounds: tuple[float, float],
    expected_lambdas: list[float], expected_lrs: list[float],
) -> dict[str, Any]:
    cells = group_cells(runs)
    return {
        "definitions": {
            "tail_stable": f"{tail_points} points; adjacent relative change <= {tail_tolerance:g}",
            "lr_active": f"positive logged LR, fraction >= {active_lr_threshold:g}, schedule error <= {lr_schedule_tolerance:g}",
            "cross_lr_agrees": f"at least two usable LRs; relative rank span <= {cross_lr_tolerance:g}",
            "admissible": f"usable, r_eff/d >= {rank_floor_fraction:g}, trace/d in [{trace_ratio_bounds[0]:g}, {trace_ratio_bounds[1]:g}]",
        },
        "scientific_fingerprint_reference": fingerprint_reference,
        "run_count": len(runs),
        "invalid_run_count": sum(run.get("status") == "invalid" for run in runs),
        "runs": runs, "cells": cells,
        "expected_grid": grid_report(cells, expected_lambdas, expected_lrs),
        "cross_lr": cross_lr_agreement(cells, cross_lr_tolerance),
    }


def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{float(value):.4g}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# LeJEPA multi-LR audit", "",
        f"Matching runs: {report['run_count']}; invalid: {report['invalid_run_count']}.",
        f"Missing expected cells: {len(report['expected_grid']['missing_cells'])}.", "",
        "Guarded means use usable runs only; raw tail change uses all completed runs.", "",
        "| lambda | LR | complete | usable | admissible | r_eff | raw tail change | trace | eig min/mean | eig max/mean | logged LR |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in report["cells"]:
        values = [
            fmt(cell["lambda"]), fmt(cell["learning_rate"]),
            f"{cell['completed_count']}/{cell['run_count']}",
            str(cell["diagnostic_usable_count"]), str(cell["admissible_count"]),
            fmt(cell["final_r_eff_mean"]), fmt(cell["tail_max_relative_change_worst"]),
            fmt(cell["trace_mean"]), fmt(cell["eig_min_to_mean_worst"]),
            fmt(cell["eig_max_to_mean_worst"]), fmt(cell["final_logged_lr_mean"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend([
        "", "## Final training losses (usable runs only)", "",
        "| lambda | LR | invariance | SIGReg | combined | finite |",
        "|---:|---:|---:|---:|---:|:---:|",
    ])
    for cell in report["cells"]:
        lines.append(
            f"| {fmt(cell['lambda'])} | {fmt(cell['learning_rate'])} | "
            f"{fmt(cell['final_inv_loss_mean'])} | "
            f"{fmt(cell['final_sigreg_loss_mean'])} | "
            f"{fmt(cell['final_total_loss_mean'])} | "
            f"{fmt(cell['all_usable_losses_finite'])} |"
        )
    lines.extend(["", "## Cross-LR agreement", "", "| lambda | usable LRs | relative span | agrees | admissible |", "|---:|---:|---:|:---:|:---:|"])
    for row in report["cross_lr"]:
        lines.append(
            f"| {fmt(row['lambda'])} | {row['usable_learning_rates']} | "
            f"{fmt(row['relative_rank_span'])} | {fmt(row['cross_lr_agrees'])} | "
            f"{fmt(row['cross_lr_admissible'])} |"
        )
    invalid = [run for run in report["runs"] if run.get("status") == "invalid"]
    if invalid:
        lines.extend(["", "## Invalid matching runs", ""])
        for run in invalid:
            lines.append(f"- `{run['run_name']}`: {'; '.join(run.get('errors', []))}")
    missing = report["expected_grid"]["missing_cells"]
    if missing:
        lines.extend(["", "## Missing expected cells", ""])
        for cell in missing:
            lines.append(f"- lambda={cell['lambda']:g}, LR={cell['learning_rate']:g}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--source", action="append", type=parse_source, required=True, help="paired TAG=40_CHAR_COMMIT; repeat for old/new sweeps")
    parser.add_argument("--tail-points", type=int, default=3)
    parser.add_argument("--tail-tolerance", type=float, default=0.05)
    parser.add_argument("--active-lr-threshold", type=float, default=0.25)
    parser.add_argument("--lr-schedule-tolerance", type=float, default=1e-6)
    parser.add_argument("--cross-lr-tolerance", type=float, default=0.05)
    parser.add_argument("--rank-floor-fraction", type=float, default=1.0 / 3.0)
    parser.add_argument("--trace-ratio-min", type=float, default=0.5)
    parser.add_argument("--trace-ratio-max", type=float, default=2.0)
    parser.add_argument("--minimum-scientific-steps", type=int, default=5000)
    parser.add_argument("--expected-lambda", action="append", type=float)
    parser.add_argument("--expected-learning-rate", action="append", type=float)
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if not args.run_root.is_dir():
        parser.error(f"run root is not a directory: {args.run_root}")
    if args.tail_points < 2:
        parser.error("--tail-points must be at least 2")
    if args.trace_ratio_min > args.trace_ratio_max:
        parser.error("--trace-ratio-min cannot exceed --trace-ratio-max")
    if args.minimum_scientific_steps <= 0:
        parser.error("--minimum-scientific-steps must be positive")
    for name in ("tail_tolerance", "active_lr_threshold", "lr_schedule_tolerance", "cross_lr_tolerance", "rank_floor_fraction", "trace_ratio_min", "trace_ratio_max"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    lambdas = args.expected_lambda or list(DEFAULT_EXPECTED_LAMBDAS)
    lrs = args.expected_learning_rate or list(DEFAULT_EXPECTED_LRS)
    runs, fingerprint = collect_runs(
        args.run_root, sources=args.source, tail_points=args.tail_points,
        tail_tolerance=args.tail_tolerance,
        active_lr_threshold=args.active_lr_threshold,
        lr_schedule_tolerance=args.lr_schedule_tolerance,
        rank_floor_fraction=args.rank_floor_fraction,
        trace_ratio_bounds=(args.trace_ratio_min, args.trace_ratio_max),
        minimum_steps=args.minimum_scientific_steps,
    )
    report = build_report(
        runs, fingerprint_reference=fingerprint, tail_points=args.tail_points,
        tail_tolerance=args.tail_tolerance,
        active_lr_threshold=args.active_lr_threshold,
        lr_schedule_tolerance=args.lr_schedule_tolerance,
        cross_lr_tolerance=args.cross_lr_tolerance,
        rank_floor_fraction=args.rank_floor_fraction,
        trace_ratio_bounds=(args.trace_ratio_min, args.trace_ratio_max),
        expected_lambdas=lambdas, expected_lrs=lrs,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n" if args.format == "json" else render_markdown(report)
    print(rendered, end="")
    if args.output:
        args.output.write_text(rendered)
    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
