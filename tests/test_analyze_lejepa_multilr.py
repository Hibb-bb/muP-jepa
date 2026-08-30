import csv
import json
import os
from pathlib import Path

from experiments.analyze_lejepa_multilr import (
    LOCKED_CONFIG,
    PAPER_LOSS_CONVENTION,
    build_report,
    collect_runs,
    schedule_multiplier,
)


COMMIT = "a" * 40
NEW_COMMIT = "b" * 40
FIELDS = [
    "step",
    "repr/r_eff",
    "repr/trace",
    "repr/eig_min",
    "repr/eig_max",
    "repr/mean_norm",
    "train/inv_step",
    "train/sigreg_step",
    "train/lejepa_step",
    "lr-AdamW/pg1",
    "lr-AdamW/pg2",
]


def make_config(name: str, lamb: float, lr: float, commit: str) -> dict:
    return {
        **LOCKED_CONFIG,
        "run_name": name,
        "experiment_git_commit": commit,
        "lamb": lamb,
        "learning_rate": lr,
        "max_steps": 100,
        "resolved_stop_steps": 100,
        "resolved_warmup_steps": 10,
        "resolved_schedule_steps": 1000,
        "resolved_full_steps": 1000,
        "data_root": "/test/imagenet",
        "stable_pretraining_commit": "stable-test",
        "lejepa_commit": "lejepa-test",
    }


def write_segment(
    run: Path,
    segment: str,
    config: dict,
    points: list[tuple[int, float]],
    *,
    checkpoint: bool = False,
    malformed_metric: tuple[str, int, str] | None = None,
    lr_scale: float = 1.0,
) -> Path:
    root = run / segment
    root.mkdir(parents=True)
    path = root / "metrics.csv"
    rows = []
    for step, rank in points:
        # Lightning's real CSV schema is sparse: different callbacks produce
        # separate rows at the same global step.
        rows.append({"step": step, "repr/r_eff": rank})
        rows.append(
            {
                "step": step,
                "repr/trace": 64.0,
                "repr/eig_min": 0.5,
                "repr/eig_max": 2.0,
                "repr/mean_norm": 0.25,
            }
        )
        rows.append(
            {
                "step": step,
                "train/inv_step": 0.5,
                "train/sigreg_step": 1.5,
                "train/lejepa_step": 0.6,
            }
        )
        actual_lr = (
            config["learning_rate"] * schedule_multiplier(config, step) * lr_scale
        )
        rows.append(
            {
                "step": step,
                "lr-AdamW/pg1": actual_lr / 4,
                "lr-AdamW/pg2": actual_lr,
            }
        )
    if malformed_metric:
        name, step, value = malformed_metric
        rows.append({"step": step, name: value})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if checkpoint:
        checkpoint_dir = root / "checkpoints"
        checkpoint_dir.mkdir()
        (checkpoint_dir / "final.ckpt").write_bytes(b"checkpoint")
    return path


def write_run(
    root: Path,
    name: str,
    *,
    lamb: float = 0.1,
    lr: float = 4e-4,
    commit: str = COMMIT,
    ranks: list[float] | None = None,
    loss: str = PAPER_LOSS_CONVENTION,
    lr_scale: float = 1.0,
) -> Path:
    run = root / name
    run.mkdir()
    config = make_config(name, lamb, lr, commit)
    config["loss_convention"] = loss
    (run / "config.json").write_text(json.dumps(config))
    values = ranks or [24.8, 25.0, 25.2]
    write_segment(
        run,
        "session",
        config,
        list(zip([79, 89, 99], values)),
        checkpoint=True,
        lr_scale=lr_scale,
    )
    return run


def collect(root: Path, sources=None):
    return collect_runs(
        root,
        sources=sources or [("paper-tag", COMMIT)],
        tail_points=3,
        tail_tolerance=0.05,
        active_lr_threshold=0.25,
        lr_schedule_tolerance=1e-6,
        rank_floor_fraction=1 / 3,
        trace_ratio_bounds=(0.5, 2.0),
        minimum_steps=100,
    )


def report(runs, fingerprint, lambdas, lrs):
    return build_report(
        runs,
        fingerprint_reference=fingerprint,
        tail_points=3,
        tail_tolerance=0.05,
        active_lr_threshold=0.25,
        lr_schedule_tolerance=1e-6,
        cross_lr_tolerance=0.05,
        rank_floor_fraction=1 / 3,
        trace_ratio_bounds=(0.5, 2.0),
        expected_lambdas=lambdas,
        expected_lrs=lrs,
    )


def test_valid_sparse_runs_agree_across_lr_and_fill_grid(tmp_path: Path) -> None:
    write_run(tmp_path, "paper-tag-low", lr=2.5e-4, ranks=[24.7, 24.9, 25.0])
    write_run(tmp_path, "paper-tag-high", lr=6.4e-4, ranks=[25.5, 25.7, 26.0])

    runs, fingerprint = collect(tmp_path)
    result = report(runs, fingerprint, [0.1], [2.5e-4, 6.4e-4])

    assert result["invalid_run_count"] == 0
    assert result["expected_grid"]["missing_cells"] == []
    comparison = result["cross_lr"][0]
    assert comparison["cross_lr_agrees"] is True
    assert comparison["cross_lr_admissible"] is True
    assert all(run["lr_schedule_agrees"] for run in runs)
    assert all(run["logged_lr_positive"] for run in runs)


def test_resume_merges_trajectory_and_pairs_checkpoint_to_final_segment(
    tmp_path: Path,
) -> None:
    name = "paper-tag-resume"
    run = tmp_path / name
    run.mkdir()
    config = make_config(name, 0.1, 4e-4, COMMIT)
    (run / "config.json").write_text(json.dumps(config))
    old = write_segment(run, "session-old", config, [(59, 24.0), (69, 24.4), (79, 24.8)])
    write_segment(run, "session-new", config, [(89, 25.0), (99, 25.2)], checkpoint=True)
    os.utime(old, (1, 1))

    runs, _ = collect(tmp_path)
    result = runs[0]

    assert [point["step"] for point in result["r_eff_tail"]] == [79, 89, 99]
    assert "session-new/checkpoints/final.ckpt" in result["final_checkpoint"]
    assert result["completed"] is True
    assert result["diagnostic_usable_for_cross_lr"] is True


def test_stale_checkpoint_from_old_segment_does_not_complete_resume(
    tmp_path: Path,
) -> None:
    name = "paper-tag-stale"
    run = tmp_path / name
    run.mkdir()
    config = make_config(name, 0.1, 4e-4, COMMIT)
    (run / "config.json").write_text(json.dumps(config))
    write_segment(run, "session-old", config, [(59, 24.0)], checkpoint=True)
    write_segment(run, "session-new", config, [(79, 24.8), (89, 25.0), (99, 25.2)])

    runs, _ = collect(tmp_path)

    assert runs[0]["completed"] is False
    assert "same CSV segment" in " ".join(runs[0]["errors"])


def test_malformed_rank_and_wrong_lr_are_retained_as_invalid(tmp_path: Path) -> None:
    malformed = write_run(tmp_path, "paper-tag-malformed")
    config = json.loads((malformed / "config.json").read_text())
    write_segment(
        malformed,
        "later",
        config,
        [(99, 65.0)],
        checkpoint=True,
        malformed_metric=("repr/trace", 99, "not-a-number"),
    )
    write_run(tmp_path, "paper-tag-bad-lr", lr_scale=0.5)
    write_run(tmp_path, "paper-tag-bad-rank", ranks=[64.1, 65.0, 65.5])

    runs, _ = collect(tmp_path)
    by_name = {run["run_name"]: run for run in runs}

    assert len(runs) == 3
    assert by_name["paper-tag-malformed"]["status"] == "invalid"
    text = " ".join(by_name["paper-tag-malformed"]["errors"])
    assert "malformed repr/trace" in text
    assert by_name["paper-tag-bad-lr"]["lr_schedule_agrees"] is False
    assert by_name["paper-tag-bad-lr"]["diagnostic_usable_for_cross_lr"] is False
    assert "0 < r_eff <= 64" in " ".join(
        by_name["paper-tag-bad-rank"]["errors"]
    )


def test_tag_commit_pair_loss_and_fingerprint_are_enforced(tmp_path: Path) -> None:
    write_run(tmp_path, "paper-tag-wrong-commit", commit=NEW_COMMIT)
    write_run(tmp_path, "paper-tag-old-loss", loss="stable_release")
    mismatch = write_run(tmp_path, "new-tag-config-mismatch", commit=NEW_COMMIT)
    config_path = mismatch / "config.json"
    config = json.loads(config_path.read_text())
    config["batch_size"] = 256
    config_path.write_text(json.dumps(config))

    runs, _ = collect(
        tmp_path,
        sources=[("paper-tag", COMMIT), ("new-tag", NEW_COMMIT)],
    )
    by_name = {run["run_name"]: run for run in runs}

    assert len(runs) == 3
    assert "not paired" in " ".join(by_name["paper-tag-wrong-commit"]["errors"])
    assert "non-paper loss" in " ".join(by_name["paper-tag-old-loss"]["errors"])
    assert "locked config batch_size=256" in " ".join(
        by_name["new-tag-config-mismatch"]["errors"]
    )
    assert all(run["diagnostic_usable_for_cross_lr"] is False for run in runs)


def test_expected_grid_enumerates_missing_cells(tmp_path: Path) -> None:
    write_run(tmp_path, "paper-tag-only", lamb=0.1, lr=4e-4)
    runs, fingerprint = collect(tmp_path)

    result = report(runs, fingerprint, [0.05, 0.1], [2.5e-4, 4e-4])

    assert result["expected_grid"]["missing_cells"] == [
        {"lambda": 0.05, "learning_rate": 0.00025},
        {"lambda": 0.05, "learning_rate": 0.0004},
        {"lambda": 0.1, "learning_rate": 0.00025},
    ]


def test_passed_high_lr_gate_is_not_a_scientific_replicate(
    tmp_path: Path,
) -> None:
    gate = write_run(
        tmp_path,
        "paper-tag-high-lr-gate",
        lamb=0.2,
        lr=6.4e-4,
        ranks=[28.0, 29.0, 30.0],
    )
    (gate / "gate-result.json").write_text('{"status": "pass"}\n')
    write_run(
        tmp_path,
        "paper-tag-scientific",
        lamb=0.2,
        lr=6.4e-4,
        ranks=[38.0, 39.0, 40.0],
    )

    runs, fingerprint = collect(tmp_path)
    result = report(runs, fingerprint, [0.2], [6.4e-4])

    assert [run["run_name"] for run in runs] == ["paper-tag-scientific"]
    assert result["cells"][0]["run_count"] == 1
    assert result["cells"][0]["final_r_eff_mean"] == 40.0


def test_cross_lr_span_uses_every_usable_replicate(tmp_path: Path) -> None:
    write_run(
        tmp_path,
        "paper-tag-low-replicate-a",
        lr=2.5e-4,
        ranks=[22.0, 22.0, 22.0],
    )
    write_run(
        tmp_path,
        "paper-tag-low-replicate-b",
        lr=2.5e-4,
        ranks=[40.0, 40.0, 40.0],
    )
    write_run(
        tmp_path,
        "paper-tag-high",
        lr=6.4e-4,
        ranks=[31.0, 31.0, 31.0],
    )

    runs, fingerprint = collect(tmp_path)
    result = report(runs, fingerprint, [0.1], [2.5e-4, 6.4e-4])

    comparison = result["cross_lr"][0]
    assert comparison["usable_learning_rates"] == 2
    assert comparison["per_learning_rate"][0]["mean_final_r_eff"] == 31.0
    assert comparison["cross_lr_agrees"] is False
    assert comparison["relative_rank_span"] > 0.5


def test_invalid_completed_run_does_not_contaminate_cell_means(
    tmp_path: Path,
) -> None:
    write_run(
        tmp_path,
        "paper-tag-valid",
        ranks=[25.0, 25.0, 25.0],
    )
    write_run(
        tmp_path,
        "paper-tag-invalid-lr",
        ranks=[50.0, 50.0, 50.0],
        lr_scale=0.5,
    )

    runs, fingerprint = collect(tmp_path)
    result = report(runs, fingerprint, [0.1], [4e-4])
    cell = result["cells"][0]

    assert cell["completed_count"] == 2
    assert cell["diagnostic_usable_count"] == 1
    assert cell["final_r_eff_mean"] == 25.0
