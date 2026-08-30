import csv
import json
import sys
from pathlib import Path

import pytest

from experiments import select_lejepa_lambda


def write_run(
    root: Path,
    *,
    name: str,
    lamb: float,
    ranks: list[float],
    trace: float = 64.0,
    missing_loss: str | None = None,
    nonfinite_loss: str | None = None,
    truncate_losses: bool = False,
    logged_lr: float = 4e-4,
) -> Path:
    run_dir = root / name
    run_dir.mkdir()
    config = {
        "run_name": name,
        "loss_convention": "paper_per_view_convex",
        "experiment_git_commit": "test-commit",
        "lamb": lamb,
        "m_slices": 512,
        "proj_dim": 64,
        "learning_rate": 4e-4,
        "resolved_stop_steps": 5000,
        "resolved_warmup_steps": 500,
        "resolved_schedule_steps": 1_000_000,
        "final_lr_ratio": 1e-3,
    }
    (run_dir / "config.json").write_text(json.dumps(config))
    steps = [4000, 4500, 5000]
    assert len(ranks) == len(steps)
    loss_names = ("train/inv_step", "train/sigreg_step", "train/lejepa_step")
    fieldnames = ["step", "repr/r_eff", "repr/trace", *loss_names, "lr-AdamW/pg1"]
    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, (step, rank) in enumerate(zip(steps, ranks)):
            row: dict[str, object] = {
                "step": step,
                "repr/r_eff": rank,
                "repr/trace": trace,
                "train/inv_step": 0.5,
                "train/sigreg_step": 1.5,
                "train/lejepa_step": 0.6,
                "lr-AdamW/pg1": logged_lr,
            }
            if missing_loss is not None:
                row[missing_loss] = ""
            if nonfinite_loss is not None:
                row[nonfinite_loss] = "nan"
            if truncate_losses and index == len(steps) - 1:
                for name in loss_names:
                    row[name] = ""
            writer.writerow(row)
    (run_dir / "final.ckpt").touch()
    return run_dir


@pytest.mark.parametrize(
    ("r_eff", "expected"),
    [
        (64 / 3 - 0.01, False),
        (64 / 3, True),
        (40.0, True),
        (64.0, True),
        (64.01, False),
        (0.0, False),
    ],
)
def test_summarize_uses_one_sided_rank_floor(
    tmp_path: Path,
    r_eff: float,
    expected: bool,
) -> None:
    run_dir = write_run(
        tmp_path,
        name="candidate",
        lamb=0.1,
        ranks=[r_eff, r_eff, r_eff],
    )

    row = select_lejepa_lambda.summarize(run_dir, 0.05, 3)

    assert row is not None
    assert row["rank_floor"] == pytest.approx(64 / 3)
    assert row["rank_valid"] == (0.0 < r_eff <= 64.0)
    assert row["rank_admissible"] is expected
    assert row["in_rank_band"] is expected
    assert row["eligible"] is expected


def test_main_selects_smallest_admissible_lambda_above_d_over_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_run(
        tmp_path,
        name="below-floor",
        lamb=0.05,
        ranks=[20.0, 20.0, 20.0],
    )
    write_run(
        tmp_path,
        name="above-old-upper-edge",
        lamb=0.1,
        ranks=[40.0, 40.0, 40.0],
    )
    write_run(
        tmp_path,
        name="larger-admissible",
        lamb=0.2,
        ranks=[45.0, 45.0, 45.0],
    )
    monkeypatch.setattr(sys, "argv", ["select_lejepa_lambda.py", str(tmp_path)])

    select_lejepa_lambda.main()

    result = json.loads(capsys.readouterr().out)
    assert result["selected"]["lambda"] == pytest.approx(0.1)
    assert result["selected"]["r_eff"] > result["selected"]["d"] / 2
    assert result["diagnosis"] == (
        "selected the smallest equilibrated lambda above the healthy rank floor"
    )


@pytest.mark.parametrize(
    ("kwargs", "complete", "finite"),
    [
        ({"missing_loss": "train/sigreg_step"}, False, False),
        ({"nonfinite_loss": "train/lejepa_step"}, True, False),
        ({"truncate_losses": True}, False, False),
    ],
)
def test_incomplete_or_nonfinite_authoritative_losses_are_ineligible(
    tmp_path: Path,
    kwargs: dict[str, object],
    complete: bool,
    finite: bool,
) -> None:
    run_dir = write_run(
        tmp_path,
        name="bad-losses",
        lamb=0.1,
        ranks=[25.0, 25.0, 25.0],
        **kwargs,
    )

    row = select_lejepa_lambda.summarize(run_dir, 0.05, 3)

    assert row is not None
    assert row["losses_complete"] is complete
    assert row["losses_finite"] is finite
    assert row["eligible"] is False


def test_zero_logged_optimizer_lr_is_ineligible(tmp_path: Path) -> None:
    run_dir = write_run(
        tmp_path,
        name="zero-lr",
        lamb=0.1,
        ranks=[25.0, 25.0, 25.0],
        logged_lr=0.0,
    )

    row = select_lejepa_lambda.summarize(run_dir, 0.05, 3)

    assert row is not None
    assert row["scheduled_lr_fraction_at_final_rank"] >= 0.25
    assert row["lr_fraction_at_final_rank"] == 0.0
    assert row["learning_active"] is False
    assert row["eligible"] is False


def test_logged_optimizer_lr_must_match_schedule(tmp_path: Path) -> None:
    run_dir = write_run(
        tmp_path,
        name="wrong-lr",
        lamb=0.1,
        ranks=[25.0, 25.0, 25.0],
        logged_lr=2e-4,
    )

    row = select_lejepa_lambda.summarize(run_dir, 0.05, 3)

    assert row is not None
    assert row["lr_fraction_at_final_rank"] == pytest.approx(0.5)
    assert row["logged_lr_schedule_agrees"] is False
    assert row["learning_active"] is False
    assert row["eligible"] is False


def test_checkpoint_from_another_metrics_run_does_not_complete_run(
    tmp_path: Path,
) -> None:
    run_dir = write_run(
        tmp_path,
        name="mismatched-checkpoint",
        lamb=0.1,
        ranks=[25.0, 25.0, 25.0],
    )
    (run_dir / "final.ckpt").unlink()
    unrelated = run_dir / "older-run" / "checkpoints"
    unrelated.mkdir(parents=True)
    (unrelated / "final.ckpt").touch()

    row = select_lejepa_lambda.summarize(run_dir, 0.05, 3)

    assert row is not None
    assert row["final_checkpoint"] is None
    assert row["completed"] is False
    assert row["eligible"] is False
