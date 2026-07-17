"""Tests for experiment visualization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.visualization.plot_results import (
    PLOT_FILENAMES,
    extract_cumulative_best,
    extract_failure_counts,
    extract_harness_scores,
    extract_method_points,
    extract_score_curve,
    generate_all_plots,
    load_jsonl,
    load_results_csv,
    plot_score_curve,
)


def _sample_inner_record(*, trial_index: int, score: float, passed: bool, failure_reason: str | None = None) -> dict:
    return {
        "kind": "inner",
        "trial_index": trial_index,
        "proposal": {"proposal_id": f"p{trial_index}", "task_id": "t1", "command": "echo"},
        "result": {
            "result_id": f"r{trial_index}",
            "proposal_id": f"p{trial_index}",
            "task_id": "t1",
            "parent_id": f"p{trial_index}",
            "output_dir": "/tmp/out",
            "success": passed,
            "error_message": failure_reason,
        },
        "verification": {
            "proposal_id": f"p{trial_index}",
            "parent_id": f"r{trial_index}",
            "task_id": "t1",
            "score": score,
            "passed": passed,
        },
        "failure_reason": failure_reason,
    }


def test_load_jsonl_and_results_csv(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "inner_trials.jsonl"
    jsonl_path.write_text(
        json.dumps(_sample_inner_record(trial_index=0, score=0.5, passed=False)) + "\n",
        encoding="utf-8",
    )
    assert len(load_jsonl(jsonl_path)) == 1

    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "method,task_id,model,harness_id,best_score,pass_rate,num_trials,cost,runtime\n"
        "inner_loop,t1,mock,h1,0.8,1.0,2,0.01,1.2\n",
        encoding="utf-8",
    )
    rows = load_results_csv(csv_path)
    assert rows[0]["method"] == "inner_loop"
    assert float(rows[0]["best_score"]) == 0.8


def test_extract_score_curve_and_cumulative_best() -> None:
    records = [
        _sample_inner_record(trial_index=0, score=0.4, passed=False),
        _sample_inner_record(trial_index=1, score=0.9, passed=True),
        _sample_inner_record(trial_index=2, score=0.7, passed=True),
    ]
    points = extract_score_curve(records)
    assert [point.score for point in points] == [0.4, 0.9, 0.7]
    assert extract_cumulative_best(points) == [0.4, 0.9, 0.9]


def test_extract_failure_counts_marks_success_when_no_failures() -> None:
    records = [_sample_inner_record(trial_index=0, score=1.0, passed=True)]
    counts = extract_failure_counts(records)
    assert counts.get("SUCCESS") == 1


def test_extract_failure_counts_from_failed_runtime() -> None:
    records = [
        _sample_inner_record(
            trial_index=0,
            score=0.0,
            passed=False,
            failure_reason="Command timed out after 600s",
        )
    ]
    counts = extract_failure_counts(records)
    assert counts.get("TIMEOUT", 0) >= 1


def test_extract_harness_scores_from_leaderboard(tmp_path: Path) -> None:
    outer_dir = tmp_path / "outer"
    outer_dir.mkdir()
    leaderboard = {
        "evaluations": [
            {
                "harness": {"harness_id": "h001"},
                "best_score": 0.7,
                "passed": False,
                "inner_trials": 2,
            },
            {
                "harness": {"harness_id": "h002"},
                "best_score": 0.9,
                "passed": True,
                "inner_trials": 3,
            },
        ]
    }
    (outer_dir / "leaderboard.json").write_text(json.dumps(leaderboard), encoding="utf-8")
    rows = extract_harness_scores(tmp_path, [])
    assert [row.harness_id for row in rows] == ["h001", "h002"]
    assert rows[-1].best_score == 0.9


def test_extract_method_points() -> None:
    rows = [
        {"method": "zero_shot", "best_score": "0.4", "cost": "0.0"},
        {"method": "inner_loop", "best_score": "0.9", "cost": "0.02"},
    ]
    points = extract_method_points(rows)
    assert points[1].method == "inner_loop"
    assert points[1].cost == pytest.approx(0.02)


@pytest.mark.parametrize("plot_name", list(PLOT_FILENAMES))
def test_generate_all_plots_writes_pngs(tmp_path: Path, plot_name: str) -> None:
    pytest.importorskip("matplotlib")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    records = [
        _sample_inner_record(trial_index=0, score=0.5, passed=False),
        _sample_inner_record(trial_index=1, score=0.95, passed=True),
    ]
    (run_dir / "inner_trials.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )
    (run_dir / "outer_trials.jsonl").write_text("", encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps({"best_score": 0.95, "cost_estimate": 0.001, "mode": "inner"}),
        encoding="utf-8",
    )
    comparison_csv = tmp_path / "results.csv"
    comparison_csv.write_text(
        "method,task_id,model,harness_id,best_score,pass_rate,num_trials,cost,runtime\n"
        "zero_shot,t1,mock,h1,0.4,0.0,1,0.0,0.1\n"
        "inner_loop,t1,mock,h1,0.95,1.0,2,0.001,0.2\n",
        encoding="utf-8",
    )

    outputs = generate_all_plots(
        run_dir=run_dir,
        comparison_csv=comparison_csv,
        output_dir=run_dir / "plots",
    )
    path = outputs[plot_name]
    assert path.is_file()
    assert path.stat().st_size > 0


def test_plot_score_curve_empty_input(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = plot_score_curve([], tmp_path / "score_curve.png")
    assert out.is_file()
