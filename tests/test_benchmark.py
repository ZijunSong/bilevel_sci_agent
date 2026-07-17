"""Tests for scientific benchmark abstraction."""

import json
from pathlib import Path

from bilevel_sci_agent.benchmark.toy_molecule import (
    ToyMoleculeBenchmark,
    run_baseline,
    run_best_candidate,
)
from bilevel_sci_agent.verifiers.toy_molecule_verifier import mock_qed_score
from bilevel_sci_agent.core.schema import ExperimentResult


def test_mock_qed_score_is_deterministic() -> None:
    s1 = mock_qed_score("c1ccccc1")
    s2 = mock_qed_score("c1ccccc1")
    assert s1 == s2
    assert 0.0 <= s1 <= 1.0


def test_toy_molecule_load_and_prepare(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("toy_molecule_default")

    assert task.task_id == "toy_molecule_default"
    assert task.domain == "chemistry"
    assert len(task.metadata["candidates"]) >= 3
    assert "must_select_from_candidates" in task.constraints

    workspace = benchmark.prepare_workspace(task)
    assert workspace.is_dir()
    assert (workspace / "input" / "candidates.json").is_file()
    assert (workspace / "task_manifest.json").is_file()

    input_files = benchmark.get_input_files(task)
    assert len(input_files) == 1
    assert benchmark.get_constraints(task) == task.constraints


def test_toy_molecule_baseline_command_and_run(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)

    command = benchmark.get_baseline_command(task)
    assert "run_baseline" in command

    metrics_path = run_baseline(workspace)
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "selected_smiles" in metrics
    assert "mock_qed" in metrics


def test_toy_molecule_verifier_pass_and_fail(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    verifier = benchmark.get_verifier(task)

    run_baseline(workspace)
    result = ExperimentResult(
        proposal_id="proposal-001",
        task_id=task.task_id,
        parent_id="proposal-001",
        output_dir=workspace / "results",
    )
    verification = verifier.verify(task, result)
    assert 0.0 <= verification.score <= 1.0
    assert verification.metrics["selected_smiles"] in task.metadata["candidates"]

    # Deliberately invalid selection should fail.
    bad_metrics = workspace / "results" / "metrics.json"
    bad_metrics.write_text(
        json.dumps({"selected_smiles": "INVALID", "mock_qed": 0.99}),
        encoding="utf-8",
    )
    bad_verification = verifier.verify(task, result)
    assert bad_verification.passed is False
    assert "must_select_from_candidates" in bad_verification.feedback


def test_toy_molecule_oracle_beats_baseline(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    verifier = benchmark.get_verifier(task)
    score_fn = benchmark.get_scoring_function(task)

    run_baseline(workspace)
    baseline_result = ExperimentResult(
        proposal_id="p-base",
        task_id=task.task_id,
        parent_id="p-base",
        output_dir=workspace / "results",
    )
    baseline_score = verifier.verify(task, baseline_result).score

    run_best_candidate(workspace)
    oracle_result = ExperimentResult(
        proposal_id="p-oracle",
        task_id=task.task_id,
        parent_id="p-oracle",
        output_dir=workspace / "results",
    )
    oracle_score = score_fn(task, json.loads((workspace / "results" / "metrics.json").read_text()))
    assert oracle_score >= baseline_score
