"""Tests for run metrics aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark
from bilevel_sci_agent.core.llm_client import LLMCallRecord, LLMMessage
from bilevel_sci_agent.core.metrics import MetricsCollector, compute_task_baseline_score
from bilevel_sci_agent.core.schema import ExperimentResult, VerificationResult
from bilevel_sci_agent.memory.state_store import InnerLoopRecord
from bilevel_sci_agent.runners.toy_demo import run_bilevel_demo, run_inner_demo


def _record(
    tmp_path: Path,
    *,
    trial_index: int,
    score: float,
    passed: bool,
    duration: float = 0.1,
) -> InnerLoopRecord:
    proposal_id = f"proposal_{trial_index}"
    result_id = f"result_{trial_index}"
    return InnerLoopRecord(
        trial_index=trial_index,
        result=ExperimentResult(
            result_id=result_id,
            proposal_id=proposal_id,
            task_id="toy_molecule_default",
            parent_id=proposal_id,
            output_dir=tmp_path / result_id,
            metrics={"duration": duration},
            success=True,
        ),
        verification=VerificationResult(
            proposal_id=proposal_id,
            parent_id=result_id,
            task_id="toy_molecule_default",
            score=score,
            passed=passed,
        ),
    )


def test_compute_basic_metrics(tmp_path: Path) -> None:
    records = [
        _record(tmp_path, trial_index=0, score=0.4, passed=False),
        _record(tmp_path, trial_index=1, score=0.8, passed=True),
        _record(tmp_path, trial_index=2, score=0.9, passed=True),
    ]
    metrics = MetricsCollector().compute(records, baseline_score=0.4)
    assert metrics.best_score == 0.9
    assert metrics.mean_score == (0.4 + 0.8 + 0.9) / 3
    assert metrics.num_trials == 3
    assert metrics.num_success == 2
    assert metrics.num_failures == 1
    assert metrics.pass_rate == 2 / 3
    assert metrics.all_pass_rate == 0.0
    assert metrics.improvement_over_baseline == 0.5
    assert metrics.avg_runtime > 0.0
    assert metrics.harness_gain is None


def test_all_pass_rate_for_fully_passing_group(tmp_path: Path) -> None:
    records = [
        _record(tmp_path, trial_index=0, score=0.9, passed=True),
        _record(tmp_path, trial_index=1, score=0.95, passed=True),
    ]
    metrics = MetricsCollector().compute(records, trial_groups=[records])
    assert metrics.all_pass_rate == 1.0


def test_harness_gain_from_evaluations(tmp_path: Path) -> None:
    records = [_record(tmp_path, trial_index=0, score=1.0, passed=True)]
    evaluations = [
        {"best_score": 0.5, "passed": False},
        {"best_score": 0.8, "passed": True},
        {"best_score": 0.8, "passed": True},
    ]
    metrics = MetricsCollector().compute(
        records,
        harness_evaluations=evaluations,
        mode="bilevel",
    )
    assert metrics.harness_gain == 0.3
    assert metrics.harness_evaluations == 3


def test_failure_type_distribution(tmp_path: Path) -> None:
    records = [
        InnerLoopRecord(
            trial_index=0,
            result=ExperimentResult(
                result_id="r0",
                proposal_id="p0",
                task_id="t1",
                parent_id="p0",
                output_dir=tmp_path,
                error_message="Command timed out after 600s",
                success=False,
            ),
            verification=VerificationResult(
                proposal_id="p0",
                parent_id="r0",
                task_id="t1",
                score=0.0,
                passed=False,
            ),
        )
    ]
    metrics = MetricsCollector().compute(records)
    assert metrics.num_failures == 1
    assert metrics.failure_type_distribution.get("TIMEOUT") == 1


def test_cost_estimate_from_llm_calls() -> None:
    call = LLMCallRecord(
        call_id="c1",
        provider="mock",
        messages=[LLMMessage(role="user", content="hello")],
        temperature=0.2,
        max_tokens=128,
        response="world",
        metadata={"usage": {"prompt_tokens": 1000, "completion_tokens": 500}},
    )
    metrics = MetricsCollector().compute([], llm_calls=[call])
    assert metrics.cost_tokens == 1500
    assert metrics.cost_estimate == 0.003
    assert metrics.cost_estimated is False


def test_compute_task_baseline_score(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    baseline = compute_task_baseline_score(task)
    assert baseline is not None
    assert 0.0 <= baseline <= 1.0


def _minimal_project_root(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    return tmp_path


def test_compute_from_run_dir_inner(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    run_dir = run_inner_demo(
        project_root=root,
        run_id="metrics-inner",
        task_name="toy_mol_001",
        max_iters=3,
    )
    metrics = MetricsCollector().compute_from_run_dir(run_dir)
    assert metrics.num_trials >= 1
    assert metrics.best_score is not None
    assert metrics.baseline_score is not None
    assert metrics.improvement_over_baseline is not None
    assert metrics.improvement_over_baseline >= 0.0
    assert metrics.harness_gain is None


def test_compute_from_run_dir_bilevel(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    run_dir = run_bilevel_demo(
        project_root=root,
        run_id="metrics-bilevel",
        task_name="toy_mol_001",
        outer_iters=2,
        inner_iters=2,
    )
    metrics = MetricsCollector().compute_from_run_dir(run_dir)
    assert metrics.mode == "bilevel"
    assert metrics.harness_gain is not None
    assert metrics.harness_evaluations >= 2


def test_write_json(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"run_id": "x", "mode": "inner", "task": "toy_mol_001"}),
        encoding="utf-8",
    )
    (run_dir / "inner_trials.jsonl").write_text("", encoding="utf-8")
    out = MetricsCollector().write_json(run_dir)
    assert out == run_dir / "metrics.json"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "best_score" in payload
    assert "harness_gain" in payload
    assert "failure_type_distribution" in payload
