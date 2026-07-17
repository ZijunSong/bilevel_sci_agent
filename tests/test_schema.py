"""Tests for core schema models."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from bilevel_sci_agent.core.schema import (
    ExperimentProposal,
    ExperimentResult,
    HarnessConfig,
    LoopPhase,
    LoopState,
    OuterLoopProposal,
    TaskSpec,
    VerificationResult,
)


def test_task_spec_required_fields(tmp_path: Path) -> None:
    out = tmp_path / "outputs" / "runs" / "t1"
    task = TaskSpec(
        task_name="perturbation_prediction",
        domain="single_cell",
        objective="Predict IFN response",
        constraints=["max_runtime=1h"],
        input_files=[tmp_path / "data.h5ad"],
        output_dir=out,
    )
    assert task.task_id.startswith("task_")
    assert task.task_name == "perturbation_prediction"
    assert task.domain == "single_cell"
    assert task.input_files[0] == tmp_path / "data.h5ad"
    assert task.output_dir == out.resolve()


def test_experiment_proposal_links_task(tmp_path: Path) -> None:
    task = TaskSpec(
        task_id="task-001",
        task_name="demo",
        domain="bio",
        objective="test",
        output_dir=tmp_path,
    )
    proposal = ExperimentProposal(
        task_id=task.task_id,
        parent_id="outer-001",
        code_patch="--- a/foo.py\n+++ b/foo.py",
        command="python train.py",
    )
    assert proposal.proposal_id.startswith("proposal_")
    assert proposal.task_id == "task-001"
    assert proposal.parent_id == "outer-001"
    assert proposal.command == "python train.py"
    assert proposal.timestamp.tzinfo is not None


def test_experiment_result_success_and_failure(tmp_path: Path) -> None:
    ok = ExperimentResult(
        proposal_id="proposal-001",
        task_id="task-001",
        parent_id="proposal-001",
        output_dir=tmp_path / "out",
        command="python train.py",
        metrics={"mse": 0.12, "r2": 0.87},
    )
    assert ok.success is True
    assert ok.error_message is None
    assert ok.metrics["mse"] == 0.12

    fail = ExperimentResult(
        proposal_id="proposal-002",
        task_id="task-001",
        parent_id="proposal-002",
        output_dir=tmp_path / "out",
        error_message="CUDA OOM",
    )
    assert fail.success is False
    assert fail.error_message == "CUDA OOM"


def test_verification_result_score_bounds() -> None:
    vr = VerificationResult(
        proposal_id="proposal-001",
        parent_id="result-001",
        task_id="task-001",
        score=0.85,
        passed=True,
        metrics={"objective_met": True},
    )
    assert vr.passed is True
    assert vr.score == 0.85

    with pytest.raises(ValidationError):
        VerificationResult(
            proposal_id="p",
            parent_id="r",
            task_id="t",
            score=1.5,
            passed=False,
        )


def test_harness_config_paths(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        task_id="task-001",
        output_dir=tmp_path / "outputs",
        constraints=["no_network"],
        timeout_seconds=600,
    )
    assert cfg.output_dir == (tmp_path / "outputs").resolve()
    assert cfg.constraints == ["no_network"]
    assert cfg.sandbox is True


def test_loop_state_advance() -> None:
    state = LoopState(task_id="task-001", phase=LoopPhase.INIT)
    next_state = state.advance(
        phase=LoopPhase.PROPOSE,
        proposal_id="proposal-001",
    )
    assert next_state.phase == LoopPhase.PROPOSE
    assert next_state.current_proposal_id == "proposal-001"
    assert next_state.history == ["proposal-001"]
    assert next_state.loop_id == state.loop_id


def test_outer_loop_proposal_fields() -> None:
    outer = OuterLoopProposal(
        task_id="task-001",
        parent_id="loop-001",
        code_patch="patch content",
        command="pip install foo",
        target="harness",
        harness_updates={"max_retries": 5},
        constraints=["keep_gpu_budget"],
        rationale="Increase retry budget",
    )
    assert outer.proposal_id.startswith("outer_")
    assert outer.parent_id == "loop-001"
    assert outer.harness_updates["max_retries"] == 5


def test_schema_json_roundtrip(tmp_path: Path) -> None:
    task = TaskSpec(
        task_id="task-json",
        task_name="json",
        domain="test",
        objective="roundtrip",
        output_dir=tmp_path,
    )
    restored = TaskSpec.model_validate(task.model_dump(mode="json"))
    assert restored.task_id == task.task_id
    assert restored.output_dir == task.output_dir
