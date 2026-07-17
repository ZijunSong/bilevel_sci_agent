"""Tests for StateStore JSONL persistence."""

import json
from pathlib import Path

from bilevel_sci_agent.core.schema import (
    ExperimentProposal,
    ExperimentResult,
    LoopPhase,
    LoopState,
    OuterLoopProposal,
    VerificationResult,
)
from bilevel_sci_agent.memory.state_store import StateStore, TrialKind


def _make_result(
    tmp_path: Path,
    *,
    result_id: str,
    proposal_id: str,
    error: str | None = None,
    metrics: dict | None = None,
) -> ExperimentResult:
    return ExperimentResult(
        result_id=result_id,
        proposal_id=proposal_id,
        task_id="task-001",
        parent_id=proposal_id,
        output_dir=tmp_path / result_id,
        metrics=metrics or {},
        error_message=error,
    )


def test_append_inner_result_writes_jsonl(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    proposal = ExperimentProposal(task_id="task-001", command="python train.py")
    result = _make_result(tmp_path, result_id="result-001", proposal_id=proposal.proposal_id)
    verification = VerificationResult(
        proposal_id=proposal.proposal_id,
        parent_id=result.result_id,
        task_id="task-001",
        score=0.7,
        passed=True,
    )
    state = LoopState(task_id="task-001", phase=LoopPhase.VERIFY)

    record = store.append_inner_result(
        result,
        proposal=proposal,
        verification=verification,
        loop_state=state,
    )

    assert record.trial_index == 0
    assert record.failure_reason is None
    assert store.inner_path.is_file()
    lines = store.inner_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["kind"] == "inner"
    assert payload["result"]["result_id"] == "result-001"


def test_append_outer_result_writes_jsonl(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    outer = OuterLoopProposal(task_id="task-001", rationale="increase retries")
    state = LoopState(task_id="task-001", phase=LoopPhase.OUTER, iteration=1)

    record = store.append_outer_result(outer, loop_state=state, failure_reason="patch conflict")

    assert record.trial_index == 0
    assert record.failure_reason == "patch conflict"
    assert store.outer_path.is_file()


def test_load_latest_state_from_checkpoint(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    state = LoopState(task_id="task-001", phase=LoopPhase.EXECUTE, iteration=2)
    store.append_outer_result(
        OuterLoopProposal(task_id="task-001"),
        loop_state=state,
    )

    loaded = store.load_latest_state()
    assert loaded is not None
    assert loaded.task_id == "task-001"
    assert loaded.phase == LoopPhase.EXECUTE
    assert loaded.iteration == 2


def test_resume_or_create_fresh_and_existing(tmp_path: Path) -> None:
    store1, state1 = StateStore.resume_or_create(tmp_path, task_id="task-001")
    assert state1.phase == LoopPhase.INIT
    assert state1.task_id == "task-001"

    updated = state1.advance(phase=LoopPhase.PROPOSE, proposal_id="proposal-001")
    store1.append_inner_result(
        _make_result(tmp_path, result_id="r1", proposal_id="proposal-001"),
        loop_state=updated,
    )

    store2, state2 = StateStore.resume_or_create(tmp_path, task_id="task-001")
    assert state2.phase == LoopPhase.PROPOSE
    assert state2.current_proposal_id == "proposal-001"


def test_resume_continues_trial_index(tmp_path: Path) -> None:
    """Resumed store must append new trials without resetting trial_index."""
    store1, _ = StateStore.resume_or_create(tmp_path, task_id="task-001")
    store1.append_inner_result(_make_result(tmp_path, result_id="r0", proposal_id="p0"))
    store1.append_inner_result(_make_result(tmp_path, result_id="r1", proposal_id="p1"))

    store2, resumed = StateStore.resume_or_create(tmp_path, task_id="task-001")
    assert resumed is not None
    record = store2.append_inner_result(_make_result(tmp_path, result_id="r2", proposal_id="p2"))
    assert record.trial_index == 2
    assert len(store2.list_trials()) == 3


def test_get_best_result_by_verification_score(tmp_path: Path) -> None:
    store = StateStore(tmp_path)

    for idx, score in enumerate([0.4, 0.9, 0.6]):
        pid = f"proposal-{idx}"
        rid = f"result-{idx}"
        result = _make_result(tmp_path, result_id=rid, proposal_id=pid)
        verification = VerificationResult(
            proposal_id=pid,
            parent_id=rid,
            task_id="task-001",
            score=score,
            passed=score >= 0.5,
        )
        store.append_inner_result(result, verification=verification)

    best = store.get_best_result()
    assert best is not None
    assert best.score == 0.9
    assert best.result.result_id == "result-1"

    best_passed = store.get_best_result(require_passed=True)
    assert best_passed is not None
    assert best_passed.passed is True
    assert best_passed.score == 0.9


def test_get_best_result_records_failure_reason(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    proposal = ExperimentProposal(task_id="task-001")
    result = _make_result(
        tmp_path,
        result_id="result-fail",
        proposal_id=proposal.proposal_id,
        error="CUDA OOM",
    )
    record = store.append_inner_result(result, proposal=proposal)
    assert record.failure_reason == "CUDA OOM"
    assert store.get_best_result() is None


def test_list_trials_and_export_trace(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    store.append_inner_result(_make_result(tmp_path, result_id="r1", proposal_id="p1"))
    store.append_outer_result(OuterLoopProposal(task_id="task-001"))

    all_trials = store.list_trials()
    assert len(all_trials) == 2
    assert len(store.list_trials(kind=TrialKind.INNER)) == 1
    assert len(store.list_trials(kind=TrialKind.OUTER)) == 1

    export_path = tmp_path / "trace.json"
    trace = store.export_trace(export_path)
    assert trace.best_result is not None
    assert trace.best_result.result.result_id == "r1"
    assert len(trace.inner_trials) == 1
    assert len(trace.outer_trials) == 1
    assert export_path.is_file()
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported["run_dir"].endswith(str(tmp_path.name)) or tmp_path.name in exported["run_dir"]
