"""Tests for InnerLoop."""

import json
import sys
from pathlib import Path

from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark
from bilevel_sci_agent.core.llm_client import MockLLMClient
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import ExperimentProposal, HarnessConfig, LoopPhase
from bilevel_sci_agent.loops.inner_loop import InnerLoop, InnerLoopConfig
from bilevel_sci_agent.memory.state_store import BestTrialResult, StateStore, TrialKind
from bilevel_sci_agent.verifiers.toy_molecule_verifier import ToyMoleculeVerifier


def _oracle_proposal(task, best: BestTrialResult | None, state) -> ExperimentProposal:
    del best, state
    workspace = str(task.output_dir)
    return ExperimentProposal(
        task_id=task.task_id,
        command=(
            f"{sys.executable} -c "
            "\"from bilevel_sci_agent.benchmark.toy_molecule import run_best_candidate; "
            f"run_best_candidate(r'{workspace}')\""
        ),
        rationale="oracle: pick best candidate",
    )


def _failing_proposal(task, best: BestTrialResult | None, state) -> ExperimentProposal:
    del best, state
    return ExperimentProposal(
        task_id=task.task_id,
        command="exit 1",
        rationale="intentional failure",
    )


def _setup_task(tmp_path: Path):
    runs_root = tmp_path / "runs"
    benchmark = ToyMoleculeBenchmark(runs_root=runs_root)
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    run_dir = runs_root / task.task_id
    return task, workspace, run_dir


def test_inner_loop_reaches_score_threshold(tmp_path: Path) -> None:
    task, workspace, run_dir = _setup_task(tmp_path)
    harness = HarnessConfig(task_id=task.task_id, working_dir=workspace, timeout_seconds=120)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    loop = InnerLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(log_dir=run_dir / "runtime"),
        state_store=store,
        config=InnerLoopConfig(
            max_iterations=5,
            max_consecutive_failures=3,
            score_threshold=0.5,
            resume=False,
        ),
        proposal_fn=_oracle_proposal,
    )

    final_state = loop.run(task, harness)
    assert final_state.phase == LoopPhase.DONE
    best = store.get_best_result()
    assert best is not None
    assert best.score >= 0.5
    stop = json.loads((run_dir / "state" / "inner_stop.json").read_text(encoding="utf-8"))
    assert stop["reason"] == "score_threshold"


def test_inner_loop_stops_on_max_iterations(tmp_path: Path) -> None:
    task, workspace, run_dir = _setup_task(tmp_path)
    harness = HarnessConfig(working_dir=workspace, timeout_seconds=120)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)

    call_count = {"n": 0}

    def counting_fail(task_obj, best, state):
        call_count["n"] += 1
        return _failing_proposal(task_obj, best, state)

    loop = InnerLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(workspace_root=workspace),
        state_store=store,
        config=InnerLoopConfig(
            max_iterations=2,
            max_consecutive_failures=10,
            score_threshold=None,
            resume=False,
        ),
        proposal_fn=counting_fail,
    )
    loop.run(task, harness)
    assert call_count["n"] == 2
    assert len(store.list_trials(kind=TrialKind.INNER)) == 2


def test_inner_loop_stops_on_consecutive_failures(tmp_path: Path) -> None:
    task, workspace, run_dir = _setup_task(tmp_path)
    harness = HarnessConfig(working_dir=workspace, timeout_seconds=120)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    loop = InnerLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(workspace_root=workspace),
        state_store=store,
        config=InnerLoopConfig(
            max_iterations=20,
            max_consecutive_failures=2,
            resume=False,
        ),
        proposal_fn=_failing_proposal,
    )
    loop.run(task, harness)
    stop = json.loads((run_dir / "state" / "inner_stop.json").read_text(encoding="utf-8"))
    assert stop["reason"] == "max_consecutive_failures"
    assert len(store.list_trials(kind=TrialKind.INNER)) == 2


def test_inner_loop_saves_proposals(tmp_path: Path) -> None:
    task, workspace, run_dir = _setup_task(tmp_path)
    harness = HarnessConfig(working_dir=workspace, timeout_seconds=120)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    loop = InnerLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(),
        state_store=store,
        config=InnerLoopConfig(max_iterations=1, resume=False),
        proposal_fn=_oracle_proposal,
    )
    loop.run(task, harness)
    proposal_files = list((run_dir / "state" / "proposals").glob("proposal_*.json"))
    assert proposal_files


def test_mock_llm_inner_loop_end_to_end(tmp_path: Path) -> None:
    """Mock LLM proposal must execute and verify through the full inner loop."""
    task, workspace, run_dir = _setup_task(tmp_path)
    workspace_str = str(workspace)
    response = json.dumps(
        {
            "command": (
                f"{sys.executable} -c "
                "\"from bilevel_sci_agent.benchmark.toy_molecule import run_best_candidate; "
                f"run_best_candidate(r'{workspace_str}')\""
            ),
            "code_patch": "",
            "rationale": "mock llm end-to-end",
        }
    )
    harness = HarnessConfig(working_dir=workspace, timeout_seconds=120)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    loop = InnerLoop(
        llm_client=MockLLMClient(responses=[response]),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(),
        state_store=store,
        config=InnerLoopConfig(max_iterations=1, score_threshold=0.4, resume=False),
    )
    loop.run(task, harness)
    best = store.get_best_result()
    assert best is not None
    assert best.passed is True
    assert best.score >= 0.4


def test_inner_loop_parses_llm_json_proposal(tmp_path: Path) -> None:
    task, workspace, run_dir = _setup_task(tmp_path)
    workspace_str = str(workspace)
    response = json.dumps(
        {
            "command": (
                f"{sys.executable} -c "
                "\"from bilevel_sci_agent.benchmark.toy_molecule import run_best_candidate; "
                f"run_best_candidate(r'{workspace_str}')\""
            ),
            "code_patch": "",
            "rationale": "from llm",
        }
    )
    harness = HarnessConfig(working_dir=workspace, timeout_seconds=120)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    loop = InnerLoop(
        llm_client=MockLLMClient(responses=[response]),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(),
        state_store=store,
        config=InnerLoopConfig(max_iterations=1, score_threshold=0.4, resume=False),
    )
    loop.run(task, harness)
    assert store.get_best_result() is not None


def test_inner_loop_resume(tmp_path: Path) -> None:
    task, workspace, run_dir = _setup_task(tmp_path)
    harness = HarnessConfig(working_dir=workspace, timeout_seconds=120)
    store, state = StateStore.resume_or_create(run_dir, task_id=task.task_id)

    loop1 = InnerLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(workspace_root=workspace),
        state_store=store,
        config=InnerLoopConfig(max_iterations=1, resume=False),
        proposal_fn=_failing_proposal,
    )
    loop1.run(task, harness)
    assert state.iteration <= 1

    store2, resumed = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    loop2 = InnerLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(),
        state_store=store2,
        config=InnerLoopConfig(max_iterations=3, resume=True),
        proposal_fn=_oracle_proposal,
    )
    final = loop2.run(task, harness)
    assert final.phase == LoopPhase.DONE
    assert len(store2.list_trials(kind=TrialKind.INNER)) >= 2
