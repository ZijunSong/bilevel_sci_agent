"""Tests for OuterLoop."""

import json
import sys
from pathlib import Path

import pytest

from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import ExperimentProposal, HarnessConfig, OuterLoopProposal
from bilevel_sci_agent.loops.inner_loop import InnerLoopConfig
from bilevel_sci_agent.loops.outer_loop import OuterLoop, OuterLoopConfig
from bilevel_sci_agent.memory.state_store import BestTrialResult, StateStore
from bilevel_sci_agent.verifiers.toy_molecule_verifier import ToyMoleculeVerifier


def _oracle_inner(task, best: BestTrialResult | None, state):
    del best, state
    workspace = str(task.output_dir)
    return ExperimentProposal(
        task_id=task.task_id,
        command=(
            f"{sys.executable} -c "
            "\"from bilevel_sci_agent.benchmark.toy_molecule import run_best_candidate; "
            f"run_best_candidate(r'{workspace}')\""
        ),
        rationale="oracle inner",
    )


def _setup(tmp_path: Path):
    runs_root = tmp_path / "runs"
    benchmark = ToyMoleculeBenchmark(runs_root=runs_root)
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    harness = HarnessConfig(
        task_id=task.task_id,
        working_dir=workspace,
        output_dir=runs_root / task.task_id,
        timeout_seconds=120,
    )
    outer_store = StateStore(runs_root / task.task_id / "outer_meta")
    return task, workspace, harness, outer_store


def test_outer_loop_generates_new_harness_config(tmp_path: Path) -> None:
    """Outer loop must version harness configs in the registry."""
    task, workspace, harness, outer_store = _setup(tmp_path)

    def outer_boost(task_obj, current_harness, failure_patterns, evaluations):
        del task_obj, failure_patterns, evaluations
        return OuterLoopProposal(
            task_id=task.task_id,
            parent_id=current_harness.harness_id,
            target="harness",
            harness_updates={"max_retries": 9, "inner_loop": {"max_iterations": 2}},
            rationale="create candidate harness",
        )

    from bilevel_sci_agent.core.llm_client import MockLLMClient

    outer = OuterLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(),
        outer_store=outer_store,
        inner_loop_config=InnerLoopConfig(max_iterations=1, score_threshold=0.4, resume=False),
        outer_config=OuterLoopConfig(max_rounds=2),
        outer_proposal_fn=outer_boost,
        inner_proposal_fn=_oracle_inner,
    )

    best_harness = outer.run(task, harness)
    outer_dir = harness.output_dir / "outer"
    registry_dir = outer_dir / "harness_registry"
    manifest = json.loads((registry_dir / "manifest.json").read_text(encoding="utf-8"))
    version_ids = manifest["tasks"][task.task_id]["version_ids"]
    assert len(version_ids) >= 2

    version_files = list((registry_dir / "versions").glob("*.json"))
    assert len(version_files) >= 2

    best_version = json.loads((outer_dir / "best_harness_version.json").read_text(encoding="utf-8"))
    assert best_version["harness_id"] == best_harness.harness_id
    assert best_harness.max_retries >= harness.max_retries or best_harness.harness_id != harness.harness_id


def test_outer_loop_keeps_best_harness(tmp_path: Path) -> None:
    task, workspace, harness, outer_store = _setup(tmp_path)

    def outer_boost(task_obj, current_harness, failure_patterns, evaluations):
        del task_obj, failure_patterns, evaluations
        return OuterLoopProposal(
            task_id=task.task_id,
            parent_id=current_harness.harness_id,
            target="harness",
            harness_updates={"max_retries": 7, "inner_loop": {"max_iterations": 1}},
            rationale="increase retries",
        )

    from bilevel_sci_agent.core.llm_client import MockLLMClient

    outer = OuterLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(),
        outer_store=outer_store,
        inner_loop_config=InnerLoopConfig(max_iterations=1, score_threshold=0.4, resume=False),
        outer_config=OuterLoopConfig(max_rounds=2),
        outer_proposal_fn=outer_boost,
        inner_proposal_fn=_oracle_inner,
    )

    best_harness = outer.run(task, harness)
    outer_dir = harness.output_dir / "outer"
    assert (outer_dir / "best_harness.json").is_file()
    assert (outer_dir / "leaderboard.json").is_file()
    assert best_harness.harness_id
    leaderboard = json.loads((outer_dir / "leaderboard.json").read_text(encoding="utf-8"))
    assert len(leaderboard["evaluations"]) >= 2


def test_outer_loop_rejects_forbidden_target(tmp_path: Path) -> None:
    task, workspace, harness, outer_store = _setup(tmp_path)

    def bad_outer(task_obj, current_harness, failure_patterns, evaluations):
        del task_obj, failure_patterns, evaluations
        return OuterLoopProposal(
            task_id=task.task_id,
            parent_id=current_harness.harness_id,
            target="verifier",
            rationale="bad",
        )

    from bilevel_sci_agent.core.llm_client import MockLLMClient

    outer = OuterLoop(
        llm_client=MockLLMClient(),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(),
        outer_store=outer_store,
        inner_loop_config=InnerLoopConfig(max_iterations=1, resume=False),
        outer_config=OuterLoopConfig(max_rounds=2),
        outer_proposal_fn=bad_outer,
        inner_proposal_fn=_oracle_inner,
    )
    with pytest.raises(ValueError, match="forbidden"):
        outer.run(task, harness)


def test_analyze_failure_patterns() -> None:
    trace = {
        "inner_trials": [
            {
                "failure_reason": "Command exited with code 1",
                "verification": {"score": 0.1, "passed": False, "feedback": "low score"},
            },
            {
                "failure_reason": None,
                "verification": {"score": 0.8, "passed": True, "feedback": "ok"},
            },
        ]
    }
    patterns = OuterLoop._analyze_failure_patterns(trace)
    assert patterns["total_trials"] == 2
    assert patterns["failure_count"] == 1
    assert patterns["average_score"] == pytest.approx(0.45)
