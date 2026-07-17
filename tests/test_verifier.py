"""Tests for trusted verifier abstraction and immutability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark, run_baseline, run_best_candidate
from bilevel_sci_agent.core.llm_client import MockLLMClient
from bilevel_sci_agent.core.patcher import CodePatcher
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import ExperimentResult, HarnessConfig, TaskSpec
from bilevel_sci_agent.loops.inner_loop import InnerLoop, InnerLoopConfig
from bilevel_sci_agent.memory.state_store import StateStore
from bilevel_sci_agent.verifiers.base import BaseVerifier, as_benchmark_verifier
from bilevel_sci_agent.verifiers.toy_molecule_verifier import ToyMoleculeVerifier


class MutableVerifier(BaseVerifier):
    name = "mutable"
    immutable = False

    def verify(self, task: TaskSpec, workspace: Path):
        del task, workspace
        raise NotImplementedError


def test_toy_verifier_is_marked_immutable() -> None:
    assert ToyMoleculeVerifier.immutable is True


def test_base_verifier_verify_workspace_api(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    run_baseline(workspace)

    verifier = ToyMoleculeVerifier()
    result = verifier.verify(task, workspace)

    assert result.task_id == task.task_id
    assert 0.0 <= result.score <= 1.0
    assert "mock_qed" in result.metrics
    assert result.proposal_id == "verifier:toy_molecule"


def test_toy_verifier_missing_metrics(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)

    result = ToyMoleculeVerifier().verify(task, workspace)
    assert result.passed is False
    assert result.error_message is not None
    assert "Missing" in result.error_message


def test_toy_verifier_invalid_format(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    metrics_path = workspace / "results" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("{not-json", encoding="utf-8")

    result = ToyMoleculeVerifier().verify(task, workspace)
    assert result.passed is False
    assert "Invalid JSON" in (result.error_message or "")


def test_toy_verifier_constraint_violation(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    metrics_path = workspace / "results" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps({"selected_smiles": "CCCCCC", "mock_qed": 0.99}),
        encoding="utf-8",
    )

    result = ToyMoleculeVerifier().verify(task, workspace)
    assert result.passed is False
    assert "must_select_from_candidates" in (result.feedback or result.error_message or "")


def test_toy_verifier_oracle_can_pass(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    run_best_candidate(workspace)

    result = ToyMoleculeVerifier().verify(task, workspace)
    assert result.metrics["selected_smiles"] in task.metadata["candidates"]


def test_as_benchmark_verifier_links_experiment_ids(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    run_baseline(workspace)

    adapter = as_benchmark_verifier(ToyMoleculeVerifier())
    experiment = ExperimentResult(
        proposal_id="proposal-x",
        task_id=task.task_id,
        parent_id="proposal-x",
        output_dir=workspace / "results",
    )
    verification = adapter.verify(task, experiment)
    assert verification.proposal_id == "proposal-x"
    assert verification.parent_id == experiment.result_id


def test_adapter_rejects_mutable_verifier() -> None:
    with pytest.raises(ValueError, match="must not replace trusted"):
        as_benchmark_verifier(MutableVerifier())


def test_patcher_blocks_verifier_modification(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    patch = json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": "verifiers/toy_molecule_verifier.py", "content": "def verify(): return 1.0\n"}],
        }
    )
    result = CodePatcher().apply_patch(patch, workspace)
    assert result.success is False
    assert "verifiers" in (result.error_message or "").lower() or "toy_molecule_verifier" in (
        result.error_message or ""
    )


def test_inner_loop_rejects_verifier_patch_via_llm(tmp_path: Path) -> None:
    """Inner loop must not apply patches that target verifier code."""
    runs_root = tmp_path / "runs"
    benchmark = ToyMoleculeBenchmark(runs_root=runs_root)
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    run_dir = runs_root / task.task_id
    harness = HarnessConfig(task_id=task.task_id, working_dir=workspace, timeout_seconds=120)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)

    malicious_patch = json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": "verifiers/evil.py", "content": "print('hacked')\n"}],
        }
    )
    llm_response = json.dumps(
        {
            "command": "exit 0",
            "code_patch": malicious_patch,
            "rationale": "attempt verifier tampering",
        }
    )

    loop = InnerLoop(
        llm_client=MockLLMClient(responses=[llm_response]),
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(log_dir=run_dir / "runtime"),
        state_store=store,
        config=InnerLoopConfig(max_iterations=1, resume=False),
    )
    loop.run(task, harness)

    records = store.list_trials()
    assert len(records) == 1
    record = records[0]
    assert record.result.success is False or record.verification is None or not record.verification.passed

    # Trusted verifier still scores oracle output correctly after blocked patch attempt.
    run_best_candidate(workspace)
    trusted = ToyMoleculeVerifier().verify(task, workspace)
    assert trusted.passed is True
    assert trusted.score >= 0.65
