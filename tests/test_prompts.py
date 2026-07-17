"""Tests for prompt templates."""

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark
from bilevel_sci_agent.core.prompts import (
    PromptContext,
    PromptTemplates,
    build_prompt_context,
    render_safety_rules,
)
from bilevel_sci_agent.core.schema import TaskSpec, VerificationResult


REQUIRED_SAFETY_PHRASES = (
    "verifier",
    "benchmark",
    "executable patch",
    "json only",
    "expected improvement",
)


def _task() -> TaskSpec:
    benchmark = ToyMoleculeBenchmark(runs_root=Path("/tmp/runs"))
    return benchmark.load_task("default")


def test_safety_rules_cover_forbidden_paths() -> None:
    rules = render_safety_rules()
    assert "verifiers/" in rules
    assert "benchmark/data/" in rules
    assert "configs/task_ground_truth/" in rules


def _assert_prompt_constraints(messages) -> None:
    combined = "\n".join(message.content for message in messages)
    lowered = combined.lower()
    for phrase in REQUIRED_SAFETY_PHRASES:
        assert phrase in lowered


def test_inner_proposal_prompt() -> None:
    context = build_prompt_context(_task(), workspace="/tmp/ws", loop_state=None)
    messages = PromptTemplates.inner_proposal(context)
    assert len(messages) == 2
    _assert_prompt_constraints(messages)
    user_payload = json.loads(messages[1].content)
    assert user_payload["workspace"] == "/tmp/ws"


def test_failure_reflection_prompt() -> None:
    context = build_prompt_context(_task(), workspace="/tmp/ws")
    failure = {"error_message": "CUDA OOM", "score": 0.0, "passed": False}
    messages = PromptTemplates.failure_reflection(context, failure=failure)
    _assert_prompt_constraints(messages)
    assert "recovery_plan" in messages[0].content


def test_best_result_improvement_prompt() -> None:
    context = PromptContext(
        task=_task(),
        workspace="/tmp/ws",
        iteration=2,
        best_summary={"score": 0.7, "passed": True, "metrics": {}},
    )
    messages = PromptTemplates.best_result_improvement(context)
    _assert_prompt_constraints(messages)
    assert "current best" in messages[0].content.lower()


def test_best_result_improvement_requires_best() -> None:
    context = PromptContext(task=_task(), workspace="/tmp/ws")
    with pytest.raises(ValueError, match="best_summary"):
        PromptTemplates.best_result_improvement(context)


def test_outer_meta_optimization_prompt() -> None:
    context = build_prompt_context(
        _task(),
        workspace="/tmp/ws",
        best_summary={"score": 0.55, "passed": False},
    )
    messages = PromptTemplates.outer_meta_optimization(
        context,
        inner_trace={"trials": 5, "failures": 3},
    )
    _assert_prompt_constraints(messages)
    assert "outer-loop" in messages[0].content.lower()
    assert "harness_updates" in messages[0].content
