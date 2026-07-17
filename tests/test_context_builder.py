"""Tests for harness context compression."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.core.schema import (
    ExperimentProposal,
    ExperimentResult,
    HarnessConfig,
    VerificationResult,
)
from bilevel_sci_agent.memory.context_builder import (
    ContextBuilder,
    ContextBuilderConfig,
    ContextMode,
    build_prompt_context_bundle,
    context_mode_from_harness,
    estimate_tokens,
)
from bilevel_sci_agent.memory.state_store import BestTrialResult, InnerLoopRecord, StateStore


def _proposal(trial_index: int, *, command: str = "python run.py") -> ExperimentProposal:
    return ExperimentProposal(
        proposal_id=f"p{trial_index}",
        task_id="toy_molecule_default",
        command=command,
        rationale="x" * 500,
    )


def _record(
    tmp_path: Path,
    *,
    trial_index: int,
    score: float,
    passed: bool,
    command: str = "python run.py",
    feedback: str = "",
    failure_reason: str | None = None,
) -> InnerLoopRecord:
    proposal = _proposal(trial_index, command=command)
    result_id = f"r{trial_index}"
    return InnerLoopRecord(
        trial_index=trial_index,
        proposal=proposal,
        result=ExperimentResult(
            result_id=result_id,
            proposal_id=proposal.proposal_id,
            task_id="toy_molecule_default",
            parent_id=proposal.proposal_id,
            output_dir=tmp_path / result_id,
            success=passed,
            error_message=failure_reason,
        ),
        verification=VerificationResult(
            proposal_id=proposal.proposal_id,
            parent_id=result_id,
            task_id="toy_molecule_default",
            score=score,
            passed=passed,
            feedback=feedback or ("ok" if passed else "failed"),
        ),
        failure_reason=failure_reason,
    )


def _harness(**env: str) -> HarnessConfig:
    return HarnessConfig(
        harness_id="h1",
        task_id="toy_molecule_default",
        max_retries=2,
        timeout_seconds=120,
        env={"context_policy": "compressed", **env},
    )


def _many_records(tmp_path: Path, count: int = 12) -> list[InnerLoopRecord]:
    records: list[InnerLoopRecord] = []
    for idx in range(count):
        passed = idx % 3 == 0
        score = 0.2 + idx * 0.05
        records.append(
            _record(
                tmp_path,
                trial_index=idx,
                score=score,
                passed=passed,
                command=f"python run_{idx}.py",
                feedback=f"feedback-{idx}-" + ("p" * 200),
                failure_reason=None if passed else f"fail-{idx}",
            )
        )
    return records


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 100) == 25


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("full_history", ContextMode.FULL),
        ("compressed", ContextMode.COMPRESSED),
        ("best_only", ContextMode.BEST_ONLY),
        ("unknown", ContextMode.COMPRESSED),
    ],
)
def test_context_mode_from_harness(policy: str, expected: ContextMode) -> None:
    harness = _harness(context_policy=policy)
    assert context_mode_from_harness(harness) == expected


def test_compressed_mode_limits_history(tmp_path: Path) -> None:
    records = _many_records(tmp_path)
    builder = ContextBuilder(ContextBuilderConfig(mode=ContextMode.COMPRESSED))
    bundle = builder.build(records, harness=_harness())

    assert bundle.mode == ContextMode.COMPRESSED
    assert bundle.token_estimate == estimate_tokens(bundle.text)
    assert bundle.char_count == len(bundle.text)
    assert len(bundle.context["best_trials"]) <= 2
    assert len(bundle.context["recent_failures"]) <= 3
    assert "failure_statistics" in bundle.context
    assert "harness" in bundle.context
    assert bundle.omitted_trials > 0

    dumped = json.dumps(records, default=str)
    assert len(bundle.text) < len(dumped) // 4


def test_best_only_mode_minimal_context(tmp_path: Path) -> None:
    records = _many_records(tmp_path)
    best = BestTrialResult(
        trial_index=11,
        score=0.75,
        result=records[-1].result,
        verification=records[-1].verification,
        passed=False,
    )
    builder = ContextBuilder(ContextBuilderConfig(mode=ContextMode.BEST_ONLY))
    bundle = builder.build(records, harness=_harness(), best=best)

    assert "best_trial" in bundle.context
    assert "best_trials" not in bundle.context
    assert "recent_failures" not in bundle.context
    assert bundle.context["best_trial"]["trial_index"] == 11
    assert bundle.included_trials == 1


def test_full_mode_includes_more_but_not_raw_jsonl(tmp_path: Path) -> None:
    records = _many_records(tmp_path, count=8)
    builder = ContextBuilder(ContextBuilderConfig(mode=ContextMode.FULL, max_best_trials=3))
    bundle = builder.build(records, harness=_harness())

    assert len(bundle.context["best_trials"]) <= 3
    assert len(bundle.context["recent_failures"]) <= 5
    assert bundle.context["trial_count"] == 8
    assert "by_category" in bundle.context["failure_statistics"]
    # Truncated summaries, not full proposal rationales.
    first_best = bundle.context["best_trials"][0]
    assert len(first_best.get("rationale", "")) <= 240
    assert "python run_0.py" not in bundle.text or bundle.included_trials < 8


def test_build_from_store(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    store.ensure_ready()
    for record in _many_records(tmp_path, count=4):
        store.append_inner_result(
            record.result,
            proposal=record.proposal,
            verification=record.verification,
            failure_reason=record.failure_reason,
        )

    bundle = build_prompt_context_bundle(store, harness=_harness(context_policy="compressed"))
    prompt_dict = bundle.to_prompt_dict()
    assert prompt_dict["_context_mode"] == "compressed"
    assert prompt_dict["_token_estimate"] == bundle.token_estimate
    assert "best_trials" in prompt_dict


def test_to_prompt_dict_metadata(tmp_path: Path) -> None:
    records = _many_records(tmp_path, count=3)
    bundle = ContextBuilder().build(records, harness=_harness())
    payload = bundle.to_prompt_dict()
    assert payload["_context_mode"] == "compressed"
    assert isinstance(payload["_token_estimate"], int)
