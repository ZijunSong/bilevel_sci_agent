"""Tests for failure analyzer."""

from pathlib import Path

from bilevel_sci_agent.core.failure_analyzer import FailureAnalyzer, FailureCategory, FailureOrigin
from bilevel_sci_agent.core.schema import ExperimentResult, VerificationResult
from bilevel_sci_agent.memory.state_store import InnerLoopRecord


def _result(**kwargs) -> ExperimentResult:
    defaults = {
        "proposal_id": "p1",
        "task_id": "t1",
        "parent_id": "p1",
        "output_dir": Path("/tmp/out"),
    }
    defaults.update(kwargs)
    return ExperimentResult(**defaults)


def _verify(**kwargs) -> VerificationResult:
    defaults = {
        "proposal_id": "p1",
        "parent_id": "r1",
        "task_id": "t1",
        "score": 0.0,
        "passed": False,
    }
    defaults.update(kwargs)
    return VerificationResult(**defaults)


def test_patch_error_classified_as_harness() -> None:
    report = FailureAnalyzer().analyze(
        _result(error_message="Patch failed: protected prefix"),
        patch_error="Patch failed: protected prefix",
    )
    assert report.category == FailureCategory.PATCH_ERROR
    assert report.origin == FailureOrigin.HARNESS
    assert report.harness_failure is True


def test_timeout_classified_as_harness() -> None:
    report = FailureAnalyzer().analyze(
        _result(error_message="Command timed out after 600s"),
    )
    assert report.category == FailureCategory.TIMEOUT
    assert report.origin == FailureOrigin.HARNESS


def test_tool_error_classified_as_harness() -> None:
    report = FailureAnalyzer().analyze(
        _result(error_message="Command exited with code 127", stderr="/bin/sh: python: not found"),
    )
    assert report.category == FailureCategory.TOOL_ERROR
    assert report.origin == FailureOrigin.HARNESS


def test_missing_output_file_classified_as_model() -> None:
    report = FailureAnalyzer().analyze(
        _result(),
        _verify(error_message="Missing metrics.json in workspace", feedback="Expected metrics.json"),
    )
    assert report.category == FailureCategory.MISSING_OUTPUT_FILE
    assert report.origin == FailureOrigin.MODEL
    assert report.model_failure is True


def test_format_error_classified_as_model() -> None:
    report = FailureAnalyzer().analyze(
        _result(),
        _verify(error_message="Invalid JSON in metrics.json: Expecting value"),
    )
    assert report.category == FailureCategory.FORMAT_ERROR
    assert report.origin == FailureOrigin.MODEL


def test_constraint_violation_classified_as_model() -> None:
    report = FailureAnalyzer().analyze(
        _result(),
        _verify(
            score=0.99,
            feedback="Constraint must_select_from_candidates violated: 'CCCC'",
        ),
    )
    assert report.category == FailureCategory.CONSTRAINT_VIOLATION
    assert report.origin == FailureOrigin.MODEL


def test_low_score_classified_as_model() -> None:
    report = FailureAnalyzer().analyze(
        _result(),
        _verify(score=0.4, passed=False, feedback="Score 0.400 below threshold 0.650 for CCO."),
    )
    assert report.category == FailureCategory.LOW_SCORE
    assert report.origin == FailureOrigin.MODEL


def test_analyze_record_and_summary() -> None:
    analyzer = FailureAnalyzer()
    record = InnerLoopRecord(
        trial_index=0,
        result=_result(error_message="Command timed out after 1s"),
        verification=_verify(score=0.0, passed=False),
        failure_reason="Command timed out after 1s",
    )
    report = analyzer.analyze_record(record)
    assert report.category == FailureCategory.TIMEOUT

    summary = analyzer.summarize([record])
    assert summary.failed_trials == 1
    assert summary.by_category["TIMEOUT"] == 1
    assert summary.by_origin["harness"] == 1
