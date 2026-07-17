"""Failure classification for model vs harness attribution."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from bilevel_sci_agent.core.schema import ExperimentResult, VerificationResult
from bilevel_sci_agent.memory.state_store import InnerLoopRecord


class FailureCategory(str, Enum):
    FORMAT_ERROR = "FORMAT_ERROR"
    MISSING_OUTPUT_FILE = "MISSING_OUTPUT_FILE"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    TIMEOUT = "TIMEOUT"
    PATCH_ERROR = "PATCH_ERROR"
    INVALID_SCIENTIFIC_OUTPUT = "INVALID_SCIENTIFIC_OUTPUT"
    LOW_SCORE = "LOW_SCORE"
    CONSTRAINT_VIOLATION = "CONSTRAINT_VIOLATION"
    TOOL_ERROR = "TOOL_ERROR"
    UNKNOWN = "UNKNOWN"


class FailureOrigin(str, Enum):
    """Whether the failure is primarily attributable to model or harness."""

    MODEL = "model"
    HARNESS = "harness"
    AMBIGUOUS = "ambiguous"


class FailureReport(BaseModel):
    """Structured diagnosis of a failed inner-loop attempt."""

    category: FailureCategory
    origin: FailureOrigin
    evidence: str
    suggested_fix: str
    model_failure: bool = False
    harness_failure: bool = False
    score: float | None = None
    passed: bool | None = None


class FailureSummary(BaseModel):
    """Aggregate failure statistics over multiple trials."""

    total_trials: int = 0
    failed_trials: int = 0
    by_category: dict[str, int] = Field(default_factory=dict)
    by_origin: dict[str, int] = Field(default_factory=dict)
    reports: list[FailureReport] = Field(default_factory=list)


class FailureAnalyzer:
    """Classify failures to separate model capability from harness issues."""

    _PATCH_PATTERNS = (
        r"patch failed",
        r"outer-loop patch",
        r"unsupported patch",
        r"protected prefix",
        r"protected file",
        r"path traversal",
    )
    _TIMEOUT_PATTERNS = (r"timed out", r"timeout")
    _TOOL_PATTERNS = (
        r"command not found",
        r"exit code 127",
        r"exited with code 127",
        r"modulenotfounderror",
        r"importerror",
        r"no module named",
    )
    _MISSING_FILE_PATTERNS = (
        r"missing metrics\.json",
        r"missing output file",
        r"missing .*\.json",
        r"expected metrics\.json",
    )
    _FORMAT_PATTERNS = (
        r"invalid json",
        r"invalid format",
        r"must contain a json object",
        r"missing required fields",
    )
    _CONSTRAINT_PATTERNS = (
        r"constraint .* violated",
        r"not in the candidate list",
        r"must_select_from_candidates",
        r"output_single_smiles",
    )

    def analyze(
        self,
        result: ExperimentResult,
        verification: VerificationResult | None = None,
        *,
        patch_error: str | None = None,
    ) -> FailureReport:
        """Analyze one experiment attempt and return a structured failure report."""
        if patch_error:
            return self._report(
                FailureCategory.PATCH_ERROR,
                evidence=patch_error,
                verification=verification,
            )

        texts = self._collect_text(result, verification)
        combined = "\n".join(texts).lower()

        if self._matches(combined, self._PATCH_PATTERNS):
            return self._report(FailureCategory.PATCH_ERROR, evidence=texts[0], verification=verification)
        if self._matches(combined, self._TIMEOUT_PATTERNS):
            return self._report(FailureCategory.TIMEOUT, evidence=texts[0], verification=verification)
        if self._matches(combined, self._TOOL_PATTERNS):
            return self._report(FailureCategory.TOOL_ERROR, evidence=texts[0], verification=verification)
        if result.error_message and "exited with code" in result.error_message.lower():
            return self._report(
                FailureCategory.RUNTIME_ERROR,
                evidence=result.error_message,
                verification=verification,
            )
        if self._matches(combined, self._MISSING_FILE_PATTERNS):
            return self._report(
                FailureCategory.MISSING_OUTPUT_FILE,
                evidence=texts[0],
                verification=verification,
            )
        if self._matches(combined, self._FORMAT_PATTERNS):
            return self._report(FailureCategory.FORMAT_ERROR, evidence=texts[0], verification=verification)
        if self._matches(combined, self._CONSTRAINT_PATTERNS):
            return self._report(
                FailureCategory.CONSTRAINT_VIOLATION,
                evidence=texts[0],
                verification=verification,
            )

        if verification is not None and not verification.passed:
            if verification.score <= 0.01 and verification.error_message:
                return self._report(
                    FailureCategory.INVALID_SCIENTIFIC_OUTPUT,
                    evidence=verification.error_message or verification.feedback,
                    verification=verification,
                )
            if "below threshold" in (verification.feedback or "").lower():
                return self._report(
                    FailureCategory.LOW_SCORE,
                    evidence=verification.feedback,
                    verification=verification,
                )
            return self._report(
                FailureCategory.INVALID_SCIENTIFIC_OUTPUT,
                evidence=verification.feedback or verification.error_message or "Verification failed",
                verification=verification,
            )

        if result.error_message:
            return self._report(
                FailureCategory.RUNTIME_ERROR,
                evidence=result.error_message,
                verification=verification,
            )

        return self._report(FailureCategory.UNKNOWN, evidence="No failure details available", verification=verification)

    def analyze_record(self, record: InnerLoopRecord) -> FailureReport:
        """Analyze a persisted inner-loop record."""
        patch_error = None
        if record.failure_reason and "patch" in record.failure_reason.lower():
            patch_error = record.failure_reason
        report = self.analyze(
            record.result,
            record.verification,
            patch_error=patch_error,
        )
        if record.failure_reason and report.category == FailureCategory.UNKNOWN:
            return self.classify_text(record.failure_reason, verification=record.verification)
        return report

    def classify_text(
        self,
        text: str,
        *,
        verification: VerificationResult | None = None,
    ) -> FailureReport:
        """Classify a free-form failure reason string."""
        lowered = text.lower()
        if self._matches(lowered, self._PATCH_PATTERNS):
            return self._report(FailureCategory.PATCH_ERROR, evidence=text, verification=verification)
        if self._matches(lowered, self._TIMEOUT_PATTERNS):
            return self._report(FailureCategory.TIMEOUT, evidence=text, verification=verification)
        if self._matches(lowered, self._TOOL_PATTERNS):
            return self._report(FailureCategory.TOOL_ERROR, evidence=text, verification=verification)
        if self._matches(lowered, self._MISSING_FILE_PATTERNS):
            return self._report(FailureCategory.MISSING_OUTPUT_FILE, evidence=text, verification=verification)
        if self._matches(lowered, self._FORMAT_PATTERNS):
            return self._report(FailureCategory.FORMAT_ERROR, evidence=text, verification=verification)
        if self._matches(lowered, self._CONSTRAINT_PATTERNS):
            return self._report(FailureCategory.CONSTRAINT_VIOLATION, evidence=text, verification=verification)
        if "below threshold" in lowered:
            return self._report(FailureCategory.LOW_SCORE, evidence=text, verification=verification)
        return self._report(FailureCategory.UNKNOWN, evidence=text, verification=verification)

    def summarize(self, records: list[InnerLoopRecord]) -> FailureSummary:
        """Summarize failures across a run trace."""
        reports: list[FailureReport] = []
        by_category: dict[str, int] = {}
        by_origin: dict[str, int] = {}
        failed = 0
        for record in records:
            if record.verification and record.verification.passed and not record.failure_reason:
                continue
            if record.result.success and record.verification and record.verification.passed:
                continue
            failed += 1
            report = self.analyze_record(record)
            reports.append(report)
            by_category[report.category.value] = by_category.get(report.category.value, 0) + 1
            by_origin[report.origin.value] = by_origin.get(report.origin.value, 0) + 1
        return FailureSummary(
            total_trials=len(records),
            failed_trials=failed,
            by_category=by_category,
            by_origin=by_origin,
            reports=reports,
        )

    def _report(
        self,
        category: FailureCategory,
        *,
        evidence: str,
        verification: VerificationResult | None,
    ) -> FailureReport:
        origin = self._origin_for(category, evidence)
        return FailureReport(
            category=category,
            origin=origin,
            evidence=evidence,
            suggested_fix=self._suggested_fix(category, origin),
            model_failure=origin in {FailureOrigin.MODEL, FailureOrigin.AMBIGUOUS},
            harness_failure=origin in {FailureOrigin.HARNESS, FailureOrigin.AMBIGUOUS},
            score=verification.score if verification else None,
            passed=verification.passed if verification else None,
        )

    @staticmethod
    def _origin_for(category: FailureCategory, evidence: str) -> FailureOrigin:
        harness_categories = {
            FailureCategory.PATCH_ERROR,
            FailureCategory.TIMEOUT,
            FailureCategory.TOOL_ERROR,
        }
        model_categories = {
            FailureCategory.FORMAT_ERROR,
            FailureCategory.MISSING_OUTPUT_FILE,
            FailureCategory.CONSTRAINT_VIOLATION,
            FailureCategory.LOW_SCORE,
            FailureCategory.INVALID_SCIENTIFIC_OUTPUT,
        }
        if category in harness_categories:
            return FailureOrigin.HARNESS
        if category in model_categories:
            return FailureOrigin.MODEL
        if category == FailureCategory.RUNTIME_ERROR:
            lowered = evidence.lower()
            if any(token in lowered for token in ("workspace", "sandbox", "boundary", "permission")):
                return FailureOrigin.HARNESS
            return FailureOrigin.MODEL
        return FailureOrigin.AMBIGUOUS

    @staticmethod
    def _suggested_fix(category: FailureCategory, origin: FailureOrigin) -> str:
        fixes: dict[FailureCategory, str] = {
            FailureCategory.PATCH_ERROR: "Adjust harness patch application or restrict patch targets in the outer loop.",
            FailureCategory.TIMEOUT: "Increase harness timeout or simplify the experiment command.",
            FailureCategory.TOOL_ERROR: "Fix tool availability, PATH, or harness tool policy.",
            FailureCategory.RUNTIME_ERROR: "Inspect command logs; fix model-generated script or harness runtime setup.",
            FailureCategory.MISSING_OUTPUT_FILE: "Update the inner-loop agent prompt to always write required output artifacts.",
            FailureCategory.FORMAT_ERROR: "Tighten output schema instructions in the inner-loop prompt.",
            FailureCategory.CONSTRAINT_VIOLATION: "Improve candidate selection logic in the model proposal.",
            FailureCategory.LOW_SCORE: "Refine search strategy or provide better scientific priors to the model.",
            FailureCategory.INVALID_SCIENTIFIC_OUTPUT: "Improve model reasoning or add reflection before submission.",
            FailureCategory.UNKNOWN: "Collect more logs and refine the failure classifier or harness diagnostics.",
        }
        prefix = "Harness-side: " if origin == FailureOrigin.HARNESS else "Model-side: "
        if origin == FailureOrigin.AMBIGUOUS:
            prefix = "Review both harness and model: "
        return prefix + fixes.get(category, "Investigate logs and rerun with richer diagnostics.")

    @staticmethod
    def _collect_text(
        result: ExperimentResult,
        verification: VerificationResult | None,
    ) -> list[str]:
        parts: list[str] = []
        if result.error_message:
            parts.append(result.error_message)
        if result.stderr:
            parts.append(result.stderr)
        if verification and verification.error_message:
            parts.append(verification.error_message)
        if verification and verification.feedback:
            parts.append(verification.feedback)
        return parts or ["Unknown failure"]

    @staticmethod
    def _matches(text: str, patterns: tuple[str, ...]) -> bool:
        return any(re.search(pattern, text) for pattern in patterns)
