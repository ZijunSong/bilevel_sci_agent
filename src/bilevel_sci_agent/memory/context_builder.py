"""Compress inner-loop history for harness-aware LLM prompts."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from bilevel_sci_agent.core.schema import HarnessConfig
from bilevel_sci_agent.memory.state_store import (
    BestTrialResult,
    InnerLoopRecord,
    StateStore,
    TrialKind,
)


class ContextMode(str, Enum):
    """How much loop history to expose to the prompt."""

    FULL = "full"
    COMPRESSED = "compressed"
    BEST_ONLY = "best_only"


class ContextBuilderConfig(BaseModel):
    """Limits for context compression."""

    mode: ContextMode = ContextMode.COMPRESSED
    max_best_trials: int = Field(default=5, ge=1)
    max_recent_failures: int = Field(default=5, ge=1)
    max_rationale_chars: int = Field(default=240, ge=32)
    max_feedback_chars: int = Field(default=160, ge=32)


class PromptContextBundle(BaseModel):
    """Serialized prompt context with token accounting."""

    mode: ContextMode
    context: dict[str, Any]
    text: str
    token_estimate: int
    char_count: int
    included_trials: int = 0
    omitted_trials: int = 0

    def to_prompt_dict(self) -> dict[str, Any]:
        """Dict suitable for merging into LLM user payloads."""
        return {
            **self.context,
            "_context_mode": self.mode.value,
            "_token_estimate": self.token_estimate,
        }


class ContextBuilder:
    """Build compact loop context instead of dumping full JSONL history."""

    def __init__(self, config: ContextBuilderConfig | None = None) -> None:
        self.config = config or ContextBuilderConfig()
        from bilevel_sci_agent.core.failure_analyzer import FailureAnalyzer

        self.failure_analyzer = FailureAnalyzer()

    def build_from_store(
        self,
        store: StateStore,
        *,
        harness: HarnessConfig | dict[str, Any] | None = None,
        best: BestTrialResult | None = None,
    ) -> PromptContextBundle:
        records = store.list_trials(kind=TrialKind.INNER)  # type: ignore[assignment]
        if not isinstance(records, list):
            records = []
        inner_records = [r for r in records if isinstance(r, InnerLoopRecord)]
        return self.build(inner_records, harness=harness, best=best or store.get_best_result())

    def build(
        self,
        records: list[InnerLoopRecord],
        *,
        harness: HarnessConfig | dict[str, Any] | None = None,
        best: BestTrialResult | None = None,
    ) -> PromptContextBundle:
        mode = self.config.mode
        best_trials = self._select_best_trials(records, best)
        recent_failures = self._select_recent_failures(records)
        failure_stats = self._failure_statistics(records)
        harness_payload = self._harness_payload(harness)

        if mode == ContextMode.BEST_ONLY:
            context = {
                "best_trial": best_trials[0] if best_trials else None,
                "failure_statistics": self._compact_failure_stats(failure_stats),
                "harness": self._minimal_harness(harness_payload),
            }
            included = 1 if best_trials else 0
        elif mode == ContextMode.COMPRESSED:
            context = {
                "best_trials": best_trials[: min(2, len(best_trials))],
                "recent_failures": self._truncate_failures(recent_failures[:3]),
                "failure_statistics": self._compact_failure_stats(failure_stats),
                "harness": self._minimal_harness(harness_payload),
            }
            included = len(context["best_trials"]) + len(context["recent_failures"])
        else:
            context = {
                "best_trials": best_trials,
                "recent_failures": self._truncate_failures(recent_failures),
                "failure_statistics": failure_stats,
                "harness": harness_payload,
                "trial_count": len(records),
            }
            included = len(best_trials) + len(recent_failures)

        text = json.dumps(context, ensure_ascii=False, indent=2)
        return PromptContextBundle(
            mode=mode,
            context=context,
            text=text,
            token_estimate=estimate_tokens(text),
            char_count=len(text),
            included_trials=included,
            omitted_trials=max(0, len(records) - included),
        )

    def _select_best_trials(
        self,
        records: list[InnerLoopRecord],
        best: BestTrialResult | None,
    ) -> list[dict[str, Any]]:
        ranked: list[tuple[float, int, InnerLoopRecord]] = []
        for record in records:
            if record.verification is None:
                continue
            ranked.append((record.verification.score, record.trial_index, record))
        ranked.sort(key=lambda item: (-item[0], -item[1]))

        selected: list[dict[str, Any]] = []
        seen: set[int] = set()
        limit = 1 if self.config.mode == ContextMode.BEST_ONLY else self.config.max_best_trials

        if best is not None:
            for record in records:
                if record.trial_index == best.trial_index:
                    selected.append(self._trial_summary(record, detail=self.config.mode == ContextMode.FULL))
                    seen.add(record.trial_index)
                    break

        for _, _, record in ranked:
            if record.trial_index in seen:
                continue
            selected.append(self._trial_summary(record, detail=self.config.mode == ContextMode.FULL))
            seen.add(record.trial_index)
            if len(selected) >= limit:
                break
        return selected

    def _select_recent_failures(self, records: list[InnerLoopRecord]) -> list[dict[str, Any]]:
        failures: list[InnerLoopRecord] = []
        for record in reversed(records):
            if self._is_failure(record):
                failures.append(record)
            if len(failures) >= self.config.max_recent_failures:
                break
        failures.reverse()
        return [self._failure_summary(record) for record in failures]

    def _failure_statistics(self, records: list[InnerLoopRecord]) -> dict[str, Any]:
        summary = self.failure_analyzer.summarize(records)
        return {
            "total_trials": summary.total_trials,
            "failed_trials": summary.failed_trials,
            "by_category": summary.by_category,
            "by_origin": summary.by_origin,
        }

    def _trial_summary(self, record: InnerLoopRecord, *, detail: bool) -> dict[str, Any]:
        proposal = record.proposal
        verification = record.verification
        payload: dict[str, Any] = {
            "trial_index": record.trial_index,
            "score": verification.score if verification else None,
            "passed": verification.passed if verification else False,
            "command": _truncate(proposal.command if proposal else record.result.command, self.config.max_rationale_chars),
        }
        if detail:
            payload.update(
                {
                    "rationale": _truncate(proposal.rationale if proposal else "", self.config.max_rationale_chars),
                    "metrics": verification.metrics if verification else {},
                    "feedback": _truncate(
                        verification.feedback if verification else "",
                        self.config.max_feedback_chars,
                    ),
                    "failure_reason": record.failure_reason,
                }
            )
        else:
            payload["feedback"] = _truncate(
                verification.feedback if verification else record.failure_reason or "",
                self.config.max_feedback_chars,
            )
        return payload

    def _failure_summary(self, record: InnerLoopRecord) -> dict[str, Any]:
        report = self.failure_analyzer.analyze_record(record)
        proposal = record.proposal
        return {
            "trial_index": record.trial_index,
            "category": report.category.value,
            "origin": report.origin.value,
            "evidence": _truncate(report.evidence, self.config.max_feedback_chars),
            "command": _truncate(proposal.command if proposal else record.result.command, self.config.max_rationale_chars),
            "suggested_fix": _truncate(report.suggested_fix, self.config.max_rationale_chars),
        }

    def _truncate_failures(self, failures: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.config.mode == ContextMode.FULL:
            return failures
        return [
            {
                "trial_index": item["trial_index"],
                "category": item["category"],
                "origin": item["origin"],
                "evidence": item["evidence"],
            }
            for item in failures
        ]

    @staticmethod
    def _compact_failure_stats(stats: dict[str, Any]) -> dict[str, Any]:
        return {
            "failed_trials": stats.get("failed_trials", 0),
            "total_trials": stats.get("total_trials", 0),
            "by_category": stats.get("by_category", {}),
            "by_origin": stats.get("by_origin", {}),
        }

    @staticmethod
    def _harness_payload(harness: HarnessConfig | dict[str, Any] | None) -> dict[str, Any]:
        if harness is None:
            return {}
        if isinstance(harness, HarnessConfig):
            return {
                "harness_id": harness.harness_id,
                "task_id": harness.task_id,
                "max_retries": harness.max_retries,
                "timeout_seconds": harness.timeout_seconds,
                "sandbox": harness.sandbox,
                "env": dict(harness.env),
            }
        return dict(harness)

    @staticmethod
    def _minimal_harness(harness: dict[str, Any]) -> dict[str, Any]:
        env = harness.get("env") or {}
        return {
            "harness_id": harness.get("harness_id"),
            "max_retries": harness.get("max_retries"),
            "timeout_seconds": harness.get("timeout_seconds"),
            "inner_loop": {
                key: env[key]
                for key in (
                    "max_iterations",
                    "max_consecutive_failures",
                    "score_threshold",
                    "inner_prompt_version",
                    "context_policy",
                )
                if key in env
            },
        }

    @staticmethod
    def _is_failure(record: InnerLoopRecord) -> bool:
        if record.failure_reason:
            return True
        if record.verification and not record.verification.passed:
            return True
        return not record.result.success


def estimate_tokens(text: str) -> int:
    """Rough token count estimate (chars / 4)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _truncate(text: str | None, limit: int) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def context_mode_from_harness(harness: HarnessConfig | None) -> ContextMode:
    """Resolve compression mode from harness env / context_policy."""
    if harness is None:
        return ContextMode.COMPRESSED
    env = harness.env or {}
    raw = str(env.get("context_mode") or env.get("context_policy") or "compressed").lower()
    mapping = {
        "full": ContextMode.FULL,
        "full_history": ContextMode.FULL,
        "compressed": ContextMode.COMPRESSED,
        "last_k": ContextMode.COMPRESSED,
        "best_only": ContextMode.BEST_ONLY,
        "best-only": ContextMode.BEST_ONLY,
    }
    return mapping.get(raw, ContextMode.COMPRESSED)


def build_prompt_context_bundle(
    store: StateStore,
    *,
    harness: HarnessConfig | None = None,
    best: BestTrialResult | None = None,
    mode: ContextMode | None = None,
) -> PromptContextBundle:
    """Convenience wrapper used by inner/outer loops."""
    resolved_mode = mode or context_mode_from_harness(harness)
    builder = ContextBuilder(ContextBuilderConfig(mode=resolved_mode))
    return builder.build_from_store(store, harness=harness, best=best)
