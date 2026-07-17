"""JSONL-backed experiment state persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from bilevel_sci_agent.core.schema import (
    ExperimentProposal,
    ExperimentResult,
    LoopPhase,
    LoopState,
    OuterLoopProposal,
    VerificationResult,
    _utc_now,
)


def _derive_failure_reason(
    result: ExperimentResult | None = None,
    verification: VerificationResult | None = None,
    explicit: str | None = None,
) -> str | None:
    if explicit:
        return explicit
    if result and result.error_message:
        return result.error_message
    if verification and verification.error_message:
        return verification.error_message
    if verification and not verification.passed:
        return verification.feedback or "Verification failed"
    return None


class InnerLoopRecord(BaseModel):
    """One inner-loop attempt persisted as a JSONL line."""

    kind: Literal["inner"] = "inner"
    trial_index: int = Field(ge=0)
    proposal: ExperimentProposal | None = None
    result: ExperimentResult
    verification: VerificationResult | None = None
    loop_state: LoopState | None = None
    failure_reason: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)


class OuterLoopRecord(BaseModel):
    """One outer-loop modification persisted as a JSONL line."""

    kind: Literal["outer"] = "outer"
    trial_index: int = Field(ge=0)
    proposal: OuterLoopProposal
    loop_state: LoopState | None = None
    failure_reason: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)


class BestTrialResult(BaseModel):
    """Highest-scoring inner-loop trial."""

    trial_index: int
    score: float
    result: ExperimentResult
    verification: VerificationResult | None = None
    passed: bool = False


class ExperimentTrace(BaseModel):
    """Full experiment trajectory for export."""

    run_dir: Path
    inner_trials: list[InnerLoopRecord] = Field(default_factory=list)
    outer_trials: list[OuterLoopRecord] = Field(default_factory=list)
    latest_state: LoopState | None = None
    best_result: BestTrialResult | None = None


class TrialKind(str, Enum):
    INNER = "inner"
    OUTER = "outer"


class StateStore:
    """Append-only JSONL store for bilevel experiment state."""

    INNER_FILENAME = "inner.jsonl"
    OUTER_FILENAME = "outer.jsonl"
    CHECKPOINT_FILENAME = "checkpoint.json"

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.state_dir = self.run_dir / "state"
        self.inner_path = self.state_dir / self.INNER_FILENAME
        self.outer_path = self.state_dir / self.OUTER_FILENAME
        self.checkpoint_path = self.state_dir / self.CHECKPOINT_FILENAME

    def ensure_ready(self) -> None:
        """Create state directory if missing."""
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def append_inner_result(
        self,
        result: ExperimentResult,
        *,
        proposal: ExperimentProposal | None = None,
        verification: VerificationResult | None = None,
        loop_state: LoopState | None = None,
        failure_reason: str | None = None,
    ) -> InnerLoopRecord:
        """Persist one inner-loop attempt as a JSONL record."""
        self.ensure_ready()
        trial_index = self._next_trial_index(self.inner_path)
        record = InnerLoopRecord(
            trial_index=trial_index,
            proposal=proposal,
            result=result,
            verification=verification,
            loop_state=loop_state,
            failure_reason=_derive_failure_reason(result, verification, failure_reason),
        )
        self._append_jsonl(self.inner_path, record)
        if loop_state is not None:
            self._write_checkpoint(loop_state)
        return record

    def append_outer_result(
        self,
        proposal: OuterLoopProposal,
        *,
        loop_state: LoopState | None = None,
        failure_reason: str | None = None,
    ) -> OuterLoopRecord:
        """Persist one outer-loop modification as a JSONL record."""
        self.ensure_ready()
        trial_index = self._next_trial_index(self.outer_path)
        record = OuterLoopRecord(
            trial_index=trial_index,
            proposal=proposal,
            loop_state=loop_state,
            failure_reason=failure_reason,
        )
        self._append_jsonl(self.outer_path, record)
        if loop_state is not None:
            self._write_checkpoint(loop_state)
        return record

    def load_latest_state(self) -> LoopState | None:
        """Load the latest loop state for resuming an interrupted run."""
        if self.checkpoint_path.is_file():
            data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            return LoopState.model_validate(data)

        inner = self._read_inner_records()
        outer = self._read_outer_records()
        latest = self._latest_loop_state(inner, outer)
        if latest is not None:
            return latest

        return None

    def get_best_result(self, *, require_passed: bool = False) -> BestTrialResult | None:
        """Return the trial with the highest verification score."""
        candidates: list[BestTrialResult] = []
        for record in self._read_inner_records():
            if record.verification is None:
                continue
            vr = record.verification
            if require_passed and not vr.passed:
                continue
            candidates.append(
                BestTrialResult(
                    trial_index=record.trial_index,
                    score=vr.score,
                    result=record.result,
                    verification=vr,
                    passed=vr.passed,
                )
            )

        if not candidates and require_passed:
            return None
        if not candidates:
            return self._best_by_execution_success()

        return max(candidates, key=lambda item: (item.score, item.trial_index))

    def list_trials(
        self,
        *,
        kind: TrialKind | None = None,
    ) -> list[InnerLoopRecord | OuterLoopRecord]:
        """List persisted trials, optionally filtered by kind."""
        inner: list[InnerLoopRecord | OuterLoopRecord] = self._read_inner_records()
        outer: list[InnerLoopRecord | OuterLoopRecord] = self._read_outer_records()

        if kind == TrialKind.INNER:
            return inner
        if kind == TrialKind.OUTER:
            return outer
        return sorted(
            [*inner, *outer],
            key=lambda record: record.timestamp,
        )

    def export_trace(self, dest: Path | str | None = None) -> ExperimentTrace:
        """Export the full experiment trajectory."""
        inner = self._read_inner_records()
        outer = self._read_outer_records()
        trace = ExperimentTrace(
            run_dir=self.run_dir,
            inner_trials=inner,
            outer_trials=outer,
            latest_state=self.load_latest_state(),
            best_result=self.get_best_result(),
        )
        if dest is not None:
            out = Path(dest).resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(trace.model_dump(mode="json"), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return trace

    def _best_by_execution_success(self) -> BestTrialResult | None:
        """Fallback when no verification exists: pick latest successful run."""
        successful = [
            record
            for record in self._read_inner_records()
            if record.result.success and record.failure_reason is None
        ]
        if not successful:
            return None
        latest = successful[-1]
        return BestTrialResult(
            trial_index=latest.trial_index,
            score=0.0,
            result=latest.result,
            verification=latest.verification,
            passed=bool(latest.verification and latest.verification.passed),
        )

    @staticmethod
    def _next_trial_index(path: Path) -> int:
        if not path.is_file():
            return 0
        with path.open(encoding="utf-8") as handle:
            return sum(1 for _ in handle)

    @staticmethod
    def _append_jsonl(path: Path, record: BaseModel) -> None:
        line = json.dumps(record.model_dump(mode="json"), ensure_ascii=False)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _write_checkpoint(self, loop_state: LoopState) -> None:
        self.ensure_ready()
        self.checkpoint_path.write_text(
            json.dumps(loop_state.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _read_inner_records(self) -> list[InnerLoopRecord]:
        return self._read_records(self.inner_path, InnerLoopRecord)

    def _read_outer_records(self) -> list[OuterLoopRecord]:
        return self._read_records(self.outer_path, OuterLoopRecord)

    @staticmethod
    def _read_records(path: Path, model: type[InnerLoopRecord | OuterLoopRecord]) -> list[Any]:
        if not path.is_file():
            return []
        records: list[Any] = []
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    records.append(model.model_validate(json.loads(text)))
                except Exception as exc:  # pragma: no cover - corrupt line
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
        return records

    @staticmethod
    def _latest_loop_state(
        inner: list[InnerLoopRecord],
        outer: list[OuterLoopRecord],
    ) -> LoopState | None:
        dated: list[tuple[datetime, LoopState]] = []
        for record in inner:
            if record.loop_state is not None:
                dated.append((record.loop_state.timestamp, record.loop_state))
        for record in outer:
            if record.loop_state is not None:
                dated.append((record.loop_state.timestamp, record.loop_state))
        if not dated:
            return None
        dated.sort(key=lambda item: item[0])
        return dated[-1][1]

    @classmethod
    def resume_or_create(
        cls,
        run_dir: Path | str,
        *,
        task_id: str,
    ) -> tuple["StateStore", LoopState]:
        """Open a store and return an existing or fresh loop state."""
        store = cls(run_dir)
        existing = store.load_latest_state()
        if existing is not None:
            return store, existing
        state = LoopState(task_id=task_id, phase=LoopPhase.INIT)
        store._write_checkpoint(state)
        return store, state
