"""Core Pydantic schemas for the bilevel scientific agent."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class LoopPhase(str, Enum):
    """Current phase within a bilevel loop iteration."""

    INIT = "init"
    PROPOSE = "propose"
    EXECUTE = "execute"
    VERIFY = "verify"
    OUTER = "outer"
    DONE = "done"


class TaskSpec(BaseModel):
    """Describes a scientific task to be solved by the agent."""

    task_id: str = Field(default_factory=lambda: _new_id("task"))
    task_name: str
    domain: str
    objective: str
    constraints: list[str] = Field(default_factory=list)
    input_files: list[Path] = Field(default_factory=list)
    output_dir: Path
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input_files", mode="before")
    @classmethod
    def _coerce_input_files(cls, value: list[Path | str] | None) -> list[Path]:
        if not value:
            return []
        return [Path(v) for v in value]

    @field_validator("output_dir", mode="before")
    @classmethod
    def _resolve_output_dir(cls, value: Path | str) -> Path:
        return Path(value).resolve()


class ExperimentProposal(BaseModel):
    """An experiment plan proposed by the inner-loop agent."""

    proposal_id: str = Field(default_factory=lambda: _new_id("proposal"))
    task_id: str
    parent_id: str | None = Field(
        default=None,
        description="ID of the parent proposal, result, or outer-loop proposal.",
    )
    code_patch: str = Field(
        default="",
        description="Unified diff or patch to apply before execution.",
    )
    command: str = Field(default="", description="Shell command to run the experiment.")
    rationale: str = ""
    timestamp: datetime = Field(default_factory=_utc_now)


class ExperimentResult(BaseModel):
    """Outcome of executing a single experiment proposal."""

    result_id: str = Field(default_factory=lambda: _new_id("result"))
    proposal_id: str
    task_id: str
    parent_id: str | None = Field(
        default=None,
        description="ID of the proposal that produced this result.",
    )
    output_dir: Path
    command: str = ""
    metrics: dict[str, float | int | str | bool] = Field(default_factory=dict)
    error_message: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)
    stdout: str = ""
    stderr: str = ""
    artifacts: list[Path] = Field(default_factory=list)

    @field_validator("output_dir", mode="before")
    @classmethod
    def _resolve_output_dir(cls, value: Path | str) -> Path:
        return Path(value).resolve()

    @field_validator("artifacts", mode="before")
    @classmethod
    def _coerce_artifacts(cls, value: list[Path | str] | None) -> list[Path]:
        if not value:
            return []
        return [Path(v) for v in value]

    @property
    def success(self) -> bool:
        return self.error_message is None


class VerificationResult(BaseModel):
    """Scoring and pass/fail judgment from a verifier."""

    verification_id: str = Field(default_factory=lambda: _new_id("verify"))
    proposal_id: str
    parent_id: str = Field(
        description="ID of the ExperimentResult being verified.",
    )
    task_id: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    metrics: dict[str, float | int | str | bool] = Field(default_factory=dict)
    error_message: str | None = None
    feedback: str = ""
    timestamp: datetime = Field(default_factory=_utc_now)


class HarnessConfig(BaseModel):
    """Configuration for the experiment execution harness."""

    harness_id: str = Field(default_factory=lambda: _new_id("harness"))
    task_id: str | None = None
    output_dir: Path | None = None
    constraints: list[str] = Field(default_factory=list)
    working_dir: Path | None = None
    max_retries: int = Field(default=3, ge=0)
    timeout_seconds: int | None = Field(default=None, ge=1)
    env: dict[str, str] = Field(default_factory=dict)
    allowed_commands: list[str] = Field(default_factory=list)
    sandbox: bool = True

    @field_validator("output_dir", "working_dir", mode="before")
    @classmethod
    def _resolve_optional_path(cls, value: Path | str | None) -> Path | None:
        if value is None:
            return None
        return Path(value).resolve()


class LoopState(BaseModel):
    """Snapshot of the current bilevel loop progress."""

    loop_id: str = Field(default_factory=lambda: _new_id("loop"))
    task_id: str
    parent_id: str | None = Field(
        default=None,
        description="ID of the parent loop state or outer-loop proposal.",
    )
    iteration: int = Field(default=0, ge=0)
    phase: LoopPhase = LoopPhase.INIT
    current_proposal_id: str | None = None
    current_result_id: str | None = None
    current_verification_id: str | None = None
    timestamp: datetime = Field(default_factory=_utc_now)
    history: list[str] = Field(
        default_factory=list,
        description="Ordered list of entity IDs visited in this loop.",
    )

    def advance(
        self,
        *,
        phase: LoopPhase | None = None,
        proposal_id: str | None = None,
        result_id: str | None = None,
        verification_id: str | None = None,
    ) -> LoopState:
        """Return a new state with updated phase and entity references."""
        updates: dict[str, Any] = {"timestamp": _utc_now()}
        if phase is not None:
            updates["phase"] = phase
        if proposal_id is not None:
            updates["current_proposal_id"] = proposal_id
            updates["history"] = [*self.history, proposal_id]
        if result_id is not None:
            updates["current_result_id"] = result_id
            updates["history"] = [*self.history, result_id]
        if verification_id is not None:
            updates["current_verification_id"] = verification_id
            updates["history"] = [*self.history, verification_id]
        return self.model_copy(update=updates)


class OuterLoopProposal(BaseModel):
    """Outer-loop suggestion to modify inner-loop behavior or harness."""

    proposal_id: str = Field(default_factory=lambda: _new_id("outer"))
    task_id: str
    parent_id: str | None = Field(
        default=None,
        description="ID of the loop state or prior outer-loop proposal.",
    )
    code_patch: str = Field(
        default="",
        description="Patch to agent code, prompts, or harness scripts.",
    )
    command: str = Field(
        default="",
        description="Optional setup command before the next inner-loop iteration.",
    )
    target: str = Field(
        default="harness",
        description="Component to modify: harness, prompt, tools, verifier, etc.",
    )
    harness_updates: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    constraints: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=_utc_now)
