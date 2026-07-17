"""Base verifier interface for trusted automatic evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from bilevel_sci_agent.benchmark.base import BenchmarkVerifier
from bilevel_sci_agent.core.schema import ExperimentResult, TaskSpec, VerificationResult


class BaseVerifier(ABC):
    """Trusted task verifier; must not be modified by the inner loop."""

    name: ClassVar[str] = "base_verifier"
    immutable: ClassVar[bool] = True

    @abstractmethod
    def verify(self, task: TaskSpec, workspace: Path) -> VerificationResult:
        """Inspect workspace artifacts and return structured verification."""

    def score(self, task: TaskSpec, metrics: dict[str, Any]) -> float:
        """Map parsed metrics to a normalized score in [0, 1]."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement score()")

    def _make_result(
        self,
        task: TaskSpec,
        *,
        score: float,
        passed: bool,
        metrics: dict[str, Any] | None = None,
        error_message: str | None = None,
        feedback: str = "",
    ) -> VerificationResult:
        return VerificationResult(
            proposal_id=f"verifier:{self.name}",
            parent_id=task.task_id,
            task_id=task.task_id,
            score=max(0.0, min(1.0, score)),
            passed=passed,
            metrics=metrics or {},
            error_message=error_message,
            feedback=feedback,
        )


class ExperimentVerifierAdapter(BenchmarkVerifier):
    """Bridge a trusted BaseVerifier to the benchmark ExperimentResult API."""

    def __init__(self, verifier: BaseVerifier) -> None:
        if not verifier.immutable:
            raise ValueError("Inner-loop verifiers must not replace trusted BaseVerifier instances.")
        self.verifier = verifier

    def verify(self, task: TaskSpec, result: ExperimentResult) -> VerificationResult:
        workspace = resolve_workspace(result)
        verification = self.verifier.verify(task, workspace)
        return verification.model_copy(
            update={
                "proposal_id": result.proposal_id,
                "parent_id": result.result_id,
            }
        )

    def score(self, task: TaskSpec, metrics: dict[str, Any]) -> float:
        return self.verifier.score(task, metrics)


def resolve_workspace(result: ExperimentResult) -> Path:
    """Infer benchmark workspace root from an experiment result path."""
    output_dir = Path(result.output_dir).resolve()
    if output_dir.name == "results":
        return output_dir.parent
    if (output_dir / "results").is_dir():
        return output_dir
    return output_dir


def as_benchmark_verifier(verifier: BaseVerifier) -> BenchmarkVerifier:
    """Wrap a BaseVerifier for ScientificBenchmark.get_verifier()."""
    return ExperimentVerifierAdapter(verifier)
