"""Scientific benchmark base classes."""

from __future__ import annotations

import json
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from bilevel_sci_agent.core.schema import ExperimentResult, TaskSpec, VerificationResult


ScoreFn = Callable[[TaskSpec, dict[str, Any]], float]


class BenchmarkVerifier(ABC):
    """Scores and validates experiment outputs for a benchmark task."""

    @abstractmethod
    def verify(self, task: TaskSpec, result: ExperimentResult) -> VerificationResult:
        """Build a verification result from an experiment output."""

    @abstractmethod
    def score(self, task: TaskSpec, metrics: dict[str, Any]) -> float:
        """Map raw metrics to a normalized score in [0, 1]."""


class ScientificBenchmark(ABC):
    """Abstract benchmark: task loading, workspace prep, and verification."""

    name: str = "scientific_benchmark"

    @abstractmethod
    def load_task(self, task_id: str) -> TaskSpec:
        """Load a task definition by ID."""

    @abstractmethod
    def prepare_workspace(self, task: TaskSpec) -> Path:
        """Materialize input files and return the runnable workspace path."""

    @abstractmethod
    def get_verifier(self, task: TaskSpec) -> BenchmarkVerifier:
        """Return the verifier for this task."""

    @abstractmethod
    def get_baseline_command(self, task: TaskSpec) -> str:
        """Shell command that runs a simple baseline for the task."""

    def get_input_files(self, task: TaskSpec) -> list[Path]:
        """Return canonical input file paths for the task."""
        return list(task.input_files)

    def get_constraints(self, task: TaskSpec) -> list[str]:
        """Return task constraints."""
        return list(task.constraints)

    def get_scoring_function(self, task: TaskSpec) -> ScoreFn:
        """Return the metric-to-score mapping used by the verifier."""
        verifier = self.get_verifier(task)
        return verifier.score

    @staticmethod
    def write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def read_json(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def copy_inputs(sources: list[Path], dest_dir: Path) -> list[Path]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied: list[Path] = []
        for source in sources:
            target = dest_dir / source.name
            shutil.copy2(source, target)
            copied.append(target)
        return copied
