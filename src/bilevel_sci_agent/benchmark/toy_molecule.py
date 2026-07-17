"""Toy molecule optimization benchmark with mock QED/docking scores."""

from __future__ import annotations

import json
from pathlib import Path

from bilevel_sci_agent.benchmark.base import BenchmarkVerifier, ScientificBenchmark
from bilevel_sci_agent.core.schema import TaskSpec
from bilevel_sci_agent.verifiers.base import as_benchmark_verifier
from bilevel_sci_agent.verifiers.toy_molecule_verifier import (
    METRICS_FILENAME,
    ToyMoleculeVerifier,
    mock_docking_score,
    mock_qed_score,
    score_smiles,
)

PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_ROOT / "data" / "toy_molecule"
CANDIDATES_FILENAME = "candidates.json"
MANIFEST_FILENAME = "task_manifest.json"


class ToyMoleculeBenchmark(ScientificBenchmark):
    """Optimize a mock QED-like score over a fixed SMILES candidate pool."""

    name = "toy_molecule"

    def __init__(self, data_dir: Path | str | None = None, runs_root: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir or DATA_DIR).resolve()
        self.runs_root = Path(runs_root or "outputs/runs").resolve()

    def load_task(self, task_id: str) -> TaskSpec:
        task_path = self._resolve_task_path(task_id)
        raw = self.read_json(task_path)
        output_dir = self.runs_root / task_id / "workspace"
        return TaskSpec(
            task_id=raw["task_id"],
            task_name=raw["task_name"],
            domain=raw["domain"],
            objective=raw["objective"],
            constraints=list(raw.get("constraints", [])),
            input_files=[task_path],
            output_dir=output_dir,
            description=raw.get("description", ""),
            metadata={
                "candidates": raw["candidates"],
                "target_score": raw.get("target_score", 0.65),
                "pass_threshold": raw.get("pass_threshold", 0.65),
                "score_mode": raw.get("score_mode", "mock_qed"),
                "benchmark": self.name,
            },
        )

    def prepare_workspace(self, task: TaskSpec) -> Path:
        workspace = Path(task.output_dir).resolve()
        input_dir = workspace / "input"
        results_dir = workspace / "results"
        input_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        candidates_payload = {
            "candidates": task.metadata["candidates"],
            "score_mode": task.metadata.get("score_mode", "mock_qed"),
            "target_score": task.metadata.get("target_score", 0.65),
        }
        candidates_path = input_dir / CANDIDATES_FILENAME
        self.write_json(candidates_path, candidates_payload)

        manifest = {
            "task_id": task.task_id,
            "task_name": task.task_name,
            "objective": task.objective,
            "constraints": task.constraints,
            "input_files": [str(candidates_path)],
            "baseline_command": self.get_baseline_command(task),
        }
        self.write_json(workspace / MANIFEST_FILENAME, manifest)
        task.input_files = [candidates_path]
        return workspace

    def get_verifier(self, task: TaskSpec) -> BenchmarkVerifier:
        del task
        return as_benchmark_verifier(ToyMoleculeVerifier())

    def get_baseline_command(self, task: TaskSpec) -> str:
        workspace = Path(task.output_dir).resolve()
        return (
            "python -c "
            "\"from bilevel_sci_agent.benchmark.toy_molecule import run_baseline; "
            f"run_baseline(r'{workspace}')\""
        )

    def _resolve_task_path(self, task_id: str) -> Path:
        if task_id.endswith(".json"):
            path = Path(task_id)
            if path.is_file():
                return path.resolve()
        candidate = self.data_dir / f"{task_id}.json"
        if candidate.is_file():
            return candidate
        default = self.data_dir / "default.json"
        if task_id in {"toy_molecule_default", "default"} and default.is_file():
            return default
        raise FileNotFoundError(f"Toy molecule task not found: {task_id}")


def run_baseline(workspace: Path | str) -> Path:
    """Pick the first candidate and write metrics.json (baseline policy)."""
    workspace = Path(workspace).resolve()
    candidates_path = workspace / "input" / CANDIDATES_FILENAME
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: list[str] = payload["candidates"]
    mode = payload.get("score_mode", "mock_qed")
    if not candidates:
        raise ValueError("No candidates available for baseline run")

    selected = candidates[0]
    metrics = {
        "selected_smiles": selected,
        "mock_qed": mock_qed_score(selected),
        "mock_docking": mock_docking_score(selected),
        "score_mode": mode,
        "policy": "first_candidate",
    }
    output_path = workspace / "results" / METRICS_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return output_path


def run_best_candidate(workspace: Path | str) -> Path:
    """Oracle helper: pick the highest mock_qed candidate."""
    workspace = Path(workspace).resolve()
    candidates_path = workspace / "input" / CANDIDATES_FILENAME
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: list[str] = payload["candidates"]
    mode = payload.get("score_mode", "mock_qed")
    if not candidates:
        raise ValueError("No candidates available")

    selected = max(candidates, key=lambda smi: score_smiles(smi, mode=mode))
    metrics = {
        "selected_smiles": selected,
        "mock_qed": mock_qed_score(selected),
        "mock_docking": mock_docking_score(selected),
        "score_mode": mode,
        "policy": "best_candidate_oracle",
    }
    output_path = workspace / "results" / METRICS_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return output_path
