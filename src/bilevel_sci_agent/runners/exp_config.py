"""YAML configuration loading for config-driven experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from bilevel_sci_agent.utils.paths import find_project_root


class InnerLoopSettings(BaseModel):
    max_iterations: int = Field(default=10, ge=1)
    max_consecutive_failures: int = Field(default=3, ge=1)
    score_threshold: float | None = Field(default=0.5, ge=0.0, le=1.0)
    resume: bool = False
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)
    timeout_seconds: int = Field(default=3600, ge=1)


class OuterLoopSettings(BaseModel):
    max_rounds: int = Field(default=3, ge=1)
    compare_require_passed: bool = False
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)


class OuterProposalSettings(BaseModel):
    strategy: Literal["demo", "llm"] = "demo"
    harness_updates: dict[str, Any] = Field(default_factory=dict)


class HarnessConfigFile(BaseModel):
    """Harness settings loaded from ``configs/harness/*.yaml``."""

    harness_id: str = "default"
    timeout_seconds: int = Field(default=300, ge=1)
    max_retries: int = Field(default=3, ge=0)
    sandbox: bool = True
    inner_prompt_version: str = "v1"
    retry_policy: str = "simple"
    context_policy: str = "full_history"
    tool_policy: str = "fixed"
    reflection_enabled: bool = True
    inner_loop: InnerLoopSettings = Field(default_factory=InnerLoopSettings)
    outer_loop: OuterLoopSettings = Field(default_factory=OuterLoopSettings)
    outer_proposal: OuterProposalSettings = Field(default_factory=OuterProposalSettings)


class TaskConfigFile(BaseModel):
    """Task settings loaded from ``configs/tasks/*.yaml``."""

    task_id: str
    alias: str | None = None
    benchmark: str = "toy_molecule"
    data_path: str | None = None
    description: str = ""
    objective: str = ""
    domain: str = "science"
    constraints: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.alias or self.task_id


class ExperimentIncludes(BaseModel):
    task: str
    harness: str
    llm: str = "configs/llm.yaml"


class ExperimentOutput(BaseModel):
    project_root: Path | None = None
    runs_dir: str = "outputs/runs"
    comparison_dir: str = "outputs/comparison"
    run_id: str | None = None
    run_id_prefix: str = "exp"


class ExperimentProposalSettings(BaseModel):
    inner: Literal["oracle", "llm"] = "oracle"
    outer: Literal["demo", "llm"] = "demo"


class ExperimentRuntime(BaseModel):
    dry_run: bool = False


class BaselineExperimentSettings(BaseModel):
    methods: list[str] = Field(
        default_factory=lambda: [
            "zero_shot",
            "prompt_only",
            "inner_loop",
            "bilevel_loop",
            "random_search",
            "fixed_harness_multi_run",
        ]
    )
    random_trials: int = Field(default=5, ge=1)
    multi_run_reps: int = Field(default=3, ge=1)
    seed: int = 42


class ExperimentConfigFile(BaseModel):
    """Top-level experiment config under ``configs/experiments/*.yaml``."""

    name: str
    mode: Literal["inner", "bilevel", "baseline"]
    description: str = ""
    includes: ExperimentIncludes
    llm_profile: str = "mock"
    output: ExperimentOutput = Field(default_factory=ExperimentOutput)
    proposal: ExperimentProposalSettings = Field(default_factory=ExperimentProposalSettings)
    runtime: ExperimentRuntime = Field(default_factory=ExperimentRuntime)
    baseline: BaselineExperimentSettings | None = None

    @field_validator("output", mode="before")
    @classmethod
    def _default_output(cls, value: Any) -> Any:
        return value or {}


class ResolvedExperiment(BaseModel):
    """Fully resolved experiment ready for execution."""

    source_path: Path
    project_root: Path
    experiment: ExperimentConfigFile
    task: TaskConfigFile
    harness: HarnessConfigFile
    llm_path: Path
    runs_dir: Path
    comparison_dir: Path
    run_id: str

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "name": self.experiment.name,
            "mode": self.experiment.mode,
            "description": self.experiment.description,
            "run_id": self.run_id,
            "project_root": str(self.project_root),
            "runs_dir": str(self.runs_dir),
            "task": self.task.model_dump(mode="json"),
            "harness": self.harness.model_dump(mode="json"),
            "llm_path": str(self.llm_path),
            "llm_profile": self.experiment.llm_profile,
            "proposal": self.experiment.proposal.model_dump(mode="json"),
            "runtime": self.experiment.runtime.model_dump(mode="json"),
            "source_config": str(self.source_path),
        }


def load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return raw


def resolve_config_path(path: Path | str, *, base: Path) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate.resolve()
    rooted = (base / candidate).resolve()
    if rooted.is_file():
        return rooted
    raise FileNotFoundError(f"Config file not found: {path}")


def load_task_config(path: Path | str, *, project_root: Path) -> TaskConfigFile:
    resolved = resolve_config_path(path, base=project_root)
    return TaskConfigFile.model_validate(load_yaml(resolved))


def load_harness_config(path: Path | str, *, project_root: Path) -> HarnessConfigFile:
    resolved = resolve_config_path(path, base=project_root)
    return HarnessConfigFile.model_validate(load_yaml(resolved))


def load_experiment_config(path: Path | str, *, project_root: Path | None = None) -> ExperimentConfigFile:
    config_path = Path(path).resolve()
    root = project_root or find_project_root(config_path.parent)
    if not config_path.is_file():
        config_path = resolve_config_path(path, base=root)
    return ExperimentConfigFile.model_validate(load_yaml(config_path))


def resolve_experiment(
    path: Path | str,
    *,
    project_root: Path | None = None,
    run_id: str | None = None,
) -> ResolvedExperiment:
    """Load and resolve an experiment config with included task/harness/llm paths."""
    config_path = Path(path)
    root = project_root or find_project_root(config_path.parent if config_path.parent.exists() else None)
    if not config_path.is_file():
        config_path = resolve_config_path(path, base=root)

    experiment = load_experiment_config(config_path, project_root=root)
    task = load_task_config(experiment.includes.task, project_root=root)
    harness = load_harness_config(experiment.includes.harness, project_root=root)
    llm_path = resolve_config_path(experiment.includes.llm, base=root)

    runs_parent = (root / experiment.output.runs_dir).resolve()
    comparison_dir = (root / experiment.output.comparison_dir).resolve()

    effective_run_id = run_id or experiment.output.run_id
    if not effective_run_id:
        from bilevel_sci_agent.runners.toy_demo import new_run_id

        effective_run_id = new_run_id(experiment.output.run_id_prefix)

    effective_root = experiment.output.project_root or root
    effective_root = Path(effective_root).resolve()

    return ResolvedExperiment(
        source_path=config_path.resolve(),
        project_root=effective_root,
        experiment=experiment,
        task=task,
        harness=harness,
        llm_path=llm_path,
        runs_dir=runs_parent,
        comparison_dir=comparison_dir,
        run_id=effective_run_id,
    )


def write_resolved_config_snapshot(resolved: ResolvedExperiment, run_dir: Path) -> None:
    """Persist merged experiment config into the run directory."""
    import yaml

    snapshot = resolved.snapshot_dict()
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (run_dir / "experiment_config.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
