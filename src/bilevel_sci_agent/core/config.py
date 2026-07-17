"""Pydantic models for project and run configuration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def _default_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{uuid4().hex[:8]}"


class ProjectPaths(BaseModel):
    """Standard project directory layout."""

    root: Path = Field(description="Project root directory")
    configs: Path
    data: Path
    logs: Path
    outputs: Path
    scripts: Path

    @classmethod
    def from_root(cls, root: Path | str) -> ProjectPaths:
        root_path = Path(root).resolve()
        return cls(
            root=root_path,
            configs=root_path / "configs",
            data=root_path / "data",
            logs=root_path / "logs",
            outputs=root_path / "outputs",
            scripts=root_path / "scripts",
        )

    def run_dir(self, run_id: str) -> Path:
        """Return the output directory for a given run."""
        return self.outputs / "runs" / run_id


class RunConfig(BaseModel):
    """Configuration for a single experiment run."""

    run_id: str = Field(default_factory=_default_run_id)
    project_root: Path
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    description: str = ""

    @field_validator("project_root", mode="before")
    @classmethod
    def _resolve_project_root(cls, value: Path | str) -> Path:
        return Path(value).resolve()

    @property
    def paths(self) -> ProjectPaths:
        return ProjectPaths.from_root(self.project_root)

    @property
    def output_dir(self) -> Path:
        return self.paths.run_dir(self.run_id)

    def model_dump_json_pretty(self) -> str:
        return self.model_dump_json(indent=2)
