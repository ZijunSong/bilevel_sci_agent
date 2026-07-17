"""Path helpers for project layout and run outputs."""

from __future__ import annotations

from pathlib import Path

from bilevel_sci_agent.core.config import RunConfig


def find_project_root(start: Path | None = None) -> Path:
    """Locate project root by walking up until pyproject.toml is found."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find project root (pyproject.toml) from {current}"
    )


def ensure_run_directory(config: RunConfig) -> Path:
    """Create outputs/runs/{run_id}/ and persist config snapshot."""
    run_dir = config.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    config_path.write_text(config.model_dump_json_pretty(), encoding="utf-8")
    return run_dir
