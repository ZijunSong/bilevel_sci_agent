"""Tests for core Pydantic models."""

from pathlib import Path

from bilevel_sci_agent.core.config import ProjectPaths, RunConfig


def test_project_paths_from_root(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    paths = ProjectPaths.from_root(tmp_path)
    assert paths.root == tmp_path.resolve()
    assert paths.outputs == tmp_path / "outputs"
    assert paths.run_dir("abc") == tmp_path / "outputs" / "runs" / "abc"


def test_run_config_output_dir(tmp_path: Path) -> None:
    config = RunConfig(run_id="test-run", project_root=tmp_path)
    assert config.output_dir == tmp_path / "outputs" / "runs" / "test-run"


def test_run_config_auto_run_id(tmp_path: Path) -> None:
    config = RunConfig(project_root=tmp_path)
    assert config.run_id
    assert len(config.run_id) > 0
