"""Tests for path utilities."""

import json
from pathlib import Path

from bilevel_sci_agent.core.config import RunConfig
from bilevel_sci_agent.utils.paths import ensure_run_directory, find_project_root


def test_find_project_root(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    sub = tmp_path / "src" / "bilevel_sci_agent"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    assert find_project_root() == tmp_path.resolve()


def test_ensure_run_directory_creates_layout(tmp_path: Path) -> None:
    config = RunConfig(run_id="run-001", project_root=tmp_path)
    run_dir = ensure_run_directory(config)
    assert run_dir.exists()
    assert run_dir == tmp_path / "outputs" / "runs" / "run-001"
    config_file = run_dir / "config.json"
    assert config_file.exists()
    data = json.loads(config_file.read_text(encoding="utf-8"))
    assert data["run_id"] == "run-001"
