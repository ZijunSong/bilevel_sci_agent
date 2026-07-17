"""Tests for CLI commands."""

from pathlib import Path

from typer.testing import CliRunner

from bilevel_sci_agent.cli import app


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_cli_init_run(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["init-run", "--run-id", "cli-test", "--project-root", str(tmp_path)],
    )
    assert result.exit_code == 0
    run_dir = tmp_path / "outputs" / "runs" / "cli-test"
    assert run_dir.is_dir()
    assert (run_dir / "config.json").is_file()
