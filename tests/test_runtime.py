"""Tests for RuntimeExecutor."""

import json
import time
from pathlib import Path

import pytest

from bilevel_sci_agent.core.runtime import RuntimeExecutor, WorkspaceBoundaryError


def test_runtime_success_captures_output(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    log_dir = tmp_path / "logs"
    executor = RuntimeExecutor(workspace_root=workspace, log_dir=log_dir)

    result = executor.run("echo hello-runtime", cwd=workspace)

    assert result.success is True
    assert result.exit_code == 0
    assert result.error_message is None
    assert result.duration >= 0.0
    assert result.stdout_path.is_file()
    assert result.stderr_path.is_file()
    assert result.log_path.is_file()
    assert "hello-runtime" in result.stdout_path.read_text(encoding="utf-8")

    meta = json.loads(result.log_path.read_text(encoding="utf-8"))
    assert meta["command"] == "echo hello-runtime"
    assert meta["success"] is True


def test_runtime_failure_exit_code(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    executor = RuntimeExecutor(workspace_root=workspace)

    result = executor.run("exit 3", cwd=workspace)

    assert result.success is False
    assert result.exit_code == 3
    assert result.error_message is not None
    assert "exit" in result.error_message.lower() or "3" in result.error_message


def test_runtime_captures_failure_in_logs(tmp_path: Path) -> None:
    """Failed commands must persist stderr/stdout and metadata for debugging."""
    workspace = tmp_path / "workspace"
    log_dir = tmp_path / "logs"
    executor = RuntimeExecutor(log_dir=log_dir)

    result = executor.run(
        "sh -c \"echo fail-out; echo fail-err 1>&2; exit 7\"",
        cwd=workspace,
    )

    assert result.success is False
    assert result.exit_code == 7
    assert "fail-out" in result.stdout_path.read_text(encoding="utf-8")
    assert "fail-err" in result.stderr_path.read_text(encoding="utf-8")
    meta = json.loads(result.log_path.read_text(encoding="utf-8"))
    assert meta["success"] is False
    assert meta["exit_code"] == 7
    assert meta["error_message"] is not None


def test_runtime_timeout(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    executor = RuntimeExecutor(workspace_root=workspace)

    started = time.monotonic()
    result = executor.run("sleep 2", cwd=workspace, timeout=1)
    elapsed = time.monotonic() - started

    assert result.success is False
    assert result.exit_code is None
    assert "timed out" in (result.error_message or "").lower()
    assert elapsed < 2.0


def test_runtime_dry_run(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    executor = RuntimeExecutor(workspace_root=workspace, dry_run=True)

    result = executor.run("echo should-not-run", cwd=workspace)

    assert result.dry_run is True
    assert result.success is True
    assert result.exit_code == 0
    assert result.stdout_path.read_text(encoding="utf-8") == ""
    meta = json.loads(result.log_path.read_text(encoding="utf-8"))
    assert "Dry run" in meta["note"]


def test_runtime_soft_boundary_blocks_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    executor = RuntimeExecutor(workspace_root=workspace)

    with pytest.raises(WorkspaceBoundaryError):
        executor.run("cat ../secret.txt", cwd=workspace)

    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(WorkspaceBoundaryError):
        executor.run("echo hi", cwd=outside)


def test_runtime_default_log_dir_under_cwd(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    executor = RuntimeExecutor()

    result = executor.run("echo log-test", cwd=workspace)

    assert result.stdout_path.parent == workspace / ".runtime_logs"
