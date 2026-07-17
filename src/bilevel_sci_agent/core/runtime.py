"""Isolated command execution runtime with logging."""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class WorkspaceBoundaryError(ValueError):
    """Raised when a command or cwd violates workspace soft limits."""


class ExecutionResult(BaseModel):
    """Outcome of running one shell command in a workspace."""

    run_id: str
    command: str
    cwd: Path
    exit_code: int | None = None
    stdout_path: Path
    stderr_path: Path
    log_path: Path
    duration: float = Field(ge=0.0, description="Wall-clock duration in seconds.")
    success: bool
    error_message: str | None = None
    dry_run: bool = False
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    @field_validator("cwd", "stdout_path", "stderr_path", "log_path", mode="before")
    @classmethod
    def _resolve_paths(cls, value: Path | str) -> Path:
        return Path(value).resolve()


class RuntimeExecutor:
    """Execute shell commands inside a workspace with logging and soft sandboxing."""

    _SUSPICIOUS_PATTERNS = (
        "../",
        "/etc/",
        "/proc/",
        "/sys/",
        "/dev/",
        "~",
        "$HOME",
        "${HOME}",
    )

    def __init__(
        self,
        *,
        workspace_root: Path | str | None = None,
        log_dir: Path | str | None = None,
        dry_run: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.workspace_root = (
            Path(workspace_root).resolve() if workspace_root is not None else None
        )
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else None
        self.dry_run = dry_run
        self.extra_env = dict(extra_env or {})

    def run(self, command: str, cwd: Path | str, timeout: int = 600) -> ExecutionResult:
        """Run a command in ``cwd`` and persist stdout/stderr logs."""
        cwd_path = Path(cwd).resolve()
        self._enforce_soft_boundary(command, cwd_path)
        cwd_path.mkdir(parents=True, exist_ok=True)

        run_id = _new_run_id()
        effective_log_dir = self._resolve_log_dir(cwd_path)
        effective_log_dir.mkdir(parents=True, exist_ok=True)

        stdout_path = effective_log_dir / f"{run_id}_stdout.txt"
        stderr_path = effective_log_dir / f"{run_id}_stderr.txt"
        log_path = effective_log_dir / f"{run_id}_meta.json"

        if self.dry_run:
            result = self._build_dry_run_result(
                run_id=run_id,
                command=command,
                cwd=cwd_path,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                log_path=log_path,
            )
            self._write_logs(result, stdout="", stderr="")
            return result

        started = time.monotonic()
        env = os.environ.copy()
        env.update(self.extra_env)
        if self.workspace_root is not None:
            env["BILEVEL_SCI_WORKSPACE"] = str(self.workspace_root)

        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=cwd_path,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            duration = time.monotonic() - started
            success = completed.returncode == 0
            error_message = None if success else f"Command exited with code {completed.returncode}"
            result = ExecutionResult(
                run_id=run_id,
                command=command,
                cwd=cwd_path,
                exit_code=completed.returncode,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                log_path=log_path,
                duration=duration,
                success=success,
                error_message=error_message,
                dry_run=False,
            )
            self._write_logs(result, stdout=completed.stdout, stderr=completed.stderr)
            return result
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            stdout_text = exc.stdout or ""
            stderr_text = exc.stderr or ""
            if isinstance(stdout_text, bytes):
                stdout_text = stdout_text.decode("utf-8", errors="replace")
            if isinstance(stderr_text, bytes):
                stderr_text = stderr_text.decode("utf-8", errors="replace")
            result = ExecutionResult(
                run_id=run_id,
                command=command,
                cwd=cwd_path,
                exit_code=None,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                log_path=log_path,
                duration=duration,
                success=False,
                error_message=f"Command timed out after {timeout}s",
                dry_run=False,
            )
            self._write_logs(result, stdout=stdout_text, stderr=stderr_text)
            return result

    def _enforce_soft_boundary(self, command: str, cwd: Path) -> None:
        if self.workspace_root is None:
            return
        root = self.workspace_root.resolve()
        if not _is_relative_to(cwd, root):
            raise WorkspaceBoundaryError(
                f"cwd {cwd} is outside workspace root {root}"
            )
        lowered = command.lower()
        for pattern in self._SUSPICIOUS_PATTERNS:
            if pattern.lower() in lowered:
                raise WorkspaceBoundaryError(
                    f"Command contains disallowed pattern {pattern!r}: {command}"
                )
        for token in command.split():
            if token.startswith("/") and not _is_relative_to(Path(token), root):
                raise WorkspaceBoundaryError(
                    f"Command references absolute path outside workspace: {token}"
                )

    def _resolve_log_dir(self, cwd: Path) -> Path:
        if self.log_dir is not None:
            return self.log_dir
        return cwd / ".runtime_logs"

    @staticmethod
    def _build_dry_run_result(
        *,
        run_id: str,
        command: str,
        cwd: Path,
        stdout_path: Path,
        stderr_path: Path,
        log_path: Path,
    ) -> ExecutionResult:
        return ExecutionResult(
            run_id=run_id,
            command=command,
            cwd=cwd,
            exit_code=0,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            log_path=log_path,
            duration=0.0,
            success=True,
            error_message=None,
            dry_run=True,
        )

    @staticmethod
    def _write_logs(result: ExecutionResult, *, stdout: str, stderr: str) -> None:
        result.stdout_path.write_text(stdout, encoding="utf-8")
        result.stderr_path.write_text(stderr, encoding="utf-8")
        payload = result.model_dump(mode="json")
        if result.dry_run:
            payload["note"] = "Dry run: command was not executed."
        result.log_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"exec_{ts}_{uuid4().hex[:8]}"


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False
