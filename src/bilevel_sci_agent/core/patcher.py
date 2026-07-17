"""Safe application of LLM-generated code patches inside a workspace."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class PatchFormat(str, Enum):
    EMPTY = "empty"
    UNIFIED_DIFF = "unified_diff"
    REWRITE = "rewrite"


class PatchSecurityError(ValueError):
    """Raised when a patch targets protected paths."""


class PatchResult(BaseModel):
    """Outcome of applying one patch request."""

    success: bool
    patch_type: PatchFormat = PatchFormat.EMPTY
    patched_files: list[Path] = Field(default_factory=list)
    backup_dir: Path | None = None
    error_message: str | None = None

    @field_validator("patched_files", "backup_dir", mode="before")
    @classmethod
    def _resolve_paths(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, list):
            return [Path(item).resolve() for item in value]
        return Path(value).resolve()


class CodePatcher:
    """Apply unified diff or direct rewrite patches with safety checks."""

    BLOCKED_PREFIXES = (
        "verifiers/",
        "configs/task_ground_truth/",
    )
    BLOCKED_SUBSTRINGS = (
        "benchmark/data/",
        "/verifiers/",
        "/configs/task_ground_truth/",
    )
    BLOCKED_FILENAMES = (
        "toy_molecule_verifier.py",
    )

    def apply_patch(self, patch_text: str, workspace: Path) -> PatchResult:
        workspace = Path(workspace).resolve()
        workspace.mkdir(parents=True, exist_ok=True)

        if not patch_text.strip():
            return PatchResult(success=True, patch_type=PatchFormat.EMPTY)

        backup_dir = workspace / ".patch_backups" / _backup_id()
        backup_dir.mkdir(parents=True, exist_ok=True)

        try:
            patch_format, payload = self._detect_patch_format(patch_text)
            if patch_format == PatchFormat.REWRITE:
                files = self._normalize_rewrite_payload(payload)
                self._validate_target_paths(workspace, [item["path"] for item in files])
                patched: list[Path] = []
                for item in files:
                    rel_path = Path(item["path"])
                    target = self._resolve_target(workspace, rel_path)
                    self._backup_file(target, backup_dir, rel_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(item["content"]), encoding="utf-8")
                    patched.append(target)
                return PatchResult(
                    success=True,
                    patch_type=PatchFormat.REWRITE,
                    patched_files=patched,
                    backup_dir=backup_dir,
                )

            if patch_format == PatchFormat.UNIFIED_DIFF:
                targets = self._extract_diff_targets(patch_text)
                self._validate_target_paths(workspace, targets)
                return self._apply_unified_diff(patch_text, workspace, backup_dir, targets)

            return PatchResult(
                success=False,
                patch_type=PatchFormat.UNIFIED_DIFF,
                backup_dir=backup_dir,
                error_message="Unsupported patch format",
            )
        except PatchSecurityError as exc:
            return PatchResult(
                success=False,
                backup_dir=backup_dir,
                error_message=str(exc),
            )
        except Exception as exc:  # pragma: no cover - defensive
            return PatchResult(
                success=False,
                backup_dir=backup_dir,
                error_message=f"Patch failed: {exc}",
            )

    def _apply_unified_diff(
        self,
        patch_text: str,
        workspace: Path,
        backup_dir: Path,
        targets: list[str],
    ) -> PatchResult:
        for rel in targets:
            target = self._resolve_target(workspace, Path(rel))
            if target.is_file():
                self._backup_file(target, backup_dir, Path(rel))

        for strip in (0, 1, 2):
            result = subprocess.run(
                ["patch", f"-p{strip}", "--forward", "--batch", "--reject-file=-"],
                input=patch_text,
                cwd=workspace,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                patched_files = [
                    self._resolve_target(workspace, Path(rel))
                    for rel in targets
                    if self._resolve_target(workspace, Path(rel)).exists()
                ]
                return PatchResult(
                    success=True,
                    patch_type=PatchFormat.UNIFIED_DIFF,
                    patched_files=patched_files,
                    backup_dir=backup_dir,
                )

        return PatchResult(
            success=False,
            patch_type=PatchFormat.UNIFIED_DIFF,
            backup_dir=backup_dir,
            error_message=self._format_patch_error(result),
        )

    @staticmethod
    def _detect_patch_format(patch_text: str) -> tuple[PatchFormat, Any]:
        stripped = patch_text.strip()
        if stripped.startswith("{"):
            payload = json.loads(stripped)
            if isinstance(payload, dict) and payload.get("type") == "rewrite":
                return PatchFormat.REWRITE, payload
            if isinstance(payload, dict) and "path" in payload and "content" in payload:
                return PatchFormat.REWRITE, {"type": "rewrite", "files": [payload]}
            if isinstance(payload, dict) and "files" in payload:
                return PatchFormat.REWRITE, {"type": "rewrite", "files": payload["files"]}

        if "--- " in stripped and "+++ " in stripped:
            return PatchFormat.UNIFIED_DIFF, stripped
        if stripped.startswith("@@ ") or "\n@@ " in stripped:
            return PatchFormat.UNIFIED_DIFF, stripped

        raise ValueError(
            "Patch must be unified diff or JSON rewrite payload "
            '({"type":"rewrite","files":[{"path":"...","content":"..."}]})'
        )

    @staticmethod
    def _normalize_rewrite_payload(payload: dict[str, Any]) -> list[dict[str, str]]:
        files = payload.get("files")
        if files is None:
            raise ValueError("Rewrite payload must include files")
        if not isinstance(files, list) or not files:
            raise ValueError("Rewrite payload files must be a non-empty list")
        normalized: list[dict[str, str]] = []
        for item in files:
            if not isinstance(item, dict):
                raise ValueError("Each rewrite file entry must be an object")
            path = item.get("path")
            content = item.get("content")
            if not isinstance(path, str) or not path.strip():
                raise ValueError("Rewrite entry missing path")
            if content is None:
                raise ValueError(f"Rewrite entry {path!r} missing content")
            normalized.append({"path": path.strip(), "content": str(content)})
        return normalized

    @classmethod
    def _extract_diff_targets(cls, patch_text: str) -> list[str]:
        targets: list[str] = []
        for line in patch_text.splitlines():
            if line.startswith("+++ "):
                raw = line[4:].strip()
                if raw in {"/dev/null", "dev/null"}:
                    continue
                if raw.startswith("b/"):
                    raw = raw[2:]
                targets.append(raw)
            elif line.startswith("--- ") and not targets:
                raw = line[4:].strip()
                if raw.startswith("a/"):
                    raw = raw[2:]
                if raw not in {"/dev/null", "dev/null"}:
                    targets.append(raw)
        if not targets:
            raise ValueError("Could not determine target files from unified diff")
        return targets

    def _validate_target_paths(self, workspace: Path, rel_paths: list[str | Path]) -> None:
        if not rel_paths:
            raise PatchSecurityError("Patch does not specify any target files")

        resolved_files: list[Path] = []
        for rel in rel_paths:
            rel_path = Path(str(rel))
            if rel_path.as_posix() in {".", ""}:
                raise PatchSecurityError("Refusing patch that targets the workspace root")
            if rel_path.is_absolute():
                raise PatchSecurityError(f"Absolute paths are not allowed: {rel_path}")
            if ".." in rel_path.parts:
                raise PatchSecurityError(f"Path traversal is not allowed: {rel_path}")
            normalized = rel_path.as_posix()
            self._check_blocked(normalized)
            target = self._resolve_target(workspace, rel_path)
            if not _is_relative_to(target, workspace):
                raise PatchSecurityError(f"Path escapes workspace: {rel_path}")
            resolved_files.append(target)

    @classmethod
    def _check_blocked(cls, normalized_posix_path: str) -> None:
        for prefix in cls.BLOCKED_PREFIXES:
            if normalized_posix_path.startswith(prefix):
                raise PatchSecurityError(f"Modifying protected prefix is forbidden: {prefix}")
        for substring in cls.BLOCKED_SUBSTRINGS:
            if substring in normalized_posix_path:
                raise PatchSecurityError(
                    f"Modifying protected benchmark or verifier files is forbidden: {substring}"
                )
        filename = Path(normalized_posix_path).name
        if filename in cls.BLOCKED_FILENAMES:
            raise PatchSecurityError(f"Modifying protected file is forbidden: {filename}")

    @staticmethod
    def _resolve_target(workspace: Path, rel_path: Path) -> Path:
        return (workspace / rel_path).resolve()

    @staticmethod
    def _backup_file(target: Path, backup_dir: Path, rel_path: Path) -> None:
        if not target.is_file():
            return
        destination = backup_dir / rel_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, destination)

    @staticmethod
    def _format_patch_error(result: subprocess.CompletedProcess[str]) -> str:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        detail = stderr or stdout or f"patch exited with code {result.returncode}"
        return f"Unified diff apply failed: {detail}"


def _backup_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{uuid4().hex[:8]}"


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False
