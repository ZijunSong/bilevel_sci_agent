"""Tests for CodePatcher."""

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.core.patcher import CodePatcher, PatchFormat


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "experiment.py").write_text("print('baseline')\n", encoding="utf-8")
    return ws


def test_rewrite_patch_updates_file_and_backups(workspace: Path) -> None:
    patch = json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": "experiment.py", "content": "print('patched')\n"}],
        }
    )
    patcher = CodePatcher()
    result = patcher.apply_patch(patch, workspace)

    assert result.success is True
    assert result.patch_type == PatchFormat.REWRITE
    assert (workspace / "experiment.py").read_text(encoding="utf-8") == "print('patched')\n"
    assert result.backup_dir is not None
    backup_file = result.backup_dir / "experiment.py"
    assert backup_file.is_file()
    assert "baseline" in backup_file.read_text(encoding="utf-8")


def test_unified_diff_patch(workspace: Path) -> None:
    patch = "\n".join(
        [
            "--- experiment.py",
            "+++ experiment.py",
            "@@ -1 +1 @@",
            "-print('baseline')",
            "+print('diff')",
            "",
        ]
    )
    result = CodePatcher().apply_patch(patch, workspace)
    assert result.success is True
    assert result.patch_type == PatchFormat.UNIFIED_DIFF
    assert "diff" in (workspace / "experiment.py").read_text(encoding="utf-8")


def test_patch_failure_returns_error(workspace: Path) -> None:
    patch = "\n".join(
        [
            "--- missing.py",
            "+++ missing.py",
            "@@ -1 +1 @@",
            "-old",
            "+new",
            "",
        ]
    )
    result = CodePatcher().apply_patch(patch, workspace)
    assert result.success is False
    assert result.error_message is not None
    assert "failed" in result.error_message.lower()


def test_blocks_verifier_paths(workspace: Path) -> None:
    patch = json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": "verifiers/toy.py", "content": "bad"}],
        }
    )
    result = CodePatcher().apply_patch(patch, workspace)
    assert result.success is False
    assert "verifiers" in (result.error_message or "")


def test_blocks_benchmark_scoring_file(workspace: Path) -> None:
    patch = json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": "src/toy_molecule_verifier.py", "content": "bad"}],
        }
    )
    result = CodePatcher().apply_patch(patch, workspace)
    assert result.success is False
    assert "toy_molecule_verifier.py" in (result.error_message or "")


def test_blocks_task_ground_truth(workspace: Path) -> None:
    patch = json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": "configs/task_ground_truth/answer.json", "content": "{}"}],
        }
    )
    result = CodePatcher().apply_patch(patch, workspace)
    assert result.success is False
    assert "task_ground_truth" in (result.error_message or "")


def test_blocks_path_traversal(workspace: Path) -> None:
    patch = json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": "../outside.py", "content": "bad"}],
        }
    )
    result = CodePatcher().apply_patch(patch, workspace)
    assert result.success is False
    assert "traversal" in (result.error_message or "").lower()


def test_empty_patch_is_noop(workspace: Path) -> None:
    result = CodePatcher().apply_patch("   ", workspace)
    assert result.success is True
    assert result.patch_type == PatchFormat.EMPTY
