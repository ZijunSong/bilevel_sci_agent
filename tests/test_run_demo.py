"""Integration tests for toy demo scripts and run layout."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bilevel_sci_agent.runners.toy_demo import run_bilevel_demo, run_inner_demo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"

REQUIRED_ARTIFACTS = (
    "config.yaml",
    "inner_trials.jsonl",
    "outer_trials.jsonl",
    "best_result.json",
    "summary.md",
)
REQUIRED_DIRS = ("prompts", "responses", "logs", "workspaces")


def _minimal_project_root(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    return tmp_path


def _assert_run_layout(run_dir: Path) -> None:
    for name in REQUIRED_ARTIFACTS:
        assert (run_dir / name).is_file(), f"missing {name}"
    for name in REQUIRED_DIRS:
        assert (run_dir / name).is_dir(), f"missing dir {name}"

    best = json.loads((run_dir / "best_result.json").read_text(encoding="utf-8"))
    assert "trial_index" in best or best.get("best") is None

    inner_lines = (run_dir / "inner_trials.jsonl").read_text(encoding="utf-8").strip()
    assert inner_lines, "inner_trials.jsonl should not be empty"


def test_run_inner_demo_layout(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    run_dir = run_inner_demo(
        project_root=root,
        run_id="test-inner-layout",
        task_name="toy_mol_001",
        max_iters=3,
        score_threshold=0.5,
    )
    _assert_run_layout(run_dir)
    config = json.loads(json.dumps(__import__("yaml").safe_load((run_dir / "config.yaml").read_text())))
    assert config["mode"] == "inner"
    assert config["task"] == "toy_mol_001"


def test_run_bilevel_demo_layout(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    run_dir = run_bilevel_demo(
        project_root=root,
        run_id="test-bilevel-layout",
        task_name="toy_mol_001",
        outer_iters=2,
        inner_iters=2,
    )
    _assert_run_layout(run_dir)
    outer_lines = (run_dir / "outer_trials.jsonl").read_text(encoding="utf-8").strip()
    assert outer_lines, "outer_trials.jsonl should not be empty for bilevel run"


def _write_experiment_config(
    tmp_path: Path,
    *,
    mode: str,
    run_id: str,
    harness_path: Path | None = None,
) -> Path:
    harness = harness_path or (PROJECT_ROOT / "configs/harness/default.yaml")
    if mode == "inner":
        harness_text = harness.read_text(encoding="utf-8").replace("max_iterations: 10", "max_iterations: 2")
        harness_file = tmp_path / "harness_inner.yaml"
        harness_file.write_text(harness_text, encoding="utf-8")
        harness = harness_file
    elif mode == "bilevel":
        harness_text = harness.read_text(encoding="utf-8")
        harness_text = harness_text.replace("max_iterations: 10", "max_iterations: 2")
        harness_text = harness_text.replace("max_rounds: 3", "max_rounds: 2")
        harness_file = tmp_path / "harness_bilevel.yaml"
        harness_file.write_text(harness_text, encoding="utf-8")
        harness = harness_file

    config_path = tmp_path / f"{mode}_exp.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": f"test_{mode}",
                "mode": mode,
                "includes": {
                    "task": str(PROJECT_ROOT / "configs/tasks/toy_mol_001.yaml"),
                    "harness": str(harness),
                    "llm": str(PROJECT_ROOT / "configs/llm.yaml"),
                },
                "llm_profile": "mock",
                "output": {
                    "project_root": str(tmp_path),
                    "runs_dir": "outputs/runs",
                    "run_id": run_id,
                },
                "proposal": {"inner": "oracle", "outer": "demo"},
            }
        ),
        encoding="utf-8",
    )
    return config_path


@pytest.mark.parametrize(
    ("script", "mode", "run_id"),
    [
        ("run_toy_inner_loop.py", "inner", "subprocess-inner"),
        ("run_toy_bilevel_loop.py", "bilevel", "subprocess-bilevel"),
    ],
)
def test_demo_scripts_subprocess(tmp_path: Path, script: str, mode: str, run_id: str) -> None:
    root = _minimal_project_root(tmp_path)
    config_path = _write_experiment_config(root, mode=mode, run_id=run_id)
    cmd = [
        sys.executable,
        str(SCRIPTS / script),
        "--config",
        str(config_path),
        "--project-root",
        str(root),
    ]
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    run_dir = root / "outputs" / "runs" / run_id
    _assert_run_layout(run_dir)
