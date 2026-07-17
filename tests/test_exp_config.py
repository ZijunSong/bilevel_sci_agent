"""Tests for config-driven experiment loading and execution."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from bilevel_sci_agent.runners.exp_config import (
    load_experiment_config,
    load_harness_config,
    load_task_config,
    resolve_experiment,
)
from bilevel_sci_agent.runners.runner import run_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BILEVEL_CONFIG = PROJECT_ROOT / "configs/experiments/bilevel_toy.yaml"
INNER_CONFIG = PROJECT_ROOT / "configs/experiments/inner_toy.yaml"


def test_load_task_config() -> None:
    task = load_task_config(PROJECT_ROOT / "configs/tasks/toy_mol_001.yaml", project_root=PROJECT_ROOT)
    assert task.task_id == "toy_molecule_default"
    assert task.alias == "toy_mol_001"
    assert task.benchmark == "toy_molecule"


def test_load_harness_config() -> None:
    harness = load_harness_config(PROJECT_ROOT / "configs/harness/default.yaml", project_root=PROJECT_ROOT)
    assert harness.harness_id == "default"
    assert harness.inner_loop.max_iterations == 10
    assert harness.outer_loop.max_rounds == 3


def test_load_experiment_config() -> None:
    exp = load_experiment_config(BILEVEL_CONFIG, project_root=PROJECT_ROOT)
    assert exp.mode == "bilevel"
    assert exp.includes.task.endswith("toy_mol_001.yaml")
    assert exp.llm_profile == "mock"


def test_resolve_experiment_paths(tmp_path: Path) -> None:
    resolved = resolve_experiment(
        BILEVEL_CONFIG,
        project_root=PROJECT_ROOT,
        run_id="cfg_test_run",
    )
    assert resolved.run_id == "cfg_test_run"
    assert resolved.task.display_name == "toy_mol_001"
    assert resolved.harness.harness_id == "default"
    assert resolved.llm_path.is_file()
    snapshot = resolved.snapshot_dict()
    assert snapshot["mode"] == "bilevel"
    assert snapshot["task"]["task_id"] == "toy_molecule_default"


def test_run_inner_from_config(tmp_path: Path) -> None:
    runs_dir = tmp_path / "outputs" / "runs"
    runs_dir.mkdir(parents=True)
    config_path = tmp_path / "inner_exp.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "test_inner",
                "mode": "inner",
                "includes": {
                    "task": str(PROJECT_ROOT / "configs/tasks/toy_mol_001.yaml"),
                    "harness": str(PROJECT_ROOT / "configs/harness/default.yaml"),
                    "llm": str(PROJECT_ROOT / "configs/llm.yaml"),
                },
                "llm_profile": "mock",
                "output": {
                    "project_root": str(tmp_path),
                    "runs_dir": "outputs/runs",
                    "run_id": "inner_cfg_run",
                },
                "proposal": {"inner": "oracle", "outer": "demo"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")

    run_dir = run_experiment(config_path, project_root=tmp_path)
    assert run_dir == runs_dir / "inner_cfg_run"
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "inner_trials.jsonl").is_file()
    assert (run_dir / "metrics.json").is_file()
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved["mode"] == "inner"
    assert saved["harness"]["inner_loop"]["max_iterations"] == 10


def test_run_bilevel_from_config(tmp_path: Path) -> None:
    runs_dir = tmp_path / "outputs" / "runs"
    runs_dir.mkdir(parents=True)
    config_path = tmp_path / "bilevel_exp.yaml"
    harness_path = tmp_path / "harness.yaml"
    harness_path.write_text(
        (PROJECT_ROOT / "configs/harness/default.yaml").read_text(encoding="utf-8").replace(
            "max_rounds: 3", "max_rounds: 2"
        ),
        encoding="utf-8",
    )
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "test_bilevel",
                "mode": "bilevel",
                "includes": {
                    "task": str(PROJECT_ROOT / "configs/tasks/toy_mol_001.yaml"),
                    "harness": str(harness_path),
                    "llm": str(PROJECT_ROOT / "configs/llm.yaml"),
                },
                "llm_profile": "mock",
                "output": {
                    "project_root": str(tmp_path),
                    "runs_dir": "outputs/runs",
                    "run_id": "bilevel_cfg_run",
                },
                "proposal": {"inner": "oracle", "outer": "demo"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")

    run_dir = run_experiment(config_path, project_root=tmp_path)
    assert run_dir == runs_dir / "bilevel_cfg_run"
    assert (run_dir / "outer_trials.jsonl").is_file()
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved["mode"] == "bilevel"


def test_run_module_cli(tmp_path: Path) -> None:
    runs_dir = tmp_path / "outputs" / "runs"
    runs_dir.mkdir(parents=True)
    config_path = tmp_path / "inner_exp.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "cli_inner",
                "mode": "inner",
                "includes": {
                    "task": str(PROJECT_ROOT / "configs/tasks/toy_mol_001.yaml"),
                    "harness": str(PROJECT_ROOT / "configs/harness/default.yaml"),
                    "llm": str(PROJECT_ROOT / "configs/llm.yaml"),
                },
                "llm_profile": "mock",
                "output": {
                    "project_root": str(tmp_path),
                    "runs_dir": "outputs/runs",
                    "run_id": "cli_run",
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "bilevel_sci_agent.runners.run",
        "--config",
        str(config_path),
        "--project-root",
        str(tmp_path),
    ]
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert (runs_dir / "cli_run" / "summary.md").is_file()


def test_project_bilevel_config_runs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "outputs" / "runs"
    runs_dir.mkdir(parents=True)
    config_path = tmp_path / "bilevel_toy.yaml"
    raw = yaml.safe_load(BILEVEL_CONFIG.read_text(encoding="utf-8"))
    raw["output"] = {
        "project_root": str(tmp_path),
        "runs_dir": "outputs/runs",
        "run_id": "proj_bilevel",
    }
    raw["includes"]["task"] = str(PROJECT_ROOT / "configs/tasks/toy_mol_001.yaml")
    raw["includes"]["harness"] = str(PROJECT_ROOT / "configs/harness/default.yaml")
    raw["includes"]["llm"] = str(PROJECT_ROOT / "configs/llm.yaml")
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")

    run_dir = run_experiment(config_path, project_root=tmp_path)
    assert run_dir.name == "proj_bilevel"
    exp_json = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    assert exp_json["llm_profile"] == "mock"
