"""Tests for baseline comparison suite."""

from __future__ import annotations

import csv
import json
import sys
import subprocess
from pathlib import Path

import pytest

from bilevel_sci_agent.runners.baselines import (
    BASELINE_METHODS,
    BaselineConfig,
    BaselineSuite,
    write_ranked_candidate,
    write_selected_smiles,
)
from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark


def _minimal_project_root(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    return tmp_path


def test_write_ranked_candidate(tmp_path: Path) -> None:
    benchmark = ToyMoleculeBenchmark(runs_root=tmp_path / "runs")
    task = benchmark.load_task("default")
    workspace = benchmark.prepare_workspace(task)
    write_ranked_candidate(workspace, 0, policy="test")
    metrics = json.loads((workspace / "results" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["selected_smiles"]
    assert metrics["policy"] == "test"


def test_baseline_suite_writes_csv(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    out_dir = root / "outputs" / "comparison" / "test_suite"
    suite = BaselineSuite(
        root,
        config=BaselineConfig(
            task="toy_mol_001",
            inner_iters=2,
            outer_iters=2,
            random_trials=3,
            multi_run_reps=2,
        ),
        comparison_dir=out_dir,
    )
    rows = suite.run_methods(["zero_shot", "prompt_only", "random_search"])
    csv_path = suite.write_results_csv(rows)
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        parsed = list(reader)
    assert len(parsed) == 3
    assert set(parsed[0].keys()) == set(BaselineSuite.CSV_FIELDS)
    for row in parsed:
        assert row["task_id"] == "toy_molecule_default"
        assert float(row["best_score"]) >= 0.0


@pytest.mark.parametrize("method", ["zero_shot", "inner_loop", "bilevel_loop"])
def test_single_baseline_method(tmp_path: Path, method: str) -> None:
    root = _minimal_project_root(tmp_path)
    suite = BaselineSuite(
        root,
        config=BaselineConfig(task="toy_mol_001", inner_iters=2, outer_iters=2, random_trials=2, multi_run_reps=1),
        comparison_dir=root / "outputs" / "comparison" / method,
    )
    row = suite.run_methods([method])[0]
    assert row.method == method
    assert row.num_trials >= 1


def test_run_baselines_script(tmp_path: Path) -> None:
    import yaml

    root = _minimal_project_root(tmp_path)
    harness_path = root / "harness.yaml"
    harness_path.write_text(
        (Path(__file__).resolve().parents[1] / "configs/harness/default.yaml")
        .read_text(encoding="utf-8")
        .replace("max_iterations: 10", "max_iterations: 2"),
        encoding="utf-8",
    )
    config_path = root / "baselines.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "test_baselines",
                "mode": "baseline",
                "includes": {
                    "task": str(Path(__file__).resolve().parents[1] / "configs/tasks/toy_mol_001.yaml"),
                    "harness": str(harness_path),
                    "llm": str(Path(__file__).resolve().parents[1] / "configs/llm.yaml"),
                },
                "llm_profile": "mock",
                "output": {
                    "project_root": str(root),
                    "comparison_dir": "outputs/comparison/script_run",
                },
                "baseline": {
                    "methods": ["zero_shot", "prompt_only"],
                    "random_trials": 2,
                    "multi_run_reps": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "scripts" / "run_baselines.py"),
        "--config",
        str(config_path),
        "--project-root",
        str(root),
    ]
    completed = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    comparison_dirs = list((root / "outputs" / "comparison" / "script_run").glob("*"))
    assert comparison_dirs
    csv_path = comparison_dirs[0] / "results.csv"
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row["method"] for row in rows} == {"zero_shot", "prompt_only"}


def test_all_methods_present() -> None:
    assert len(BASELINE_METHODS) == 6
