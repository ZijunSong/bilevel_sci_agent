"""Timing guardrails for toy bilevel demo."""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from bilevel_sci_agent.runners.runner import run_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _minimal_project_root(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    return tmp_path


def test_bilevel_demo_completes_within_60_seconds(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    harness_path = root / "fast_harness.yaml"
    harness_path.write_text(
        (PROJECT_ROOT / "configs/harness/default.yaml")
        .read_text(encoding="utf-8")
        .replace("max_iterations: 10", "max_iterations: 2")
        .replace("max_rounds: 3", "max_rounds: 2"),
        encoding="utf-8",
    )
    config_path = root / "fast_bilevel.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "fast_bilevel",
                "mode": "bilevel",
                "includes": {
                    "task": str(PROJECT_ROOT / "configs/tasks/toy_mol_001.yaml"),
                    "harness": str(harness_path),
                    "llm": str(PROJECT_ROOT / "configs/llm.yaml"),
                },
                "llm_profile": "mock",
                "proposal": {"inner": "oracle", "outer": "demo"},
                "output": {
                    "project_root": str(root),
                    "runs_dir": "outputs/runs",
                    "run_id": "timing_bilevel",
                },
            }
        ),
        encoding="utf-8",
    )

    started = time.monotonic()
    run_dir = run_experiment(config_path, project_root=root)
    elapsed = time.monotonic() - started

    assert run_dir.is_dir()
    assert (run_dir / "inner_trials.jsonl").is_file()
    assert elapsed < 60.0, f"bilevel demo took {elapsed:.1f}s, expected < 60s"
