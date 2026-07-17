"""Tests for SummaryReporter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from bilevel_sci_agent.core.llm_client import LLMCallRecord, LLMMessage
from bilevel_sci_agent.runners.reporter import SummaryReporter
from bilevel_sci_agent.runners.toy_demo import run_bilevel_demo, run_inner_demo


def _minimal_project_root(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    return tmp_path


def test_reporter_inner_run_contains_required_sections(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    run_dir = run_inner_demo(
        project_root=root,
        run_id="reporter-inner",
        task_name="toy_mol_001",
        max_iters=3,
    )
    text = SummaryReporter(run_dir).render()
    for heading in (
        "## Task Information",
        "## Best Score",
        "## Best Output",
        "## Inner Loop Score Curve",
        "## Outer Loop Harness Changes",
        "## Failure Statistics",
        "## Token Usage",
        "## Runtime Statistics",
        "## Reproducible Command",
    ):
        assert heading in text
    assert "toy_mol_001" in text or "toy_molecule_default" in text
    assert "bilevel_sci_agent.runners.run" in text


def test_reporter_bilevel_includes_harness_changes(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    run_dir = run_bilevel_demo(
        project_root=root,
        run_id="reporter-bilevel",
        task_name="toy_mol_001",
        outer_iters=2,
        inner_iters=2,
    )
    text = SummaryReporter(run_dir).render()
    assert "Harness evaluations" in text
    assert "bilevel_sci_agent.runners.run" in text


def test_reporter_token_and_runtime_stats(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "run_id": "stats-run",
                "task": "toy_mol_001",
                "mode": "inner",
                "max_iters": 2,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "inner_trials.jsonl").write_text("", encoding="utf-8")
    (run_dir / "outer_trials.jsonl").write_text("", encoding="utf-8")
    (run_dir / "best_result.json").write_text(json.dumps({"best": None}), encoding="utf-8")

    llm_dir = run_dir / "llm_raw"
    llm_dir.mkdir()
    call = LLMCallRecord(
        call_id="llm_test",
        provider="mock",
        model="mock-model",
        messages=[LLMMessage(role="user", content="hello world")],
        temperature=0.2,
        max_tokens=128,
        response="ok",
        metadata={"usage": {"prompt_tokens": 5, "completion_tokens": 2}},
    )
    with (llm_dir / "calls.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(call.model_dump(mode="json")) + "\n")

    runtime_dir = run_dir / "logs" / "runtime"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "exec_test_meta.json").write_text(
        json.dumps(
            {
                "run_id": "exec_test",
                "command": "echo hi",
                "cwd": str(run_dir),
                "exit_code": 0,
                "stdout_path": str(runtime_dir / "exec_test_stdout.txt"),
                "stderr_path": str(runtime_dir / "exec_test_stderr.txt"),
                "log_path": str(runtime_dir / "exec_test_meta.json"),
                "duration": 0.42,
                "success": True,
                "error_message": None,
                "dry_run": False,
                "timestamp": "2026-07-07T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    text = SummaryReporter(run_dir).render()
    assert "**Total tokens" in text or "Total tokens" in text
    assert "7" in text  # 5 + 2
    assert "0.420s" in text or "0.42" in text


def test_reporter_write_overwrites_summary(tmp_path: Path) -> None:
    root = _minimal_project_root(tmp_path)
    run_dir = run_inner_demo(
        project_root=root,
        run_id="reporter-write",
        task_name="toy_mol_001",
        max_iters=2,
    )
    out = SummaryReporter(run_dir).write()
    assert out == run_dir / "summary.md"
    assert out.is_file()
    assert "Best Score" in out.read_text(encoding="utf-8")
