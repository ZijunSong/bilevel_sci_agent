"""Shared helpers for toy molecule demo runs."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark
from bilevel_sci_agent.core.config import RunConfig
from bilevel_sci_agent.core.metrics import MetricsCollector
from bilevel_sci_agent.core.llm_client import LLMClient, MockLLMClient
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import ExperimentProposal, HarnessConfig, OuterLoopProposal
from bilevel_sci_agent.loops.inner_loop import InnerLoop, InnerLoopConfig
from bilevel_sci_agent.loops.outer_loop import OuterLoop, OuterLoopConfig
from bilevel_sci_agent.memory.state_store import (
    BestTrialResult,
    InnerLoopRecord,
    StateStore,
    TrialKind,
)
from bilevel_sci_agent.utils.paths import find_project_root
from bilevel_sci_agent.runners.reporter import SummaryReporter
from bilevel_sci_agent.verifiers.toy_molecule_verifier import ToyMoleculeVerifier

TASK_ALIASES = {
    "toy_mol_001": "toy_molecule_default",
    "default": "toy_molecule_default",
}


def resolve_task_id(task: str) -> str:
    return TASK_ALIASES.get(task, task)


def oracle_proposal(task, best: BestTrialResult | None, state) -> ExperimentProposal:
    del best, state
    workspace = str(task.output_dir)
    return ExperimentProposal(
        task_id=task.task_id,
        command=(
            f"{sys.executable} -c "
            "\"from bilevel_sci_agent.benchmark.toy_molecule import run_best_candidate; "
            f"run_best_candidate(r'{workspace}')\""
        ),
        rationale="demo oracle: select best mock-QED candidate",
    )


def demo_outer_proposal(
    task,
    current_harness: HarnessConfig,
    failure_patterns: dict[str, Any],
    evaluations: list[Any],
) -> OuterLoopProposal:
    del task, failure_patterns
    round_no = len(evaluations)
    return OuterLoopProposal(
        task_id=current_harness.task_id or "toy_molecule_default",
        parent_id=current_harness.harness_id,
        target="harness",
        harness_updates={
            "max_retries": 5 + round_no,
            "inner_loop": {
                "max_iterations": 10,
                "max_consecutive_failures": 4,
            },
        },
        rationale=f"demo outer round {round_no}: increase harness retry budget",
    )


def prepare_run_layout(
    project_root: Path,
    run_id: str,
    *,
    runs_parent: Path | str | None = None,
) -> Path:
    base = Path(runs_parent).resolve() if runs_parent is not None else project_root / "outputs" / "runs"
    run_dir = base / run_id
    for name in ("prompts", "responses", "logs", "workspaces", "state"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    return run_dir


def build_mock_llm(run_dir: Path, responses: list[str] | None = None) -> LLMClient:
    llm_log = run_dir / "llm_raw"
    llm_log.mkdir(parents=True, exist_ok=True)
    default_response = json.dumps(
        {
            "command": "echo demo",
            "code_patch": "",
            "rationale": "mock llm response",
            "expected_improvement": "n/a",
        }
    )
    return MockLLMClient(
        responses=responses or [default_response],
        log_dir=llm_log,
    )


def setup_task_context(
    run_dir: Path,
    task_name: str,
) -> tuple[Any, Path, HarnessConfig]:
    task_id = resolve_task_id(task_name)
    benchmark = ToyMoleculeBenchmark(runs_root=run_dir / "workspaces")
    task = benchmark.load_task(task_id)
    workspace = run_dir / "workspaces" / task_id
    task = task.model_copy(update={"output_dir": workspace})
    benchmark.prepare_workspace(task)
    harness = HarnessConfig(
        task_id=task.task_id,
        working_dir=workspace,
        output_dir=run_dir,
        timeout_seconds=300,
    )
    return task, workspace, harness


def run_inner_demo(
    *,
    project_root: Path,
    run_id: str,
    task_name: str,
    max_iters: int,
    score_threshold: float = 0.5,
    runs_parent: Path | str | None = None,
) -> Path:
    run_dir = prepare_run_layout(project_root, run_id, runs_parent=runs_parent)
    task, workspace, harness = setup_task_context(run_dir, task_name)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    llm = build_mock_llm(run_dir)

    inner = InnerLoop(
        llm_client=llm,
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(log_dir=run_dir / "logs" / "runtime"),
        state_store=store,
        config=InnerLoopConfig(
            max_iterations=max_iters,
            max_consecutive_failures=max(3, max_iters // 2),
            score_threshold=score_threshold,
            resume=False,
        ),
        proposal_fn=oracle_proposal,
    )
    inner.run(task, harness)

    finalize_run_outputs(
        run_dir=run_dir,
        run_id=run_id,
        mode="inner",
        task_name=task_name,
        config={
            "run_id": run_id,
            "task": task_name,
            "mode": "inner",
            "max_iters": max_iters,
            "score_threshold": score_threshold,
        },
        inner_records=list(store.list_trials(kind=TrialKind.INNER)),
        outer_store=None,
        workspace=workspace,
    )
    return run_dir


def collect_inner_records(run_dir: Path) -> list[InnerLoopRecord]:
    """Gather inner trials from the run root and nested harness directories."""
    records: list[InnerLoopRecord] = []
    root_store = StateStore(run_dir)
    records.extend(root_store.list_trials(kind=TrialKind.INNER))

    outer_dir = run_dir / "outer"
    if outer_dir.is_dir():
        for harness_dir in sorted(outer_dir.glob("harness_*")):
            nested = StateStore(harness_dir)
            records.extend(nested.list_trials(kind=TrialKind.INNER))

    records.sort(key=lambda record: record.timestamp)
    return records


def run_bilevel_demo(
    *,
    project_root: Path,
    run_id: str,
    task_name: str,
    outer_iters: int,
    inner_iters: int,
    runs_parent: Path | str | None = None,
) -> Path:
    run_dir = prepare_run_layout(project_root, run_id, runs_parent=runs_parent)
    task, workspace, harness = setup_task_context(run_dir, task_name)
    outer_store, _ = StateStore.resume_or_create(run_dir / "outer_meta", task_id=task.task_id)
    llm = build_mock_llm(run_dir)

    outer = OuterLoop(
        llm_client=llm,
        verifier=ToyMoleculeVerifier(),
        executor=RuntimeExecutor(log_dir=run_dir / "logs" / "runtime"),
        outer_store=outer_store,
        inner_loop_config=InnerLoopConfig(
            max_iterations=inner_iters,
            score_threshold=0.5,
            resume=False,
        ),
        outer_config=OuterLoopConfig(max_rounds=outer_iters),
        outer_proposal_fn=demo_outer_proposal,
        inner_proposal_fn=oracle_proposal,
    )
    outer.run(task, harness)

    inner_records = collect_inner_records(run_dir)

    finalize_run_outputs(
        run_dir=run_dir,
        run_id=run_id,
        mode="bilevel",
        task_name=task_name,
        config={
            "run_id": run_id,
            "task": task_name,
            "mode": "bilevel",
            "outer_iters": outer_iters,
            "inner_iters": inner_iters,
        },
        inner_records=inner_records,
        outer_store=outer_store,
        workspace=workspace,
    )
    return run_dir


def finalize_run_outputs(
    *,
    run_dir: Path,
    run_id: str,
    mode: str,
    task_name: str,
    config: dict[str, Any],
    inner_records: list[InnerLoopRecord],
    outer_store: StateStore | None,
    workspace: Path,
) -> None:
    _write_config_yaml(run_dir, config)
    _write_inner_trials_jsonl(run_dir, inner_records)
    outer_source = outer_store.outer_path if outer_store else run_dir / "state" / StateStore.OUTER_FILENAME
    _export_jsonl(outer_source, run_dir / "outer_trials.jsonl", allow_missing=True)
    _write_best_result(run_dir, inner_records)
    _organize_llm_logs(run_dir)
    _organize_proposals(run_dir)
    _organize_outer_proposals(run_dir)
    _link_workspace(run_dir, workspace)
    MetricsCollector().write_json(run_dir)
    _write_summary(
        run_dir=run_dir,
        run_id=run_id,
        mode=mode,
        task_name=task_name,
        inner_records=inner_records,
        outer_store=outer_store,
    )


def _write_config_yaml(run_dir: Path, config: dict[str, Any]) -> None:
    path = run_dir / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    run_config = RunConfig(run_id=config["run_id"], project_root=find_project_root(), description=f"{config['mode']} demo")
    (run_dir / "config.json").write_text(run_config.model_dump_json_pretty(), encoding="utf-8")


def _export_jsonl(source: Path, dest: Path, *, allow_missing: bool = False) -> None:
    if source.is_file():
        shutil.copy2(source, dest)
        return
    if allow_missing:
        dest.write_text("", encoding="utf-8")
        return
    dest.write_text("", encoding="utf-8")


def _write_inner_trials_jsonl(run_dir: Path, records: list[InnerLoopRecord]) -> None:
    path = run_dir / "inner_trials.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n")


def _best_from_records(records: list[InnerLoopRecord]) -> BestTrialResult | None:
    candidates: list[BestTrialResult] = []
    for record in records:
        if record.verification is None:
            continue
        vr = record.verification
        candidates.append(
            BestTrialResult(
                trial_index=record.trial_index,
                score=vr.score,
                result=record.result,
                verification=vr,
                passed=vr.passed,
            )
        )
    if candidates:
        return max(candidates, key=lambda item: (item.score, item.trial_index))
    successful = [
        record
        for record in records
        if record.result.success and record.failure_reason is None
    ]
    if not successful:
        return None
    latest = successful[-1]
    return BestTrialResult(
        trial_index=latest.trial_index,
        score=0.0,
        result=latest.result,
        verification=latest.verification,
        passed=bool(latest.verification and latest.verification.passed),
    )


def _write_best_result(run_dir: Path, records: list[InnerLoopRecord]) -> None:
    best = _best_from_records(records)
    payload: dict[str, Any]
    if best is None:
        payload = {"best": None}
    else:
        payload = {
            "trial_index": best.trial_index,
            "score": best.score,
            "passed": best.passed,
            "result": best.result.model_dump(mode="json"),
            "verification": best.verification.model_dump(mode="json") if best.verification else None,
        }
    (run_dir / "best_result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _organize_llm_logs(run_dir: Path) -> None:
    raw_dir = run_dir / "llm_raw"
    prompts_dir = run_dir / "prompts"
    responses_dir = run_dir / "responses"
    if not raw_dir.is_dir():
        return
    for path in raw_dir.glob("*_request.json"):
        shutil.copy2(path, prompts_dir / path.name)
    for path in raw_dir.glob("*_response.json"):
        shutil.copy2(path, responses_dir / path.name)
    jsonl = raw_dir / "calls.jsonl"
    if jsonl.is_file():
        shutil.copy2(jsonl, run_dir / "logs" / "llm_calls.jsonl")


def _organize_proposals(run_dir: Path) -> None:
    for proposals_src in _proposal_source_dirs(run_dir):
        if not proposals_src.is_dir():
            continue
        prefix = proposals_src.parent.parent.name
        for path in proposals_src.glob("*.json"):
            dest_name = f"{prefix}_{path.name}" if prefix not in {"state", run_dir.name} else path.name
            shutil.copy2(path, run_dir / "prompts" / f"proposal_{dest_name}")


def _proposal_source_dirs(run_dir: Path) -> list[Path]:
    sources = [run_dir / "state" / "proposals"]
    outer_dir = run_dir / "outer"
    if outer_dir.is_dir():
        sources.append(outer_dir / "proposals")
        for harness_dir in sorted(outer_dir.glob("harness_*")):
            sources.append(harness_dir / "state" / "proposals")
    return sources


def _organize_outer_proposals(run_dir: Path) -> None:
    outer_proposals = run_dir / "outer" / "proposals"
    if not outer_proposals.is_dir():
        return
    for path in outer_proposals.glob("*.json"):
        shutil.copy2(path, run_dir / "prompts" / f"outer_proposal_{path.name}")


def _link_workspace(run_dir: Path, workspace: Path) -> None:
    target = run_dir / "workspaces" / "active"
    if target.exists() or target.is_symlink():
        if target.is_symlink() or target.is_file():
            target.unlink()
        else:
            shutil.rmtree(target)
    try:
        target.symlink_to(workspace, target_is_directory=True)
    except OSError:
        shutil.copytree(workspace, target, dirs_exist_ok=True)


def _write_summary(
    *,
    run_dir: Path,
    run_id: str,
    mode: str,
    task_name: str,
    inner_records: list[InnerLoopRecord],
    outer_store: StateStore | None,
) -> None:
    del run_id, mode, task_name, inner_records, outer_store
    SummaryReporter(run_dir).write()


def new_run_id(prefix: str = "demo") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}"
