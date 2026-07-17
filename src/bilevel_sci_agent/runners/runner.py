"""Config-driven experiment execution."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark
from bilevel_sci_agent.core.llm_client import LLMClient, create_llm_client
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import ExperimentProposal, HarnessConfig, OuterLoopProposal
from bilevel_sci_agent.loops.inner_loop import InnerLoop, InnerLoopConfig
from bilevel_sci_agent.loops.outer_loop import OuterLoop, OuterLoopConfig
from bilevel_sci_agent.memory.state_store import StateStore, TrialKind
from bilevel_sci_agent.runners.baselines import BASELINE_METHODS, BaselineConfig, BaselineSuite
from bilevel_sci_agent.runners.exp_config import (
    HarnessConfigFile,
    ResolvedExperiment,
    TaskConfigFile,
    resolve_experiment,
    write_resolved_config_snapshot,
)
from bilevel_sci_agent.runners.toy_demo import (
    collect_inner_records,
    finalize_run_outputs,
    oracle_proposal,
    prepare_run_layout,
)
from bilevel_sci_agent.verifiers.toy_molecule_verifier import ToyMoleculeVerifier


def run_experiment(
    config_path: Path | str,
    *,
    project_root: Path | str | None = None,
    run_id: str | None = None,
) -> Path:
    """Execute an experiment defined by a YAML config file."""
    resolved = resolve_experiment(config_path, project_root=project_root, run_id=run_id)
    mode = resolved.experiment.mode
    if mode == "inner":
        return _run_inner(resolved)
    if mode == "bilevel":
        return _run_bilevel(resolved)
    if mode == "baseline":
        return _run_baseline(resolved)
    raise ValueError(f"Unsupported experiment mode: {mode}")


def _run_inner(resolved: ResolvedExperiment) -> Path:
    run_dir = prepare_run_layout(
        resolved.project_root,
        resolved.run_id,
        runs_parent=resolved.runs_dir,
    )
    write_resolved_config_snapshot(resolved, run_dir)
    task, workspace, harness = _setup_task_and_harness(run_dir, resolved)
    store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
    llm = _build_llm_client(resolved, run_dir)
    inner_cfg = _inner_loop_config(resolved.harness)

    inner = InnerLoop(
        llm_client=llm,
        verifier=ToyMoleculeVerifier(),
        executor=_build_executor(resolved, run_dir),
        state_store=store,
        config=inner_cfg,
        proposal_fn=_inner_proposal_fn(resolved),
    )
    inner.run(task, harness)

    finalize_run_outputs(
        run_dir=run_dir,
        run_id=resolved.run_id,
        mode="inner",
        task_name=resolved.task.display_name,
        config=resolved.snapshot_dict(),
        inner_records=list(store.list_trials(kind=TrialKind.INNER)),
        outer_store=None,
        workspace=workspace,
    )
    return run_dir


def _run_bilevel(resolved: ResolvedExperiment) -> Path:
    run_dir = prepare_run_layout(
        resolved.project_root,
        resolved.run_id,
        runs_parent=resolved.runs_dir,
    )
    write_resolved_config_snapshot(resolved, run_dir)
    task, workspace, harness = _setup_task_and_harness(run_dir, resolved)
    outer_store, _ = StateStore.resume_or_create(run_dir / "outer_meta", task_id=task.task_id)
    llm = _build_llm_client(resolved, run_dir)
    inner_cfg = _inner_loop_config(resolved.harness)
    outer_cfg = OuterLoopConfig(
        max_rounds=resolved.harness.outer_loop.max_rounds,
        compare_require_passed=resolved.harness.outer_loop.compare_require_passed,
        temperature=resolved.harness.outer_loop.temperature,
        max_tokens=resolved.harness.outer_loop.max_tokens,
    )

    outer = OuterLoop(
        llm_client=llm,
        verifier=ToyMoleculeVerifier(),
        executor=_build_executor(resolved, run_dir),
        outer_store=outer_store,
        inner_loop_config=inner_cfg,
        outer_config=outer_cfg,
        outer_proposal_fn=_outer_proposal_fn(resolved),
        inner_proposal_fn=_inner_proposal_fn(resolved),
    )
    outer.run(task, harness)

    finalize_run_outputs(
        run_dir=run_dir,
        run_id=resolved.run_id,
        mode="bilevel",
        task_name=resolved.task.display_name,
        config=resolved.snapshot_dict(),
        inner_records=collect_inner_records(run_dir),
        outer_store=outer_store,
        workspace=workspace,
    )
    return run_dir


def _run_baseline(resolved: ResolvedExperiment) -> Path:
    baseline_settings = resolved.experiment.baseline
    if baseline_settings is None:
        raise ValueError("Baseline mode requires `baseline:` section in experiment config")

    for method in baseline_settings.methods:
        if method not in BASELINE_METHODS:
            raise ValueError(f"Unknown baseline method: {method}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    comparison_dir = resolved.comparison_dir / timestamp
    inner = resolved.harness.inner_loop

    suite = BaselineSuite(
        resolved.project_root,
        config=BaselineConfig(
            task=resolved.task.display_name,
            model=resolved.experiment.llm_profile,
            inner_iters=inner.max_iterations,
            outer_iters=resolved.harness.outer_loop.max_rounds,
            random_trials=baseline_settings.random_trials,
            multi_run_reps=baseline_settings.multi_run_reps,
            score_threshold=float(inner.score_threshold or 0.5),
            seed=baseline_settings.seed,
        ),
        comparison_dir=comparison_dir,
    )
    rows = suite.run_methods(baseline_settings.methods)
    csv_path = suite.write_results_csv(rows)

    manifest = comparison_dir / "experiment_config.json"
    import json

    manifest.write_text(
        json.dumps(resolved.snapshot_dict() | {"results_csv": str(csv_path)}, indent=2),
        encoding="utf-8",
    )
    return csv_path


def _setup_task_and_harness(
    run_dir: Path,
    resolved: ResolvedExperiment,
) -> tuple[Any, Path, HarnessConfig]:
    task_cfg = resolved.task
    harness_cfg = resolved.harness
    benchmark = _load_benchmark(task_cfg, run_dir)
    load_id = _benchmark_load_id(task_cfg)
    task = benchmark.load_task(load_id)
    workspace = run_dir / "workspaces" / task_cfg.task_id
    task = task.model_copy(update={"output_dir": workspace})
    if task_cfg.metadata:
        task = task.model_copy(update={"metadata": {**task.metadata, **task_cfg.metadata}})
    benchmark.prepare_workspace(task)
    harness = _build_runtime_harness(harness_cfg, task, run_dir, workspace)
    return task, workspace, harness


def _benchmark_load_id(task_cfg: TaskConfigFile) -> str:
    if task_cfg.data_path:
        path = Path(task_cfg.data_path)
        if path.suffix == ".json":
            stem = path.stem
            if stem in {"default", task_cfg.task_id}:
                return task_cfg.task_id
            return stem
        return task_cfg.data_path
    return task_cfg.task_id


def _load_benchmark(task_cfg: TaskConfigFile, run_dir: Path) -> ToyMoleculeBenchmark:
    if task_cfg.benchmark != "toy_molecule":
        raise ValueError(f"Unsupported benchmark: {task_cfg.benchmark}")
    return ToyMoleculeBenchmark(runs_root=run_dir / "workspaces")


def _build_runtime_harness(
    harness_cfg: HarnessConfigFile,
    task: Any,
    run_dir: Path,
    workspace: Path,
) -> HarnessConfig:
    inner = harness_cfg.inner_loop
    return HarnessConfig(
        harness_id=harness_cfg.harness_id,
        task_id=task.task_id,
        working_dir=workspace,
        output_dir=run_dir,
        max_retries=harness_cfg.max_retries,
        timeout_seconds=harness_cfg.timeout_seconds,
        sandbox=harness_cfg.sandbox,
        env={
            "max_iterations": str(inner.max_iterations),
            "max_consecutive_failures": str(inner.max_consecutive_failures),
            "score_threshold": str(inner.score_threshold or ""),
            "inner_prompt_version": harness_cfg.inner_prompt_version,
            "retry_policy": harness_cfg.retry_policy,
            "context_policy": harness_cfg.context_policy,
            "tool_policy": harness_cfg.tool_policy,
            "reflection_enabled": str(harness_cfg.reflection_enabled),
        },
    )


def _inner_loop_config(harness_cfg: HarnessConfigFile) -> InnerLoopConfig:
    inner = harness_cfg.inner_loop
    return InnerLoopConfig(
        max_iterations=inner.max_iterations,
        max_consecutive_failures=inner.max_consecutive_failures,
        score_threshold=inner.score_threshold,
        resume=inner.resume,
        temperature=inner.temperature,
        max_tokens=inner.max_tokens,
        timeout_seconds=inner.timeout_seconds,
    )


def _build_executor(resolved: ResolvedExperiment, run_dir: Path) -> RuntimeExecutor:
    return RuntimeExecutor(
        log_dir=run_dir / "logs" / "runtime",
        dry_run=resolved.experiment.runtime.dry_run,
    )


def _build_llm_client(resolved: ResolvedExperiment, run_dir: Path) -> LLMClient:
    from bilevel_sci_agent.core.llm_client import LLMConfig

    llm_config = LLMConfig.from_yaml(resolved.llm_path)
    llm_config.active = resolved.experiment.llm_profile
    return create_llm_client(llm_config, log_dir=run_dir / "llm_raw")


def _inner_proposal_fn(resolved: ResolvedExperiment) -> Callable | None:
    if resolved.experiment.proposal.inner == "oracle":
        return oracle_proposal
    return None


def _outer_proposal_fn(resolved: ResolvedExperiment) -> Callable | None:
    strategy = resolved.experiment.proposal.outer
    if strategy == "llm":
        return None
    if resolved.harness.outer_proposal.strategy == "llm":
        return None
    return _make_demo_outer_proposal(resolved.harness)


def _make_demo_outer_proposal(harness_cfg: HarnessConfigFile) -> Callable:
    updates_template = harness_cfg.outer_proposal.harness_updates
    increment = int(updates_template.get("max_retries_increment", 1))
    inner_updates = dict(updates_template.get("inner_loop", {}))

    def proposal_fn(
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
                "max_retries": current_harness.max_retries + increment,
                "inner_loop": inner_updates,
            },
            rationale=f"config outer round {round_no}: harness update from {harness_cfg.harness_id}",
        )

    return proposal_fn
