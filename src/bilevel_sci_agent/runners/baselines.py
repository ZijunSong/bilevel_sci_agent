"""Baseline comparison experiments for bilevel sci agent."""

from __future__ import annotations

import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from bilevel_sci_agent.benchmark.toy_molecule import (
    mock_docking_score,
    mock_qed_score,
    score_smiles,
)
from bilevel_sci_agent.verifiers.toy_molecule_verifier import METRICS_FILENAME
from bilevel_sci_agent.core.metrics import MetricsCollector
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import ExperimentProposal, ExperimentResult, LoopPhase, LoopState, TaskSpec
from bilevel_sci_agent.memory.state_store import StateStore, TrialKind
from bilevel_sci_agent.runners.toy_demo import (
    finalize_run_outputs,
    prepare_run_layout,
    resolve_task_id,
    run_bilevel_demo,
    run_inner_demo,
    setup_task_context,
)
from bilevel_sci_agent.verifiers.toy_molecule_verifier import ToyMoleculeVerifier

BASELINE_METHODS = (
    "zero_shot",
    "prompt_only",
    "inner_loop",
    "bilevel_loop",
    "random_search",
    "fixed_harness_multi_run",
)


class BaselineConfig(BaseModel):
    """Configuration for a baseline comparison suite."""

    task: str = "toy_mol_001"
    model: str = "mock-model"
    inner_iters: int = Field(default=5, ge=1)
    outer_iters: int = Field(default=2, ge=1)
    random_trials: int = Field(default=5, ge=1)
    multi_run_reps: int = Field(default=3, ge=1)
    score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: int = 42


class ComparisonRow(BaseModel):
    """One row in the unified comparison CSV."""

    method: str
    task_id: str
    model: str
    harness_id: str
    best_score: float
    pass_rate: float
    num_trials: int
    cost: float
    runtime: float

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "task_id": self.task_id,
            "model": self.model,
            "harness_id": self.harness_id,
            "best_score": round(self.best_score, 6),
            "pass_rate": round(self.pass_rate, 6),
            "num_trials": self.num_trials,
            "cost": round(self.cost, 6),
            "runtime": round(self.runtime, 6),
        }


class BaselineSuite:
    """Run baseline methods and emit a unified comparison table."""

    CSV_FIELDS = (
        "method",
        "task_id",
        "model",
        "harness_id",
        "best_score",
        "pass_rate",
        "num_trials",
        "cost",
        "runtime",
    )

    def __init__(
        self,
        project_root: Path | str,
        *,
        config: BaselineConfig | None = None,
        comparison_dir: Path | str | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.config = config or BaselineConfig()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.comparison_dir = (
            Path(comparison_dir).resolve()
            if comparison_dir is not None
            else self.project_root / "outputs" / "comparison" / timestamp
        )
        self.runs_parent = self.comparison_dir / "runs"
        self.runs_parent.mkdir(parents=True, exist_ok=True)

    def run_methods(self, methods: list[str] | None = None) -> list[ComparisonRow]:
        selected = methods or list(BASELINE_METHODS)
        rows: list[ComparisonRow] = []
        runners: dict[str, Callable[[], ComparisonRow]] = {
            "zero_shot": self.run_zero_shot,
            "prompt_only": self.run_prompt_only,
            "inner_loop": self.run_inner_loop,
            "bilevel_loop": self.run_bilevel_loop,
            "random_search": self.run_random_search,
            "fixed_harness_multi_run": self.run_fixed_harness_multi_run,
        }
        for method in selected:
            if method not in runners:
                raise ValueError(f"Unknown baseline method: {method}")
            rows.append(runners[method]())
        return rows

    def write_results_csv(self, rows: list[ComparisonRow] | None = None) -> Path:
        rows = rows if rows is not None else self.run_methods()
        out = self.comparison_dir / "results.csv"
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.CSV_FIELDS))
            writer.writeheader()
            for row in rows:
                writer.writerow(row.to_csv_row())
        manifest = self.comparison_dir / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "task": self.config.task,
                    "model": self.config.model,
                    "methods": [row.method for row in rows],
                    "rows": [row.to_csv_row() for row in rows],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return out

    def run_zero_shot(self) -> ComparisonRow:
        run_dir = self._prepare_method_run("zero_shot")
        task, workspace, harness = setup_task_context(run_dir, self.config.task)
        store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
        executor = RuntimeExecutor(log_dir=run_dir / "logs" / "runtime")
        verifier = ToyMoleculeVerifier()
        command = (
            f"{sys.executable} -c "
            "\"from bilevel_sci_agent.benchmark.toy_molecule import run_baseline; "
            f"run_baseline(r'{workspace}')\""
        )
        _record_trial(
            store=store,
            task=task,
            workspace=workspace,
            harness=harness,
            executor=executor,
            verifier=verifier,
            command=command,
            rationale="zero-shot single-pass baseline (first candidate)",
        )
        self._finalize_method_run(
            run_dir=run_dir,
            method="zero_shot",
            task_name=self.config.task,
            inner_records=list(store.list_trials(kind=TrialKind.INNER)),
            workspace=workspace,
            extra_config={"baseline_method": "zero_shot"},
        )
        return self._row_from_run("zero_shot", run_dir, task.task_id)

    def run_prompt_only(self) -> ComparisonRow:
        """Single-pass run with prompt-guided candidate selection (no retry loop)."""
        run_dir = self._prepare_method_run("prompt_only")
        task, workspace, harness = setup_task_context(run_dir, self.config.task)
        store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
        executor = RuntimeExecutor(log_dir=run_dir / "logs" / "runtime")
        verifier = ToyMoleculeVerifier()
        ranked_index = 1
        command = _candidate_command(workspace, ranked_index, policy="prompt_guided_rank")
        _record_trial(
            store=store,
            task=task,
            workspace=workspace,
            harness=harness,
            executor=executor,
            verifier=verifier,
            command=command,
            rationale="prompt-only: select second-ranked candidate from mock ranking",
        )
        self._log_prompt_only_llm(run_dir)
        self._finalize_method_run(
            run_dir=run_dir,
            method="prompt_only",
            task_name=self.config.task,
            inner_records=list(store.list_trials(kind=TrialKind.INNER)),
            workspace=workspace,
            extra_config={"baseline_method": "prompt_only"},
        )
        return self._row_from_run("prompt_only", run_dir, task.task_id)

    def run_inner_loop(self) -> ComparisonRow:
        run_dir = run_inner_demo(
            project_root=self.project_root,
            run_id="inner_loop",
            task_name=self.config.task,
            max_iters=self.config.inner_iters,
            score_threshold=self.config.score_threshold,
            runs_parent=self.runs_parent,
        )
        self._patch_run_config(run_dir, baseline_method="inner_loop")
        return self._row_from_run("inner_loop", run_dir, resolve_task_id(self.config.task))

    def run_bilevel_loop(self) -> ComparisonRow:
        run_dir = run_bilevel_demo(
            project_root=self.project_root,
            run_id="bilevel_loop",
            task_name=self.config.task,
            outer_iters=self.config.outer_iters,
            inner_iters=self.config.inner_iters,
            runs_parent=self.runs_parent,
        )
        self._patch_run_config(run_dir, baseline_method="bilevel_loop")
        return self._row_from_run("bilevel_loop", run_dir, resolve_task_id(self.config.task))

    def run_random_search(self) -> ComparisonRow:
        run_dir = self._prepare_method_run("random_search")
        task, workspace, harness = setup_task_context(run_dir, self.config.task)
        store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
        executor = RuntimeExecutor(log_dir=run_dir / "logs" / "runtime")
        verifier = ToyMoleculeVerifier()
        rng = random.Random(self.config.seed)
        candidates = list(task.metadata.get("candidates", []))
        if not candidates:
            raise ValueError("random_search requires candidate pool in task metadata")

        for trial in range(self.config.random_trials):
            selected = rng.choice(candidates)
            command = _selected_smiles_command(workspace, selected, policy="random_search")
            _record_trial(
                store=store,
                task=task,
                workspace=workspace,
                harness=harness,
                executor=executor,
                verifier=verifier,
                command=command,
                rationale=f"random_search trial {trial}: pick {selected}",
            )

        self._finalize_method_run(
            run_dir=run_dir,
            method="random_search",
            task_name=self.config.task,
            inner_records=list(store.list_trials(kind=TrialKind.INNER)),
            workspace=workspace,
            extra_config={
                "baseline_method": "random_search",
                "random_trials": self.config.random_trials,
                "seed": self.config.seed,
            },
        )
        return self._row_from_run("random_search", run_dir, task.task_id)

    def run_fixed_harness_multi_run(self) -> ComparisonRow:
        rep_rows: list[ComparisonRow] = []
        for rep in range(self.config.multi_run_reps):
            run_id = f"fixed_harness_multi_run_rep{rep}"
            run_dir = run_inner_demo(
                project_root=self.project_root,
                run_id=run_id,
                task_name=self.config.task,
                max_iters=max(2, self.config.inner_iters // 2),
                score_threshold=self.config.score_threshold,
                runs_parent=self.runs_parent,
            )
            self._patch_run_config(run_dir, baseline_method="fixed_harness_multi_run", rep=rep)
            rep_rows.append(self._row_from_run("fixed_harness_multi_run", run_dir, resolve_task_id(self.config.task)))

        if not rep_rows:
            return ComparisonRow(
                method="fixed_harness_multi_run",
                task_id=resolve_task_id(self.config.task),
                model=self.config.model,
                harness_id="fixed_default",
                best_score=0.0,
                pass_rate=0.0,
                num_trials=0,
                cost=0.0,
                runtime=0.0,
            )

        return ComparisonRow(
            method="fixed_harness_multi_run",
            task_id=rep_rows[0].task_id,
            model=self.config.model,
            harness_id=rep_rows[0].harness_id,
            best_score=max(row.best_score for row in rep_rows),
            pass_rate=sum(row.pass_rate for row in rep_rows) / len(rep_rows),
            num_trials=sum(row.num_trials for row in rep_rows),
            cost=sum(row.cost for row in rep_rows),
            runtime=sum(row.runtime for row in rep_rows),
        )

    def _prepare_method_run(self, method: str) -> Path:
        return prepare_run_layout(
            self.project_root,
            method,
            runs_parent=self.runs_parent,
        )

    def _finalize_method_run(
        self,
        *,
        run_dir: Path,
        method: str,
        task_name: str,
        inner_records: list[Any],
        workspace: Path,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        config = {
            "run_id": method,
            "task": task_name,
            "mode": "baseline",
            "model": self.config.model,
            **(extra_config or {}),
        }
        finalize_run_outputs(
            run_dir=run_dir,
            run_id=method,
            mode="baseline",
            task_name=task_name,
            config=config,
            inner_records=inner_records,
            outer_store=None,
            workspace=workspace,
        )

    def _row_from_run(self, method: str, run_dir: Path, task_id: str) -> ComparisonRow:
        metrics = MetricsCollector().compute_from_run_dir(run_dir)
        return ComparisonRow(
            method=method,
            task_id=task_id,
            model=self.config.model,
            harness_id=_resolve_harness_id(run_dir),
            best_score=float(metrics.best_score or 0.0),
            pass_rate=float(metrics.pass_rate),
            num_trials=int(metrics.num_trials),
            cost=float(metrics.cost_estimate),
            runtime=_total_runtime(run_dir, metrics),
        )

    @staticmethod
    def _patch_run_config(run_dir: Path, **updates: Any) -> None:
        path = run_dir / "config.yaml"
        if not path.is_file():
            return
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            raw.update(updates)
            path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")

    @staticmethod
    def _log_prompt_only_llm(run_dir: Path) -> None:
        llm_dir = run_dir / "llm_raw"
        llm_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "call_id": "prompt_only_mock",
            "provider": "mock",
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Rank candidates and pick the best SMILES once."}],
            "temperature": 0.2,
            "max_tokens": 256,
            "response": json.dumps(
                {
                    "command": "select second-ranked candidate",
                    "rationale": "prompt-only single pass",
                }
            ),
            "metadata": {"usage": {"prompt_tokens": 120, "completion_tokens": 40}},
        }
        with (llm_dir / "calls.jsonl").open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")


def _record_trial(
    *,
    store: StateStore,
    task: TaskSpec,
    workspace: Path,
    harness: Any,
    executor: RuntimeExecutor,
    verifier: ToyMoleculeVerifier,
    command: str,
    rationale: str,
) -> None:
    proposal = ExperimentProposal(task_id=task.task_id, command=command, rationale=rationale)
    timeout = harness.timeout_seconds or 300
    execution = executor.run(command, cwd=workspace, timeout=timeout)
    stdout = execution.stdout_path.read_text(encoding="utf-8") if execution.stdout_path.is_file() else ""
    stderr = execution.stderr_path.read_text(encoding="utf-8") if execution.stderr_path.is_file() else ""
    result = ExperimentResult(
        proposal_id=proposal.proposal_id,
        task_id=task.task_id,
        parent_id=proposal.proposal_id,
        output_dir=workspace / "results",
        command=command,
        metrics={
            "exit_code": execution.exit_code if execution.exit_code is not None else -1,
            "duration": execution.duration,
        },
        error_message=execution.error_message,
        stdout=stdout,
        stderr=stderr,
        artifacts=[execution.log_path, execution.stdout_path, execution.stderr_path],
    )
    verification = verifier.verify(task, workspace).model_copy(
        update={"proposal_id": proposal.proposal_id, "parent_id": result.result_id}
    )
    loop_state = LoopState(task_id=task.task_id, phase=LoopPhase.VERIFY, iteration=1)
    store.append_inner_result(result, proposal=proposal, verification=verification, loop_state=loop_state)


def _candidate_command(workspace: Path, index: int, *, policy: str) -> str:
    return (
        f"{sys.executable} -c "
        "\"from bilevel_sci_agent.runners.baselines import write_ranked_candidate; "
        f"write_ranked_candidate(r'{workspace}', {index}, policy={policy!r})\""
    )


def _selected_smiles_command(workspace: Path, smiles: str, *, policy: str) -> str:
    escaped = smiles.replace("\\", "\\\\").replace("'", "\\'")
    return (
        f"{sys.executable} -c "
        "\"from bilevel_sci_agent.runners.baselines import write_selected_smiles; "
        f"write_selected_smiles(r'{workspace}', '{escaped}', policy={policy!r})\""
    )


def write_ranked_candidate(workspace: Path | str, index: int, *, policy: str = "ranked") -> Path:
    workspace = Path(workspace).resolve()
    candidates_path = workspace / "input" / "candidates.json"
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates: list[str] = payload["candidates"]
    mode = payload.get("score_mode", "mock_qed")
    ranked = sorted(candidates, key=lambda smi: score_smiles(smi, mode=mode), reverse=True)
    if not ranked:
        raise ValueError("No candidates available")
    selected = ranked[min(index, len(ranked) - 1)]
    return write_selected_smiles(workspace, selected, policy=policy, mode=mode)


def write_selected_smiles(
    workspace: Path | str,
    smiles: str,
    *,
    policy: str = "manual",
    mode: str | None = None,
) -> Path:
    workspace = Path(workspace).resolve()
    candidates_path = workspace / "input" / "candidates.json"
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    score_mode = mode or payload.get("score_mode", "mock_qed")
    metrics = {
        "selected_smiles": smiles,
        "mock_qed": mock_qed_score(smiles),
        "mock_docking": mock_docking_score(smiles),
        "score_mode": score_mode,
        "policy": policy,
    }
    output_path = workspace / "results" / METRICS_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return output_path


def _resolve_harness_id(run_dir: Path) -> str:
    best_harness = run_dir / "outer" / "best_harness.json"
    if best_harness.is_file():
        payload = json.loads(best_harness.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("harness_id"):
            return str(payload["harness_id"])
    leaderboard = run_dir / "outer" / "leaderboard.json"
    if leaderboard.is_file():
        payload = json.loads(leaderboard.read_text(encoding="utf-8"))
        best_id = payload.get("best_harness_id")
        if best_id:
            return str(best_id)
    return "fixed_default"


def _total_runtime(run_dir: Path, metrics: Any) -> float:
    runtime_dir = run_dir / "logs" / "runtime"
    if runtime_dir.is_dir():
        total = 0.0
        for path in runtime_dir.glob("*_meta.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                total += float(payload.get("duration", 0.0))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        if total > 0.0:
            return total
    if metrics.num_trials and metrics.avg_runtime:
        return float(metrics.avg_runtime) * int(metrics.num_trials)
    return float(metrics.avg_runtime or 0.0)
