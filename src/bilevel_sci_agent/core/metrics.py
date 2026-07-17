"""Aggregate experiment metrics for inner/outer bilevel runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from bilevel_sci_agent.core.failure_analyzer import FailureAnalyzer
from bilevel_sci_agent.core.llm_client import LLMCallRecord
from bilevel_sci_agent.core.runtime import ExecutionResult
from bilevel_sci_agent.core.schema import TaskSpec
from bilevel_sci_agent.memory.state_store import InnerLoopRecord, StateStore, TrialKind


class CostConfig(BaseModel):
    """Token cost model for ``cost_estimate``."""

    dollars_per_1k_tokens: float = Field(default=0.002, ge=0.0)
    currency: str = "USD"


class RunMetrics(BaseModel):
    """Summary metrics for one experiment run."""

    best_score: float | None = None
    mean_score: float | None = None
    pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    all_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    num_trials: int = Field(default=0, ge=0)
    num_success: int = Field(default=0, ge=0)
    num_failures: int = Field(default=0, ge=0)
    failure_type_distribution: dict[str, int] = Field(default_factory=dict)
    cost_estimate: float = Field(default=0.0, ge=0.0)
    cost_currency: str = "USD"
    cost_tokens: int = Field(default=0, ge=0)
    cost_estimated: bool = False
    avg_runtime: float = Field(default=0.0, ge=0.0)
    improvement_over_baseline: float | None = None
    baseline_score: float | None = None
    harness_gain: float | None = None
    harness_evaluations: int = Field(default=0, ge=0)
    mode: str = "inner"

    def to_summary_dict(self) -> dict[str, Any]:
        """Flat dict suitable for JSON export."""
        return self.model_dump(mode="json")


class MetricsCollector:
    """Compute :class:`RunMetrics` from persisted run artifacts."""

    def __init__(self, cost_config: CostConfig | None = None) -> None:
        self.cost_config = cost_config or CostConfig()
        self.failure_analyzer = FailureAnalyzer()

    def compute(
        self,
        inner_records: list[InnerLoopRecord],
        *,
        baseline_score: float | None = None,
        harness_evaluations: list[dict[str, Any]] | None = None,
        llm_calls: list[LLMCallRecord] | None = None,
        runtime_durations: list[float] | None = None,
        trial_groups: list[list[InnerLoopRecord]] | None = None,
        mode: str = "inner",
    ) -> RunMetrics:
        """Compute metrics from in-memory records."""
        scores = _collect_scores(inner_records)
        best_score = max(scores) if scores else None
        mean_score = sum(scores) / len(scores) if scores else None
        num_trials = len(inner_records)
        num_success = sum(1 for record in inner_records if _trial_passed(record))
        num_failures = num_trials - num_success

        failure_summary = self.failure_analyzer.summarize(inner_records)
        pass_rate = (num_success / num_trials) if num_trials else 0.0
        all_pass_rate = _compute_all_pass_rate(trial_groups or [inner_records])

        cost_tokens, cost_estimated = _sum_tokens(llm_calls or [])
        cost_estimate = (cost_tokens / 1000.0) * self.cost_config.dollars_per_1k_tokens

        durations = runtime_durations if runtime_durations is not None else _durations_from_records(inner_records)
        avg_runtime = sum(durations) / len(durations) if durations else 0.0

        improvement = None
        if baseline_score is not None and best_score is not None:
            improvement = best_score - baseline_score

        harness_gain = _compute_harness_gain(harness_evaluations, mode=mode)

        return RunMetrics(
            best_score=best_score,
            mean_score=mean_score,
            pass_rate=pass_rate,
            all_pass_rate=all_pass_rate,
            num_trials=num_trials,
            num_success=num_success,
            num_failures=num_failures,
            failure_type_distribution=dict(failure_summary.by_category),
            cost_estimate=round(cost_estimate, 6),
            cost_currency=self.cost_config.currency,
            cost_tokens=cost_tokens,
            cost_estimated=cost_estimated,
            avg_runtime=avg_runtime,
            improvement_over_baseline=improvement,
            baseline_score=baseline_score,
            harness_gain=harness_gain,
            harness_evaluations=len(harness_evaluations or []),
            mode=mode,
        )

    def compute_from_run_dir(self, run_dir: Path | str) -> RunMetrics:
        """Load artifacts under ``run_dir`` and compute metrics."""
        root = Path(run_dir).resolve()
        config = _load_run_config(root)
        mode = str(config.get("mode", "inner"))
        inner_records = _load_inner_records(root)
        trial_groups = _load_trial_groups(root)
        harness_evaluations = _load_harness_evaluations(root)
        llm_calls = _load_llm_calls(root)
        runtime_durations = _load_runtime_durations(root)
        baseline_score = _resolve_baseline_score(root, config, inner_records)

        return self.compute(
            inner_records,
            baseline_score=baseline_score,
            harness_evaluations=harness_evaluations,
            llm_calls=llm_calls,
            runtime_durations=runtime_durations,
            trial_groups=trial_groups,
            mode=mode,
        )

    def write_json(self, run_dir: Path | str, path: Path | str | None = None) -> Path:
        """Compute metrics and persist them as JSON."""
        root = Path(run_dir).resolve()
        metrics = self.compute_from_run_dir(root)
        out = Path(path).resolve() if path is not None else root / "metrics.json"
        out.write_text(
            json.dumps(metrics.to_summary_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out


def _trial_passed(record: InnerLoopRecord) -> bool:
    return bool(record.verification and record.verification.passed)


def _collect_scores(records: list[InnerLoopRecord]) -> list[float]:
    scores: list[float] = []
    for record in records:
        if record.verification is not None:
            scores.append(float(record.verification.score))
    return scores


def _compute_all_pass_rate(groups: list[list[InnerLoopRecord]]) -> float:
    """Fraction of trial groups where every trial passed verification."""
    nonempty = [group for group in groups if group]
    if not nonempty:
        return 0.0
    passed_groups = 0
    for group in nonempty:
        if all(_trial_passed(record) for record in group):
            passed_groups += 1
    return passed_groups / len(nonempty)


def _compute_harness_gain(
    harness_evaluations: list[dict[str, Any]] | None,
    *,
    mode: str,
) -> float | None:
    """Measure outer-loop harness improvement: best harness score minus baseline harness."""
    if mode != "bilevel":
        return None
    if not harness_evaluations:
        return 0.0
    scores = [float(item.get("best_score", 0.0)) for item in harness_evaluations]
    if not scores:
        return 0.0
    return round(max(scores) - scores[0], 6)


def _sum_tokens(calls: list[LLMCallRecord]) -> tuple[int, bool]:
    total = 0
    estimated = False
    for call in calls:
        usage = call.metadata.get("usage") if call.metadata else None
        if isinstance(usage, dict):
            prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            total += prompt + completion
        else:
            estimated = True
            prompt_text = "".join(message.content for message in call.messages)
            total += max(1, len(prompt_text) // 4)
            total += max(0, len(call.response) // 4)
    return total, estimated


def _durations_from_records(records: list[InnerLoopRecord]) -> list[float]:
    durations: list[float] = []
    for record in records:
        duration = record.result.metrics.get("duration")
        if duration is not None:
            durations.append(float(duration))
    return durations


def _load_run_config(run_dir: Path) -> dict[str, Any]:
    yaml_path = run_dir / "config.yaml"
    if yaml_path.is_file():
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    json_path = run_dir / "config.json"
    if json_path.is_file():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    return {"run_id": run_dir.name, "mode": "inner"}


def _read_jsonl(path: Path) -> list[InnerLoopRecord]:
    if not path.is_file():
        return []
    records: list[InnerLoopRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        records.append(InnerLoopRecord.model_validate(json.loads(text)))
    return records


def _load_inner_records(run_dir: Path) -> list[InnerLoopRecord]:
    records = _read_jsonl(run_dir / "inner_trials.jsonl")
    if records:
        return records
    records = StateStore(run_dir).list_trials(kind=TrialKind.INNER)  # type: ignore[assignment]
    if records:
        return records
    grouped = _load_trial_groups(run_dir)
    merged: list[InnerLoopRecord] = []
    for group in grouped:
        merged.extend(group)
    merged.sort(key=lambda record: record.timestamp)
    return merged


def _load_trial_groups(run_dir: Path) -> list[list[InnerLoopRecord]]:
    groups: list[list[InnerLoopRecord]] = []
    root_records = StateStore(run_dir).list_trials(kind=TrialKind.INNER)  # type: ignore[assignment]
    if root_records:
        groups.append(list(root_records))

    outer_dir = run_dir / "outer"
    if outer_dir.is_dir():
        for harness_dir in sorted(outer_dir.glob("harness_*")):
            harness_records = StateStore(harness_dir).list_trials(kind=TrialKind.INNER)  # type: ignore[assignment]
            if harness_records:
                groups.append(list(harness_records))
    if not groups:
        flat = _read_jsonl(run_dir / "inner_trials.jsonl")
        if flat:
            groups.append(flat)
    return groups


def _load_harness_evaluations(run_dir: Path) -> list[dict[str, Any]]:
    leaderboard_path = run_dir / "outer" / "leaderboard.json"
    if not leaderboard_path.is_file():
        return []
    payload = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    evaluations = payload.get("evaluations")
    if isinstance(evaluations, list):
        return evaluations
    return []


def _load_llm_calls(run_dir: Path) -> list[LLMCallRecord]:
    records: list[LLMCallRecord] = []
    for path in (run_dir / "logs" / "llm_calls.jsonl", run_dir / "llm_raw" / "calls.jsonl"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                records.append(LLMCallRecord.model_validate(json.loads(text)))
            except Exception:
                continue
    return records


def _load_runtime_durations(run_dir: Path) -> list[float]:
    runtime_dir = run_dir / "logs" / "runtime"
    if not runtime_dir.is_dir():
        return []
    durations: list[float] = []
    for path in sorted(runtime_dir.glob("*_meta.json")):
        try:
            result = ExecutionResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
        durations.append(float(result.duration))
    return durations


def _resolve_baseline_score(
    run_dir: Path,
    config: dict[str, Any],
    inner_records: list[InnerLoopRecord],
) -> float | None:
    explicit = config.get("baseline_score")
    if explicit is not None:
        return float(explicit)

    task = _load_task_spec(run_dir, config, inner_records)
    if task is None:
        return None
    return compute_task_baseline_score(task)


def _load_task_spec(
    run_dir: Path,
    config: dict[str, Any],
    inner_records: list[InnerLoopRecord],
) -> TaskSpec | None:
    from bilevel_sci_agent.benchmark.toy_molecule import ToyMoleculeBenchmark

    aliases = {
        "toy_mol_001": "toy_molecule_default",
        "default": "toy_molecule_default",
    }
    task_ref = config.get("task")
    task_id: str | None = None
    if isinstance(task_ref, dict):
        task_id = str(task_ref.get("task_id") or task_ref.get("alias") or "")
    elif task_ref:
        task_id = aliases.get(str(task_ref), str(task_ref))
    if inner_records and not task_id:
        task_id = inner_records[0].result.task_id

    if task_id:
        try:
            benchmark = ToyMoleculeBenchmark(runs_root=run_dir / "workspaces")
            return benchmark.load_task(task_id)
        except FileNotFoundError:
            pass

    manifest = _find_task_manifest(run_dir)
    if manifest and task_id:
        return TaskSpec(
            task_id=str(manifest.get("task_id", task_id)),
            task_name=str(manifest.get("task_name", task_id)),
            domain="unknown",
            objective=str(manifest.get("objective", "")),
            constraints=list(manifest.get("constraints", [])),
            input_files=[],
            output_dir=Path(str(manifest.get("workspace", run_dir))),
            metadata={},
        )
    return None


def _find_task_manifest(run_dir: Path) -> dict[str, Any] | None:
    workspaces = run_dir / "workspaces"
    if not workspaces.is_dir():
        return None
    for path in sorted(workspaces.rglob("task_manifest.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw["workspace"] = str(path.parent)
                return raw
        except json.JSONDecodeError:
            continue
    return None


def compute_task_baseline_score(task: TaskSpec) -> float | None:
    """Compute baseline score for supported benchmarks (first-candidate policy)."""
    candidates = task.metadata.get("candidates")
    if not candidates:
        return None
    mode = str(task.metadata.get("score_mode", "mock_qed"))
    from bilevel_sci_agent.verifiers.toy_molecule_verifier import score_smiles

    return float(score_smiles(str(candidates[0]), mode=mode))
