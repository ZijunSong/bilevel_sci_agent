"""Generate human-readable run summaries from persisted experiment artifacts."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from bilevel_sci_agent.core.failure_analyzer import FailureAnalyzer
from bilevel_sci_agent.core.llm_client import LLMCallRecord
from bilevel_sci_agent.core.runtime import ExecutionResult
from bilevel_sci_agent.core.schema import OuterLoopProposal
from bilevel_sci_agent.memory.state_store import (
    BestTrialResult,
    InnerLoopRecord,
    OuterLoopRecord,
    StateStore,
    TrialKind,
)


class TokenUsageStats(BaseModel):
    """Aggregated LLM token usage (exact or estimated)."""

    total_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False
    by_provider: dict[str, int] = Field(default_factory=dict)


class RuntimeStats(BaseModel):
    """Aggregated command execution statistics."""

    total_executions: int = 0
    successful: int = 0
    failed: int = 0
    total_duration_seconds: float = 0.0
    avg_duration_seconds: float = 0.0
    max_duration_seconds: float = 0.0


class SummaryReporter:
    """Build ``summary.md`` from a completed run directory."""

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir).resolve()

    def write(self, path: Path | str | None = None) -> Path:
        """Render and persist the summary report."""
        out = Path(path).resolve() if path is not None else self.run_dir / "summary.md"
        out.write_text(self.render(), encoding="utf-8")
        return out

    def render(self) -> str:
        config = self._load_config()
        inner_records = self._load_inner_records()
        outer_records = self._load_outer_records()
        best = self._load_best_result(inner_records)
        task_info = self._load_task_info(config, inner_records)
        failure_summary = FailureAnalyzer().summarize(inner_records)
        token_stats = self._collect_token_stats()
        runtime_stats = self._collect_runtime_stats()
        harness_changes = self._collect_harness_changes(outer_records)
        score_curve = self._build_score_curve(inner_records)
        best_output = self._format_best_output(best)
        repro_command = self._build_repro_command(config)

        run_id = str(config.get("run_id", self.run_dir.name))
        mode = str(config.get("mode", "unknown"))
        task_name = str(config.get("task", task_info.get("task_id", "unknown")))

        sections = [
            self._section_header(run_id, mode, task_name),
            self._section_task(task_info, config),
            self._section_best(best),
            self._section_best_output(best_output),
            self._section_score_curve(score_curve),
            self._section_harness_changes(harness_changes, mode),
            self._section_failures(failure_summary),
            self._section_tokens(token_stats),
            self._section_runtime(runtime_stats),
            self._section_repro(repro_command),
        ]
        return "\n".join(sections).rstrip() + "\n"

    def _load_config(self) -> dict[str, Any]:
        yaml_path = self.run_dir / "config.yaml"
        if yaml_path.is_file():
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        json_path = self.run_dir / "config.json"
        if json_path.is_file():
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        return {"run_id": self.run_dir.name}

    def _load_inner_records(self) -> list[InnerLoopRecord]:
        records = _read_jsonl(self.run_dir / "inner_trials.jsonl", InnerLoopRecord)
        if records:
            return records
        return _collect_inner_records(self.run_dir)

    def _load_outer_records(self) -> list[OuterLoopRecord]:
        records = _read_jsonl(self.run_dir / "outer_trials.jsonl", OuterLoopRecord)
        if records:
            return records
        outer_meta = self.run_dir / "outer_meta"
        if outer_meta.is_dir():
            return StateStore(outer_meta).list_trials(kind=TrialKind.OUTER)  # type: ignore[return-value]
        return StateStore(self.run_dir).list_trials(kind=TrialKind.OUTER)  # type: ignore[return-value]

    def _load_best_result(self, inner_records: list[InnerLoopRecord]) -> dict[str, Any] | None:
        best_path = self.run_dir / "best_result.json"
        if best_path.is_file():
            payload = json.loads(best_path.read_text(encoding="utf-8"))
            if payload.get("best") is None and "score" not in payload:
                return None
            return payload
        best = _best_from_records(inner_records)
        if best is None:
            return None
        return {
            "trial_index": best.trial_index,
            "score": best.score,
            "passed": best.passed,
            "result": best.result.model_dump(mode="json"),
            "verification": best.verification.model_dump(mode="json") if best.verification else None,
        }

    def _load_task_info(
        self,
        config: dict[str, Any],
        inner_records: list[InnerLoopRecord],
    ) -> dict[str, Any]:
        info: dict[str, Any] = {}
        task_ref = config.get("task")
        if isinstance(task_ref, dict):
            info.update({k: v for k, v in task_ref.items() if k != "metadata"})
            if task_ref.get("metadata"):
                info.setdefault("score_mode", task_ref["metadata"].get("score_mode"))
                info.setdefault("pass_threshold", task_ref["metadata"].get("pass_threshold"))
                info.setdefault("target_score", task_ref["metadata"].get("target_score"))
            info["task"] = task_ref.get("alias") or task_ref.get("task_id")
        else:
            info["task"] = task_ref
        info["mode"] = config.get("mode")
        manifest = self._find_task_manifest()
        if manifest is not None:
            info.update(manifest)

        if inner_records:
            first = inner_records[0]
            info.setdefault("task_id", first.result.task_id)
            if first.proposal and first.proposal.rationale:
                info.setdefault("last_proposal_rationale", first.proposal.rationale)

        benchmark_path = _find_benchmark_task_file(task_ref if task_ref is not None else config.get("task"))
        if benchmark_path is not None:
            raw = json.loads(benchmark_path.read_text(encoding="utf-8"))
            for key in (
                "task_id",
                "task_name",
                "domain",
                "objective",
                "description",
                "constraints",
                "target_score",
                "pass_threshold",
                "score_mode",
            ):
                info.setdefault(key, raw.get(key))
        return info

    def _find_task_manifest(self) -> dict[str, Any] | None:
        workspaces = self.run_dir / "workspaces"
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

    def _collect_harness_changes(
        self,
        outer_records: list[OuterLoopRecord],
    ) -> list[dict[str, Any]]:
        changes: list[dict[str, Any]] = []
        registry_dir = self.run_dir / "outer" / "harness_registry" / "versions"
        version_lookup: dict[str, dict[str, Any]] = {}
        if registry_dir.is_dir():
            for path in sorted(registry_dir.glob("*.json")):
                try:
                    version_lookup[path.stem] = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue

        leaderboard_path = self.run_dir / "outer" / "leaderboard.json"
        if leaderboard_path.is_file():
            leaderboard = json.loads(leaderboard_path.read_text(encoding="utf-8"))
            for item in leaderboard.get("evaluations", []):
                harness = item.get("harness") or {}
                hid = harness.get("harness_id", "?")
                changes.append(
                    {
                        "harness_id": hid,
                        "parent_id": version_lookup.get(hid, {}).get("parent_id"),
                        "best_score": item.get("best_score"),
                        "passed": item.get("passed"),
                        "inner_trials": item.get("inner_trials"),
                        "change_reason": version_lookup.get(hid, {}).get("change_reason"),
                        "max_retries": harness.get("max_retries"),
                        "max_inner_iters": (harness.get("env") or {}).get("max_iterations"),
                    }
                )

        for record in outer_records:
            proposal: OuterLoopProposal = record.proposal
            changes.append(
                {
                    "outer_trial": record.trial_index,
                    "proposal_id": proposal.proposal_id,
                    "parent_id": proposal.parent_id,
                    "target": proposal.target,
                    "harness_updates": proposal.harness_updates,
                    "rationale": proposal.rationale,
                    "failure_reason": record.failure_reason,
                    "timestamp": record.timestamp.isoformat(),
                }
            )
        return changes

    def _collect_token_stats(self) -> TokenUsageStats:
        calls = self._load_llm_calls()
        stats = TokenUsageStats(total_calls=len(calls))
        if not calls:
            return stats

        estimated = False
        for call in calls:
            usage = call.metadata.get("usage") if call.metadata else None
            if isinstance(usage, dict):
                prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            else:
                estimated = True
                prompt = _estimate_tokens("".join(m.content for m in call.messages))
                completion = _estimate_tokens(call.response)

            stats.prompt_tokens += prompt
            stats.completion_tokens += completion
            provider = call.provider or "unknown"
            stats.by_provider[provider] = stats.by_provider.get(provider, 0) + prompt + completion

        stats.estimated = estimated
        stats.total_tokens = stats.prompt_tokens + stats.completion_tokens
        return stats

    def _load_llm_calls(self) -> list[LLMCallRecord]:
        candidates = [
            self.run_dir / "logs" / "llm_calls.jsonl",
            self.run_dir / "llm_raw" / "calls.jsonl",
        ]
        records: list[LLMCallRecord] = []
        for path in candidates:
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
        if records:
            return records

        responses_dir = self.run_dir / "responses"
        if responses_dir.is_dir():
            for path in sorted(responses_dir.glob("*_response.json")):
                try:
                    records.append(LLMCallRecord.model_validate(json.loads(path.read_text(encoding="utf-8"))))
                except Exception:
                    continue
        return records

    def _collect_runtime_stats(self) -> RuntimeStats:
        logs_dir = self.run_dir / "logs" / "runtime"
        stats = RuntimeStats()
        if not logs_dir.is_dir():
            inner_records = self._load_inner_records()
            durations = [
                float(record.result.metrics.get("duration", 0.0))
                for record in inner_records
                if record.result.metrics.get("duration") is not None
            ]
            if durations:
                stats.total_executions = len(durations)
                stats.successful = sum(1 for r in inner_records if r.result.success)
                stats.failed = stats.total_executions - stats.successful
                stats.total_duration_seconds = sum(durations)
                stats.avg_duration_seconds = stats.total_duration_seconds / len(durations)
                stats.max_duration_seconds = max(durations)
            return stats

        durations: list[float] = []
        for path in sorted(logs_dir.glob("*_meta.json")):
            try:
                result = ExecutionResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            stats.total_executions += 1
            if result.success:
                stats.successful += 1
            else:
                stats.failed += 1
            durations.append(result.duration)

        if durations:
            stats.total_duration_seconds = sum(durations)
            stats.avg_duration_seconds = stats.total_duration_seconds / len(durations)
            stats.max_duration_seconds = max(durations)
        return stats

    @staticmethod
    def _build_score_curve(inner_records: list[InnerLoopRecord]) -> list[dict[str, Any]]:
        curve: list[dict[str, Any]] = []
        best_so_far: float | None = None
        for idx, record in enumerate(inner_records):
            score = record.verification.score if record.verification else None
            passed = record.verification.passed if record.verification else False
            if score is not None and (best_so_far is None or score > best_so_far):
                best_so_far = score
            curve.append(
                {
                    "step": idx,
                    "trial_index": record.trial_index,
                    "score": score,
                    "passed": passed,
                    "best_so_far": best_so_far,
                    "timestamp": record.timestamp.isoformat(),
                }
            )
        return curve

    @staticmethod
    def _format_best_output(best: dict[str, Any] | None) -> dict[str, Any]:
        if best is None:
            return {}
        verification = best.get("verification") or {}
        result = best.get("result") or {}
        metrics = verification.get("metrics") or {}
        output_dir = result.get("output_dir")
        metrics_path = None
        if output_dir:
            candidate = Path(str(output_dir)) / "metrics.json"
            if candidate.is_file():
                metrics_path = str(candidate)
                try:
                    metrics = {**metrics, **json.loads(candidate.read_text(encoding="utf-8"))}
                except json.JSONDecodeError:
                    pass
        return {
            "score": best.get("score"),
            "passed": best.get("passed"),
            "metrics": metrics,
            "output_dir": output_dir,
            "metrics_path": metrics_path,
            "command": result.get("command"),
        }

    @staticmethod
    def _build_repro_command(config: dict[str, Any]) -> str:
        source = config.get("source_config")
        if source:
            return f"{sys.executable} -m bilevel_sci_agent.runners.run --config {source}"

        mode = config.get("mode", "inner")
        task_ref = config.get("task", "toy_mol_001")
        if isinstance(task_ref, dict):
            task = task_ref.get("alias") or task_ref.get("task_id") or "toy_mol_001"
        else:
            task = task_ref
        run_id = config.get("run_id", "YOUR_RUN_ID")
        python = sys.executable
        harness = config.get("harness") or {}
        inner = harness.get("inner_loop", {}) if isinstance(harness, dict) else {}
        outer = harness.get("outer_loop", {}) if isinstance(harness, dict) else {}
        if mode == "bilevel":
            outer_iters = outer.get("max_rounds", config.get("outer_iters", 3))
            inner_iters = inner.get("max_iterations", config.get("inner_iters", 10))
            return (
                f"{python} -m bilevel_sci_agent.runners.run --config configs/experiments/bilevel_toy.yaml "
                f"--run-id {run_id}"
            )
        max_iters = inner.get("max_iterations", config.get("max_iters", 10))
        return (
            f"{python} -m bilevel_sci_agent.runners.run --config configs/experiments/inner_toy.yaml "
            f"--run-id {run_id}"
        )

    def _section_header(self, run_id: str, mode: str, task_name: str) -> str:
        ts = datetime.now(timezone.utc).isoformat()
        return "\n".join(
            [
                f"# Run Summary: `{run_id}`",
                "",
                f"- **Mode:** {mode}",
                f"- **Task:** {task_name}",
                f"- **Run directory:** `{self.run_dir}`",
                f"- **Report generated (UTC):** {ts}",
            ]
        )

    @staticmethod
    def _section_task(task_info: dict[str, Any], config: dict[str, Any]) -> str:
        lines = ["", "## Task Information", ""]
        fields = [
            ("Task ID", task_info.get("task_id")),
            ("Task name", task_info.get("task_name")),
            ("Domain", task_info.get("domain")),
            ("Objective", task_info.get("objective")),
            ("Description", task_info.get("description")),
            ("Score mode", task_info.get("score_mode")),
            ("Pass threshold", task_info.get("pass_threshold")),
            ("Target score", task_info.get("target_score")),
            ("Configured max iters", config.get("max_iters") or config.get("inner_iters")),
            ("Workspace", task_info.get("workspace")),
        ]
        for label, value in fields:
            if value is not None and value != "":
                lines.append(f"- **{label}:** {value}")
        constraints = task_info.get("constraints")
        if constraints:
            lines.append(f"- **Constraints:** {', '.join(map(str, constraints))}")
        return "\n".join(lines)

    @staticmethod
    def _section_best(best: dict[str, Any] | None) -> str:
        lines = ["", "## Best Score", ""]
        if best is None:
            lines.append("_No best result recorded._")
            return "\n".join(lines)
        lines.extend(
            [
                f"- **Score:** {best.get('score', 0.0):.4f}",
                f"- **Passed:** {best.get('passed')}",
                f"- **Trial index:** {best.get('trial_index')}",
            ]
        )
        verification = best.get("verification") or {}
        if verification.get("feedback"):
            lines.append(f"- **Feedback:** {verification['feedback']}")
        return "\n".join(lines)

    @staticmethod
    def _section_best_output(best_output: dict[str, Any]) -> str:
        lines = ["", "## Best Output", ""]
        if not best_output:
            lines.append("_No output artifacts available._")
            return "\n".join(lines)
        metrics = best_output.get("metrics") or {}
        if metrics:
            lines.append("```json")
            lines.append(json.dumps(metrics, indent=2, ensure_ascii=False))
            lines.append("```")
        if best_output.get("metrics_path"):
            lines.append(f"- **Metrics file:** `{best_output['metrics_path']}`")
        if best_output.get("output_dir"):
            lines.append(f"- **Output directory:** `{best_output['output_dir']}`")
        return "\n".join(lines)

    @staticmethod
    def _section_score_curve(curve: list[dict[str, Any]]) -> str:
        lines = ["", "## Inner Loop Score Curve", ""]
        if not curve:
            lines.append("_No inner-loop trials recorded._")
            return "\n".join(lines)

        lines.extend(["| Step | Trial | Score | Passed | Best so far |", "| ---: | ---: | ---: | :---: | ---: |"])
        for point in curve:
            score = point["score"]
            score_text = f"{score:.4f}" if score is not None else "—"
            best_text = f"{point['best_so_far']:.4f}" if point["best_so_far"] is not None else "—"
            passed = "yes" if point["passed"] else "no"
            lines.append(
                f"| {point['step']} | {point['trial_index']} | {score_text} | {passed} | {best_text} |"
            )

        scores = [p["score"] for p in curve if p["score"] is not None]
        if scores:
            lines.extend(["", f"```text", _ascii_sparkline(scores), "```"])
        return "\n".join(lines)

    @staticmethod
    def _section_harness_changes(changes: list[dict[str, Any]], mode: str) -> str:
        lines = ["", "## Outer Loop Harness Changes", ""]
        if mode != "bilevel":
            lines.append("_Inner-only run; no outer-loop harness evolution._")
            return "\n".join(lines)
        if not changes:
            lines.append("_No harness changes recorded._")
            return "\n".join(lines)

        eval_rows = [c for c in changes if "best_score" in c]
        proposal_rows = [c for c in changes if "proposal_id" in c]

        if eval_rows:
            lines.extend(
                [
                    "### Harness evaluations",
                    "",
                    "| Harness | Parent | Best score | Passed | Inner trials | Max retries | Max inner iters |",
                    "| --- | --- | ---: | :---: | ---: | ---: | ---: |",
                ]
            )
            for row in eval_rows:
                lines.append(
                    "| {harness_id} | {parent_id} | {best_score:.4f} | {passed} | {inner_trials} | {max_retries} | {max_inner_iters} |".format(
                        harness_id=row.get("harness_id", "—"),
                        parent_id=row.get("parent_id") or "—",
                        best_score=float(row.get("best_score") or 0.0),
                        passed="yes" if row.get("passed") else "no",
                        inner_trials=row.get("inner_trials", "—"),
                        max_retries=row.get("max_retries", "—"),
                        max_inner_iters=row.get("max_inner_iters", "—"),
                    )
                )

        if proposal_rows:
            lines.extend(["", "### Outer proposals", ""])
            for row in proposal_rows:
                lines.append(f"- **Trial {row.get('outer_trial')}** (`{row.get('proposal_id')}`)")
                if row.get("rationale"):
                    lines.append(f"  - Rationale: {row['rationale']}")
                if row.get("harness_updates"):
                    lines.append(f"  - Updates: `{row['harness_updates']}`")
                if row.get("failure_reason"):
                    lines.append(f"  - Outcome: {row['failure_reason']}")
        return "\n".join(lines)

    @staticmethod
    def _section_failures(failure_summary: Any) -> str:
        lines = ["", "## Failure Statistics", ""]
        if failure_summary.failed_trials == 0:
            lines.append("No failures recorded.")
            return "\n".join(lines)
        lines.extend(
            [
                f"- **Failed trials:** {failure_summary.failed_trials} / {failure_summary.total_trials}",
                f"- **By category:** `{failure_summary.by_category}`",
                f"- **By origin:** `{failure_summary.by_origin}`",
            ]
        )
        if failure_summary.reports:
            lines.extend(["", "| Category | Origin | Evidence |", "| --- | --- | --- |"])
            for report in failure_summary.reports[:10]:
                evidence = (report.evidence or "").replace("|", "\\|")[:120]
                lines.append(f"| {report.category.value} | {report.origin.value} | {evidence} |")
        return "\n".join(lines)

    @staticmethod
    def _section_tokens(stats: TokenUsageStats) -> str:
        lines = ["", "## Token Usage", ""]
        if stats.total_calls == 0:
            lines.append("_No LLM calls logged for this run._")
            return "\n".join(lines)
        note = " (estimated from text length)" if stats.estimated else ""
        lines.extend(
            [
                f"- **LLM calls:** {stats.total_calls}",
                f"- **Prompt tokens{note}:** {stats.prompt_tokens}",
                f"- **Completion tokens{note}:** {stats.completion_tokens}",
                f"- **Total tokens{note}:** {stats.total_tokens}",
            ]
        )
        if stats.by_provider:
            lines.append(f"- **By provider:** `{stats.by_provider}`")
        return "\n".join(lines)

    @staticmethod
    def _section_runtime(stats: RuntimeStats) -> str:
        lines = ["", "## Runtime Statistics", ""]
        if stats.total_executions == 0:
            lines.append("_No runtime execution logs found._")
            return "\n".join(lines)
        lines.extend(
            [
                f"- **Executions:** {stats.total_executions}",
                f"- **Successful:** {stats.successful}",
                f"- **Failed:** {stats.failed}",
                f"- **Total duration:** {stats.total_duration_seconds:.3f}s",
                f"- **Average duration:** {stats.avg_duration_seconds:.3f}s",
                f"- **Max duration:** {stats.max_duration_seconds:.3f}s",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _section_repro(command: str) -> str:
        return "\n".join(
            [
                "",
                "## Reproducible Command",
                "",
                "```bash",
                command,
                "```",
            ]
        )


def _collect_inner_records(run_dir: Path) -> list[InnerLoopRecord]:
    records: list[InnerLoopRecord] = []
    records.extend(StateStore(run_dir).list_trials(kind=TrialKind.INNER))  # type: ignore[arg-type]
    outer_dir = run_dir / "outer"
    if outer_dir.is_dir():
        for harness_dir in sorted(outer_dir.glob("harness_*")):
            records.extend(StateStore(harness_dir).list_trials(kind=TrialKind.INNER))  # type: ignore[arg-type]
    records.sort(key=lambda record: record.timestamp)
    return records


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


def _read_jsonl(path: Path, model: type[InnerLoopRecord] | type[OuterLoopRecord]) -> list[Any]:
    if not path.is_file():
        return []
    records: list[Any] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        records.append(model.model_validate(json.loads(text)))
    return records


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _ascii_sparkline(values: list[float], width: int = 40) -> str:
    if not values:
        return ""
    blocks = "▁▂▃▄▅▆▇█"
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        return blocks[0] * min(len(values), width)
    step = max(1, len(values) // width)
    sampled = values[::step][:width]
    chars = []
    for value in sampled:
        idx = int((value - vmin) / (vmax - vmin) * (len(blocks) - 1))
        chars.append(blocks[idx])
    return "".join(chars)


def _find_benchmark_task_file(task: Any) -> Path | None:
    from bilevel_sci_agent.benchmark.toy_molecule import DATA_DIR

    aliases = {
        "toy_mol_001": "toy_molecule_default",
        "default": "toy_molecule_default",
    }
    if isinstance(task, dict):
        task = task.get("task_id") or task.get("alias")
    if not task:
        return DATA_DIR / "default.json"
    task_id = aliases.get(str(task), str(task))
    candidate = DATA_DIR / f"{task_id}.json"
    if candidate.is_file():
        return candidate
    default = DATA_DIR / "default.json"
    return default if default.is_file() else None
