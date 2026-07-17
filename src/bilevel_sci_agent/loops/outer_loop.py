"""Outer-loop meta optimization over inner-loop harness configurations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from bilevel_sci_agent.core.harness import HarnessRegistry, HarnessVersion
from bilevel_sci_agent.core.search_space import SearchSpaceManager, SearchSpaceViolation, encode_search_space
from bilevel_sci_agent.core.llm_client import LLMClient
from bilevel_sci_agent.core.patcher import CodePatcher
from bilevel_sci_agent.core.prompts import PromptTemplates, build_prompt_context
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import (
    HarnessConfig,
    LoopPhase,
    LoopState,
    OuterLoopProposal,
    TaskSpec,
    _utc_now,
)
from bilevel_sci_agent.loops.inner_loop import InnerLoop, InnerLoopConfig
from bilevel_sci_agent.memory.state_store import StateStore
from bilevel_sci_agent.verifiers.base import BaseVerifier


class OuterLoopConfig(BaseModel):
    """Configuration for outer-loop harness search."""

    max_rounds: int = Field(default=3, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)
    compare_require_passed: bool = False


class HarnessEvaluation(BaseModel):
    """Performance summary for one harness configuration."""

    harness: HarnessConfig
    run_dir: Path
    best_score: float = 0.0
    passed: bool = False
    failure_patterns: dict[str, Any] = Field(default_factory=dict)
    inner_trials: int = 0


OuterProposalFn = Callable[
    [TaskSpec, HarnessConfig, dict[str, Any], list[HarnessEvaluation]],
    OuterLoopProposal,
]


class OuterLoopStopReason(BaseModel):
    reason: str
    round_index: int
    best_score: float | None = None


class OuterLoop:
    """Optimize inner-loop search mechanisms via harness-level changes."""

    FORBIDDEN_PATCH_TARGETS = (
        "verifiers/",
        "benchmark/data/",
        "configs/task_ground_truth/",
        "toy_molecule_verifier.py",
    )

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        verifier: BaseVerifier,
        executor: RuntimeExecutor,
        outer_store: StateStore,
        inner_loop_config: InnerLoopConfig | None = None,
        outer_config: OuterLoopConfig | None = None,
        patcher: CodePatcher | None = None,
        outer_proposal_fn: OuterProposalFn | None = None,
        inner_proposal_fn: Callable | None = None,
        harness_registry: HarnessRegistry | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.verifier = verifier
        self.executor = executor
        self.outer_store = outer_store
        self.inner_loop_config = inner_loop_config or InnerLoopConfig(resume=False)
        self.outer_config = outer_config or OuterLoopConfig()
        self.patcher = patcher or CodePatcher()
        self.outer_proposal_fn = outer_proposal_fn
        self.inner_proposal_fn = inner_proposal_fn
        self.harness_registry = harness_registry

    def run(self, task: TaskSpec, base_harness: HarnessConfig) -> HarnessConfig:
        outer_dir = self._outer_dir(task, base_harness)
        outer_dir.mkdir(parents=True, exist_ok=True)
        registry = self.harness_registry or HarnessRegistry(outer_dir / "harness_registry")
        base_version = registry.get_or_create_from_config(
            task.task_id,
            base_harness,
            change_reason="outer baseline",
        )
        base_harness = base_version.to_harness_config()

        evaluations: list[HarnessEvaluation] = []
        champion = HarnessEvaluation(
            harness=base_harness,
            run_dir=outer_dir / f"harness_{base_harness.harness_id}",
        )
        champion_eval = self._evaluate_harness(task, champion.harness, champion.run_dir)
        evaluations.append(champion_eval)
        best = champion_eval

        for round_index in range(1, self.outer_config.max_rounds):
            traces = [self._trace_summary(item) for item in evaluations]
            failure_patterns = self._aggregate_failure_patterns(evaluations)
            proposal = self._propose_outer_change(
                task,
                best.harness,
                failure_patterns,
                evaluations,
                round_index,
            )
            self._save_outer_proposal(outer_dir, proposal)
            candidate_version = self._apply_outer_proposal(
                task,
                best.harness,
                proposal,
                outer_dir,
                round_index,
                registry,
            )
            candidate_harness = candidate_version.to_harness_config()
            candidate_dir = outer_dir / f"harness_{candidate_harness.harness_id}"
            candidate_eval = self._evaluate_harness(task, candidate_harness, candidate_dir)
            evaluations.append(candidate_eval)

            loop_state = LoopState(
                task_id=task.task_id,
                phase=LoopPhase.OUTER,
                iteration=round_index,
                current_proposal_id=proposal.proposal_id,
            )
            self.outer_store.append_outer_result(
                proposal,
                loop_state=loop_state,
                failure_reason=None if self._is_better(candidate_eval, best) else "Candidate did not beat champion",
            )

            if self._is_better(candidate_eval, best):
                best = candidate_eval
                registry.save(
                    candidate_version,
                    active=True,
                )
            self._write_leaderboard(outer_dir, evaluations, best)

        active = registry.get_active(task.task_id) or registry.get_required(best.harness.harness_id)
        self._write_best_harness(outer_dir, active.to_harness_config())
        self._write_best_harness_version(outer_dir, active)
        return active.to_harness_config()

    def _evaluate_harness(
        self,
        task: TaskSpec,
        harness: HarnessConfig,
        run_dir: Path,
    ) -> HarnessEvaluation:
        run_dir.mkdir(parents=True, exist_ok=True)
        inner_store, _ = StateStore.resume_or_create(run_dir, task_id=task.task_id)
        inner = InnerLoop(
            llm_client=self.llm_client,
            verifier=self.verifier,
            executor=self.executor,
            state_store=inner_store,
            config=self._inner_config_for_harness(harness),
            proposal_fn=self.inner_proposal_fn,
            patcher=self.patcher,
        )
        inner.run(task, harness)
        trace = inner_store.export_trace()
        best = inner_store.get_best_result(require_passed=self.outer_config.compare_require_passed)
        failure_patterns = self._analyze_failure_patterns(trace.model_dump(mode="json"))
        return HarnessEvaluation(
            harness=harness,
            run_dir=run_dir,
            best_score=best.score if best else 0.0,
            passed=bool(best and best.passed),
            failure_patterns=failure_patterns,
            inner_trials=len(trace.inner_trials),
        )

    def _propose_outer_change(
        self,
        task: TaskSpec,
        current_harness: HarnessConfig,
        failure_patterns: dict[str, Any],
        evaluations: list[HarnessEvaluation],
        round_index: int,
    ) -> OuterLoopProposal:
        if self.outer_proposal_fn is not None:
            return self.outer_proposal_fn(task, current_harness, failure_patterns, evaluations)

        best_summary = {
            "harness_id": current_harness.harness_id,
            "best_score": evaluations[-1].best_score if evaluations else 0.0,
            "passed": evaluations[-1].passed if evaluations else False,
        }
        context = build_prompt_context(
            task,
            workspace=str(current_harness.working_dir or task.output_dir),
            best_summary=best_summary,
            allowed_files=[
                "prompt templates",
                "harness configuration",
                "inner-loop runner settings",
                "tool selection policy",
                "memory retrieval strategy",
            ],
        )
        context.inner_loop_summary = {
            "round_index": round_index,
            "failure_patterns": failure_patterns,
            "harness": current_harness.model_dump(mode="json"),
        }
        messages = PromptTemplates.outer_meta_optimization(
            context,
            inner_trace={"evaluations": [item.model_dump(mode="json") for item in evaluations]},
        )
        raw = self.llm_client.generate(
            messages,
            temperature=self.outer_config.temperature,
            max_tokens=self.outer_config.max_tokens,
        )
        return self._parse_outer_proposal(raw, task, parent_id=current_harness.harness_id)

    def _apply_outer_proposal(
        self,
        task: TaskSpec,
        base_harness: HarnessConfig,
        proposal: OuterLoopProposal,
        outer_dir: Path,
        round_index: int,
        registry: HarnessRegistry,
    ) -> HarnessVersion:
        self._validate_outer_proposal(proposal)
        parent = registry.get_required(base_harness.harness_id)
        updates = dict(proposal.harness_updates)
        inner_loop_updates = updates.pop("inner_loop", {})
        updates.update(inner_loop_updates)
        updates = self._apply_search_space_updates(base_harness, updates)

        workspace = Path(task.output_dir).resolve()
        if proposal.code_patch.strip():
            patch_result = self.patcher.apply_patch(proposal.code_patch, workspace)
            if not patch_result.success:
                raise ValueError(patch_result.error_message or "Outer-loop patch failed")

        if proposal.command.strip():
            outer_dir.mkdir(parents=True, exist_ok=True)
            execution = self.executor.run(
                proposal.command,
                cwd=workspace,
                timeout=base_harness.timeout_seconds or 600,
            )
            if not execution.success:
                raise ValueError(execution.error_message or "Outer-loop setup command failed")

        candidate = registry.create_version(
            parent,
            change_reason=proposal.rationale or f"outer round {round_index}",
            updates=updates,
        )
        candidate.metadata = {
            **candidate.metadata,
            "outer_round": str(round_index),
            "outer_proposal_id": proposal.proposal_id,
            "outer_target": proposal.target,
        }
        registry.save(candidate, active=False)
        return candidate

    def _apply_search_space_updates(
        self,
        base_harness: HarnessConfig,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        if "search_space" not in updates:
            return updates
        manager = SearchSpaceManager.from_harness(base_harness)
        merged = manager.apply_outer_updates(updates["search_space"])
        payload = dict(updates)
        payload["search_space"] = encode_search_space(merged)
        return payload

    @staticmethod
    def _validate_outer_proposal(proposal: OuterLoopProposal) -> None:
        combined = f"{proposal.code_patch}\n{proposal.command}\n{json.dumps(proposal.harness_updates)}"
        lowered = combined.lower()
        for blocked in OuterLoop.FORBIDDEN_PATCH_TARGETS:
            if blocked in lowered:
                raise ValueError(f"Outer-loop change targets forbidden path: {blocked}")
        if proposal.target.lower() in {"verifier", "benchmark", "ground_truth", "scoring"}:
            raise ValueError(f"Outer-loop target is forbidden: {proposal.target}")
        if "search_space" in proposal.harness_updates:
            try:
                SearchSpaceManager.default().apply_outer_updates(proposal.harness_updates["search_space"])
            except SearchSpaceViolation as exc:
                raise ValueError(str(exc)) from exc

    def _inner_config_for_harness(self, harness: HarnessConfig) -> InnerLoopConfig:
        config = self.inner_loop_config.model_copy(deep=True)
        env = harness.env
        if "max_iterations" in env:
            config.max_iterations = int(env["max_iterations"])
        elif "max_inner_iters" in env:
            config.max_iterations = int(env["max_inner_iters"])
        if "max_consecutive_failures" in env:
            config.max_consecutive_failures = int(env["max_consecutive_failures"])
        if "score_threshold" in env:
            config.score_threshold = float(env["score_threshold"])
        if "temperature" in env:
            config.temperature = float(env["temperature"])
        if "timeout_seconds" in env:
            config.timeout_seconds = int(env["timeout_seconds"])
        config.resume = False
        return config

    @staticmethod
    def _is_better(candidate: HarnessEvaluation, champion: HarnessEvaluation) -> bool:
        if candidate.passed and not champion.passed:
            return True
        if candidate.passed == champion.passed:
            return candidate.best_score > champion.best_score
        return False

    @staticmethod
    def _analyze_failure_patterns(trace: dict[str, Any]) -> dict[str, Any]:
        inner_trials = trace.get("inner_trials", [])
        failures: list[str] = []
        scores: list[float] = []
        for record in inner_trials:
            verification = record.get("verification") or {}
            score = verification.get("score")
            if score is not None:
                scores.append(float(score))
            reason = record.get("failure_reason")
            if reason:
                failures.append(str(reason))
            elif verification and not verification.get("passed", False):
                failures.append(str(verification.get("feedback") or "verification failed"))

        reason_counts: dict[str, int] = {}
        for reason in failures:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        top_reasons = sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))[:5]
        return {
            "total_trials": len(inner_trials),
            "failure_count": len(failures),
            "top_failure_reasons": [{"reason": r, "count": c} for r, c in top_reasons],
            "average_score": sum(scores) / len(scores) if scores else 0.0,
        }

    @staticmethod
    def _aggregate_failure_patterns(evaluations: list[HarnessEvaluation]) -> dict[str, Any]:
        combined: list[dict[str, Any]] = [item.failure_patterns for item in evaluations]
        total_trials = sum(item.get("total_trials", 0) for item in combined)
        failure_count = sum(item.get("failure_count", 0) for item in combined)
        return {
            "runs": len(evaluations),
            "total_trials": total_trials,
            "failure_count": failure_count,
            "recent_failure_patterns": combined[-3:],
        }

    @staticmethod
    def _trace_summary(evaluation: HarnessEvaluation) -> dict[str, Any]:
        return {
            "harness_id": evaluation.harness.harness_id,
            "best_score": evaluation.best_score,
            "passed": evaluation.passed,
            "inner_trials": evaluation.inner_trials,
            "failure_patterns": evaluation.failure_patterns,
        }

    @staticmethod
    def _parse_outer_proposal(
        raw: str,
        task: TaskSpec,
        *,
        parent_id: str | None,
    ) -> OuterLoopProposal:
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("Outer-loop LLM response must be a JSON object")
        rationale = str(payload.get("rationale", ""))
        expected = str(payload.get("expected_improvement", "")).strip()
        if expected:
            rationale = f"{rationale}\nExpected improvement: {expected}".strip()
        return OuterLoopProposal(
            task_id=task.task_id,
            parent_id=parent_id,
            code_patch=str(payload.get("code_patch", "")),
            command=str(payload.get("command", "")),
            target=str(payload.get("target", "harness")),
            harness_updates=dict(payload.get("harness_updates") or {}),
            rationale=rationale,
        )

    @staticmethod
    def _outer_dir(task: TaskSpec, base_harness: HarnessConfig) -> Path:
        if base_harness.output_dir is not None:
            return Path(base_harness.output_dir).resolve() / "outer"
        return Path(task.output_dir).resolve().parent / "outer"

    @staticmethod
    def _save_outer_proposal(outer_dir: Path, proposal: OuterLoopProposal) -> Path:
        path = outer_dir / "proposals" / f"{proposal.proposal_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(proposal.model_dump_json(indent=2), encoding="utf-8")
        return path

    @staticmethod
    def _write_leaderboard(
        outer_dir: Path,
        evaluations: list[HarnessEvaluation],
        best: HarnessEvaluation,
    ) -> None:
        payload = {
            "best_harness_id": best.harness.harness_id,
            "evaluations": [item.model_dump(mode="json") for item in evaluations],
            "timestamp": _utc_now().isoformat(),
        }
        path = outer_dir / "leaderboard.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _write_best_harness(outer_dir: Path, harness: HarnessConfig) -> None:
        path = outer_dir / "best_harness.json"
        path.write_text(harness.model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def _write_best_harness_version(outer_dir: Path, version: HarnessVersion) -> None:
        path = outer_dir / "best_harness_version.json"
        path.write_text(version.model_dump_json(indent=2), encoding="utf-8")
