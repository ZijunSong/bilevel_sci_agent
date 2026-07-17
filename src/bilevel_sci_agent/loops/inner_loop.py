"""Inner-loop experiment proposal and execution."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from bilevel_sci_agent.core.llm_client import LLMClient
from bilevel_sci_agent.core.prompts import PromptTemplates, build_prompt_context, verification_to_summary
from bilevel_sci_agent.core.tool_policy import ToolPolicy
from bilevel_sci_agent.memory.context_builder import build_prompt_context_bundle
from bilevel_sci_agent.core.patcher import CodePatcher, PatchResult
from bilevel_sci_agent.core.search_space import SearchSpaceManager
from bilevel_sci_agent.core.runtime import RuntimeExecutor
from bilevel_sci_agent.core.schema import (
    ExperimentProposal,
    ExperimentResult,
    HarnessConfig,
    LoopPhase,
    LoopState,
    TaskSpec,
    VerificationResult,
    _utc_now,
)
from bilevel_sci_agent.memory.state_store import BestTrialResult, StateStore
from bilevel_sci_agent.verifiers.base import BaseVerifier

ProposalFn = Callable[
    [TaskSpec, BestTrialResult | None, LoopState],
    ExperimentProposal,
]


class InnerLoopConfig(BaseModel):
    """Stop conditions and runtime limits for the inner loop."""

    max_iterations: int = Field(default=10, ge=1)
    max_consecutive_failures: int = Field(default=3, ge=1)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    timeout_seconds: int = Field(default=3600, ge=1)
    resume: bool = True
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)


class InnerLoopStopReason(BaseModel):
    reason: str
    iteration: int
    best_score: float | None = None


class InnerLoop:
    """Propose, execute, verify, and record inner-loop experiment trials."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        verifier: BaseVerifier,
        executor: RuntimeExecutor,
        state_store: StateStore,
        config: InnerLoopConfig | None = None,
        proposal_fn: ProposalFn | None = None,
        patcher: CodePatcher | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.verifier = verifier
        self.executor = executor
        self.state_store = state_store
        self.config = config or InnerLoopConfig()
        self.proposal_fn = proposal_fn
        self.patcher = patcher or CodePatcher()

    def run(self, task: TaskSpec, harness_config: HarnessConfig) -> LoopState:
        workspace = self._resolve_workspace(task, harness_config)
        workspace.mkdir(parents=True, exist_ok=True)
        run_dir = self.state_store.run_dir
        proposals_dir = run_dir / "state" / "proposals"
        proposals_dir.mkdir(parents=True, exist_ok=True)

        state = self._initial_state(task)
        consecutive_failures = 0
        best = self.state_store.get_best_result() if self.config.resume else None
        started = time.monotonic()
        stop: InnerLoopStopReason | None = None

        while state.iteration < self.config.max_iterations:
            if self._timed_out(started, harness_config):
                stop = InnerLoopStopReason(
                    reason="timeout",
                    iteration=state.iteration,
                    best_score=best.score if best else None,
                )
                break
            if best and self._reached_threshold(best):
                stop = InnerLoopStopReason(
                    reason="score_threshold",
                    iteration=state.iteration,
                    best_score=best.score,
                )
                break
            if consecutive_failures >= self.config.max_consecutive_failures:
                stop = InnerLoopStopReason(
                    reason="max_consecutive_failures",
                    iteration=state.iteration,
                    best_score=best.score if best else None,
                )
                break

            state = state.model_copy(
                update={"iteration": state.iteration + 1, "phase": LoopPhase.PROPOSE}
            )
            proposal = self._propose(task, best, state, harness_config)
            self._save_proposal(proposals_dir, proposal)
            state = state.advance(phase=LoopPhase.PROPOSE, proposal_id=proposal.proposal_id)

            trial_workspace = workspace / "trials" / proposal.proposal_id
            trial_workspace.mkdir(parents=True, exist_ok=True)
            patch_outcome = self._apply_proposal(proposal, workspace, trial_workspace, harness_config)
            state = state.advance(phase=LoopPhase.EXECUTE)
            result = self._execute(
                task,
                proposal,
                trial_workspace,
                harness_config,
                workspace,
                patch_error=patch_outcome.error_message if patch_outcome and not patch_outcome.success else None,
            )
            state = state.advance(phase=LoopPhase.EXECUTE, result_id=result.result_id)

            verification = self._verify(task, workspace, proposal, result)
            state = state.advance(
                phase=LoopPhase.VERIFY,
                verification_id=verification.verification_id,
            )

            if self._is_improvement(best, verification):
                best = BestTrialResult(
                    trial_index=state.iteration - 1,
                    score=verification.score,
                    result=result,
                    verification=verification,
                    passed=verification.passed,
                )

            if verification.passed:
                consecutive_failures = 0
            else:
                consecutive_failures += 1

            state = state.model_copy(update={"phase": LoopPhase.PROPOSE})
            self.state_store.append_inner_result(
                result,
                proposal=proposal,
                verification=verification,
                loop_state=state,
            )

        final_state = state.model_copy(update={"phase": LoopPhase.DONE, "timestamp": _utc_now()})
        self.state_store._write_checkpoint(final_state)
        if stop is not None:
            self._write_stop_reason(run_dir, stop)
        return final_state

    def _initial_state(self, task: TaskSpec) -> LoopState:
        if self.config.resume:
            existing = self.state_store.load_latest_state()
            if existing is not None and existing.task_id == task.task_id:
                return existing
        return LoopState(task_id=task.task_id, phase=LoopPhase.INIT)

    def _propose(
        self,
        task: TaskSpec,
        best: BestTrialResult | None,
        state: LoopState,
        harness_config: HarnessConfig | None = None,
    ) -> ExperimentProposal:
        if self.proposal_fn is not None:
            return self.proposal_fn(task, best, state)

        best_summary = None
        if best is not None and best.verification is not None:
            best_summary = verification_to_summary(best.verification)

        bundle = build_prompt_context_bundle(
            self.state_store,
            harness=harness_config,
            best=best,
        )
        tool_selection = ToolPolicy.from_harness(harness_config).select(task=task)
        search_manager = SearchSpaceManager.from_harness(harness_config)
        context = build_prompt_context(
            task,
            workspace=str(task.output_dir),
            loop_state=state,
            best_summary=best_summary,
        )
        context = context.model_copy(
            update={
                "compressed_context": bundle.to_prompt_dict(),
                "token_estimate": bundle.token_estimate,
                "tool_selection": tool_selection.to_prompt_dict(),
                "search_space": search_manager.to_prompt_dict(),
                "allowed_files": search_manager.effective_allowed_files(),
            }
        )
        messages = PromptTemplates.inner_proposal(context)
        raw = self.llm_client.generate(
            messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            context_token_estimate=bundle.token_estimate,
            context_mode=bundle.mode.value,
            tool_policy=tool_selection.strategy.value,
            selected_plugins=tool_selection.selected_plugins,
        )
        return self._parse_proposal(raw, task, parent_id=best.result.result_id if best else None)

    @staticmethod
    def _parse_proposal(
        raw: str,
        task: TaskSpec,
        *,
        parent_id: str | None,
    ) -> ExperimentProposal:
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
        if fence:
            text = fence.group(1).strip()
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("LLM proposal must be a JSON object")
        command = str(payload.get("command", "")).replace("{workspace}", str(task.output_dir))
        rationale = str(payload.get("rationale", ""))
        expected = str(payload.get("expected_improvement", "")).strip()
        if expected:
            rationale = f"{rationale}\nExpected improvement: {expected}".strip()
        return ExperimentProposal(
            task_id=task.task_id,
            parent_id=parent_id,
            code_patch=str(payload.get("code_patch", "")),
            command=command,
            rationale=rationale,
        )

    @staticmethod
    def _save_proposal(proposals_dir: Path, proposal: ExperimentProposal) -> Path:
        path = proposals_dir / f"{proposal.proposal_id}.json"
        path.write_text(proposal.model_dump_json(indent=2), encoding="utf-8")
        return path

    def _apply_proposal(
        self,
        proposal: ExperimentProposal,
        workspace: Path,
        trial_workspace: Path,
        harness_config: HarnessConfig | None = None,
    ) -> PatchResult | None:
        trial_workspace.mkdir(parents=True, exist_ok=True)
        if not proposal.code_patch.strip():
            return None

        if harness_config is not None:
            check = SearchSpaceManager.from_harness(harness_config).validate_proposal(
                code_patch=proposal.code_patch,
                command=proposal.command,
            )
            if not check.allowed:
                return PatchResult(success=False, error_message=check.message)

        patch_dir = workspace / "patches"
        patch_dir.mkdir(parents=True, exist_ok=True)
        patch_path = patch_dir / f"{proposal.proposal_id}.patch"
        patch_path.write_text(proposal.code_patch, encoding="utf-8")
        return self.patcher.apply_patch(proposal.code_patch, workspace)

    def _execute(
        self,
        task: TaskSpec,
        proposal: ExperimentProposal,
        trial_workspace: Path,
        harness_config: HarnessConfig,
        workspace: Path,
        patch_error: str | None = None,
    ) -> ExperimentResult:
        command = proposal.command.strip()
        if patch_error:
            return ExperimentResult(
                proposal_id=proposal.proposal_id,
                task_id=task.task_id,
                parent_id=proposal.proposal_id,
                output_dir=workspace / "results",
                command=command,
                error_message=patch_error,
            )
        if not command:
            return ExperimentResult(
                proposal_id=proposal.proposal_id,
                task_id=task.task_id,
                parent_id=proposal.proposal_id,
                output_dir=workspace / "results",
                command=command,
                error_message="Empty command in proposal",
            )

        timeout = harness_config.timeout_seconds or self.config.timeout_seconds
        execution = self.executor.run(command, cwd=workspace, timeout=timeout)
        stdout = execution.stdout_path.read_text(encoding="utf-8") if execution.stdout_path.is_file() else ""
        stderr = execution.stderr_path.read_text(encoding="utf-8") if execution.stderr_path.is_file() else ""

        return ExperimentResult(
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

    def _verify(
        self,
        task: TaskSpec,
        workspace: Path,
        proposal: ExperimentProposal,
        result: ExperimentResult,
    ) -> VerificationResult:
        verification = self.verifier.verify(task, workspace)
        return verification.model_copy(
            update={
                "proposal_id": proposal.proposal_id,
                "parent_id": result.result_id,
            }
        )

    @staticmethod
    def _is_improvement(
        best: BestTrialResult | None,
        verification: VerificationResult,
    ) -> bool:
        if best is None:
            return verification.passed or verification.score > 0.0
        return verification.score > best.score

    def _reached_threshold(self, best: BestTrialResult) -> bool:
        if self.config.score_threshold is None:
            return False
        return best.score >= self.config.score_threshold

    def _timed_out(self, started: float, harness_config: HarnessConfig) -> bool:
        limit = harness_config.timeout_seconds or self.config.timeout_seconds
        return (time.monotonic() - started) >= limit

    @staticmethod
    def _resolve_workspace(task: TaskSpec, harness_config: HarnessConfig) -> Path:
        if harness_config.working_dir is not None:
            return Path(harness_config.working_dir).resolve()
        if harness_config.output_dir is not None:
            return Path(harness_config.output_dir).resolve()
        return Path(task.output_dir).resolve()

    @staticmethod
    def _write_stop_reason(run_dir: Path, stop: InnerLoopStopReason) -> None:
        path = run_dir / "state" / "inner_stop.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(stop.model_dump_json(indent=2), encoding="utf-8")
