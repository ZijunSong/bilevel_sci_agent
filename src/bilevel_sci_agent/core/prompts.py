"""Prompt templates for inner and outer bilevel loops."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from bilevel_sci_agent.core.llm_client import LLMMessage
from bilevel_sci_agent.core.schema import LoopState, OuterLoopProposal, TaskSpec, VerificationResult

ALLOWED_EDIT_PREFIXES = (
    "workspace experiment scripts",
    "workspace/trials/",
    "workspace/results/",
    "workspace/input/",
    "workspace/patches/",
    "agent-generated files under the task workspace",
)

FORBIDDEN_EDIT_PREFIXES = (
    "verifiers/",
    "benchmark/data/",
    "configs/task_ground_truth/",
    "toy_molecule_verifier.py",
    "any verifier or benchmark scoring module",
)

INNER_PROPOSAL_OUTPUT_SCHEMA = {
    "command": "shell command to execute inside the workspace",
    "code_patch": "unified diff or JSON rewrite payload; empty string if no code change",
    "rationale": "why this experiment should help",
    "expected_improvement": "what metric or behavior should improve and why",
}

FAILURE_REFLECTION_OUTPUT_SCHEMA = {
    "failure_summary": "concise description of what failed",
    "root_cause_hypothesis": "most likely cause",
    "recovery_plan": "concrete next-step strategy",
    "expected_improvement": "what should improve if the recovery plan succeeds",
    "proposed_command": "optional executable command for the next attempt",
    "proposed_patch": "optional executable patch for the next attempt",
}

BEST_RESULT_OUTPUT_SCHEMA = {
    "command": "shell command building on the current best result",
    "code_patch": "incremental unified diff or JSON rewrite payload",
    "rationale": "why this builds on the best result",
    "expected_improvement": "predicted gain over the current best score",
}

OUTER_LOOP_OUTPUT_SCHEMA = {
    "target": "harness | prompt | tools | inner_loop | other",
    "command": "optional setup command before the next inner-loop round",
    "code_patch": "patch for allowed outer-loop targets only",
    "harness_updates": "optional JSON object of harness parameter updates",
    "rationale": "why this meta-change should improve inner-loop search",
    "expected_improvement": "what inner-loop behavior should improve",
}


class PromptContext(BaseModel):
    """Shared context for rendering loop prompts."""

    task: TaskSpec
    workspace: str
    iteration: int = 0
    best_summary: dict[str, Any] | None = None
    last_failure: dict[str, Any] | None = None
    history_summary: list[str] = Field(default_factory=list)
    inner_loop_summary: dict[str, Any] | None = None
    compressed_context: dict[str, Any] | None = None
    token_estimate: int | None = None
    tool_selection: dict[str, Any] | None = None
    search_space: dict[str, Any] | None = None
    allowed_files: list[str] = Field(default_factory=list)


def render_safety_rules() -> str:
    allowed = "\n".join(f"- {item}" for item in ALLOWED_EDIT_PREFIXES)
    forbidden = "\n".join(f"- {item}" for item in FORBIDDEN_EDIT_PREFIXES)
    return (
        "Safety rules (mandatory):\n"
        f"You may only modify allowed workspace files:\n{allowed}\n"
        f"You must NOT modify:\n{forbidden}\n"
        "- Do not modify any verifier implementation or benchmark scoring logic.\n"
        "- Do not delete or wipe the entire workspace.\n"
        "- Every code change must be an executable patch targeting allowed files only."
    )


def render_output_format(schema: dict[str, str]) -> str:
    lines = "\n".join(f'- "{key}": {desc}' for key, desc in schema.items())
    return (
        "Output format (mandatory):\n"
        "- Respond with JSON only. No markdown fences. No extra keys required beyond those listed.\n"
        f"{lines}"
    )


class PromptTemplates:
    """Factory for bilevel agent prompts."""

    @staticmethod
    def inner_proposal(context: PromptContext) -> list[LLMMessage]:
        user_payload = {
            "task_name": context.task.task_name,
            "objective": context.task.objective,
            "domain": context.task.domain,
            "constraints": context.task.constraints,
            "workspace": context.workspace,
            "iteration": context.iteration,
            "best_result": context.best_summary,
            "loop_context": context.compressed_context,
            "context_token_estimate": context.token_estimate,
            "tool_selection": context.tool_selection,
            "search_space": context.search_space,
            "allowed_files": context.allowed_files or list(ALLOWED_EDIT_PREFIXES),
        }
        return [
            LLMMessage(
                role="system",
                content=(
                    "You are the inner-loop scientific experiment agent. "
                    "Propose one next experiment that can be executed in the workspace.\n\n"
                    f"{render_safety_rules()}\n\n"
                    f"{render_output_format(INNER_PROPOSAL_OUTPUT_SCHEMA)}\n\n"
                    "Requirements:\n"
                    "- Explain the expected improvement in expected_improvement.\n"
                    "- Provide an executable command.\n"
                    "- Provide an executable code_patch when code changes are needed; otherwise use an empty string."
                ),
            ),
            LLMMessage(
                role="user",
                content=json.dumps(user_payload, ensure_ascii=False, indent=2),
            ),
        ]

    @staticmethod
    def failure_reflection(
        context: PromptContext,
        *,
        failure: dict[str, Any],
    ) -> list[LLMMessage]:
        user_payload = {
            "task_name": context.task.task_name,
            "objective": context.task.objective,
            "workspace": context.workspace,
            "iteration": context.iteration,
            "failure": failure,
            "best_result": context.best_summary,
        }
        return [
            LLMMessage(
                role="system",
                content=(
                    "You are the inner-loop failure reflection agent. "
                    "Analyze the latest failed attempt and propose a recovery direction.\n\n"
                    f"{render_safety_rules()}\n\n"
                    f"{render_output_format(FAILURE_REFLECTION_OUTPUT_SCHEMA)}\n\n"
                    "Requirements:\n"
                    "- Diagnose the failure without modifying verifier or benchmark code.\n"
                    "- Explain what should change in the next attempt and why.\n"
                    "- Explain the expected improvement if the recovery plan succeeds.\n"
                    "- If you suggest a patch, it must be executable and target allowed files only."
                ),
            ),
            LLMMessage(
                role="user",
                content=json.dumps(user_payload, ensure_ascii=False, indent=2),
            ),
        ]

    @staticmethod
    def best_result_improvement(context: PromptContext) -> list[LLMMessage]:
        if context.best_summary is None:
            raise ValueError("best_result_improvement prompt requires best_summary")
        user_payload = {
            "task_name": context.task.task_name,
            "objective": context.task.objective,
            "workspace": context.workspace,
            "iteration": context.iteration,
            "best_result": context.best_summary,
            "history": context.history_summary,
        }
        return [
            LLMMessage(
                role="system",
                content=(
                    "You are the inner-loop optimization agent. "
                    "Improve upon the current best result with a focused next experiment.\n\n"
                    f"{render_safety_rules()}\n\n"
                    f"{render_output_format(BEST_RESULT_OUTPUT_SCHEMA)}\n\n"
                    "Requirements:\n"
                    "- Build incrementally on the current best result.\n"
                    "- Explain the expected improvement over the current best score.\n"
                    "- Provide executable command and/or patch changes only in allowed files."
                ),
            ),
            LLMMessage(
                role="user",
                content=json.dumps(user_payload, ensure_ascii=False, indent=2),
            ),
        ]

    @staticmethod
    def outer_meta_optimization(
        context: PromptContext,
        *,
        inner_trace: dict[str, Any] | None = None,
    ) -> list[LLMMessage]:
        user_payload = {
            "task_name": context.task.task_name,
            "objective": context.task.objective,
            "domain": context.task.domain,
            "workspace": context.workspace,
            "inner_loop_summary": context.inner_loop_summary,
            "inner_trace": inner_trace,
            "best_result": context.best_summary,
            "allowed_files": context.allowed_files or [
                "prompt templates",
                "harness configuration",
                "agent tools",
                "inner-loop runner settings",
            ],
        }
        return [
            LLMMessage(
                role="system",
                content=(
                    "You are the outer-loop meta-optimization agent. "
                    "Suggest changes to how the inner loop searches, executes, or prompts.\n\n"
                    f"{render_safety_rules()}\n\n"
                    f"{render_output_format(OUTER_LOOP_OUTPUT_SCHEMA)}\n\n"
                    "Requirements:\n"
                    "- Do not modify verifier or benchmark scoring logic.\n"
                    "- Explain the expected improvement to inner-loop performance.\n"
                    "- Provide executable patch and/or harness_updates when proposing code or config changes.\n"
                    "- Prefer modifying prompts, harness limits, or tool wiring over task ground truth."
                ),
            ),
            LLMMessage(
                role="user",
                content=json.dumps(user_payload, ensure_ascii=False, indent=2),
            ),
        ]


def build_prompt_context(
    task: TaskSpec,
    *,
    workspace: str | None = None,
    loop_state: LoopState | None = None,
    best_summary: dict[str, Any] | None = None,
    verification: VerificationResult | None = None,
    error_message: str | None = None,
    allowed_files: list[str] | None = None,
) -> PromptContext:
    """Helper to assemble common prompt context."""
    failure = None
    if verification is not None or error_message:
        failure = {
            "error_message": error_message,
            "passed": verification.passed if verification else False,
            "score": verification.score if verification else 0.0,
            "feedback": verification.feedback if verification else "",
            "metrics": verification.metrics if verification else {},
        }
    return PromptContext(
        task=task,
        workspace=workspace or str(task.output_dir),
        iteration=loop_state.iteration if loop_state else 0,
        best_summary=best_summary,
        last_failure=failure,
        allowed_files=allowed_files or [],
    )


def verification_to_summary(verification: VerificationResult) -> dict[str, Any]:
    return {
        "score": verification.score,
        "passed": verification.passed,
        "metrics": verification.metrics,
        "feedback": verification.feedback,
        "error_message": verification.error_message,
    }


def outer_proposal_to_summary(proposal: OuterLoopProposal) -> dict[str, Any]:
    return {
        "proposal_id": proposal.proposal_id,
        "target": proposal.target,
        "command": proposal.command,
        "rationale": proposal.rationale,
        "constraints": proposal.constraints,
        "harness_updates": proposal.harness_updates,
    }
