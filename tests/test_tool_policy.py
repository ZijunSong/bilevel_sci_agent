"""Tests for harness tool selection policies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.core.harness import HarnessRegistry
from bilevel_sci_agent.core.schema import HarnessConfig, TaskSpec
from bilevel_sci_agent.core.tool_policy import (
    ToolPolicy,
    ToolPolicyConfig,
    ToolSelectionStrategy,
    apply_tool_policy_updates,
    normalize_tool_strategy,
    run_selected_tool,
    tool_policy_config_from_harness,
    validate_plugin_names,
)
from bilevel_sci_agent.plugins import list_plugins


def _task() -> TaskSpec:
    return TaskSpec(
        task_id="toy_molecule_default",
        task_name="toy",
        objective="optimize molecule",
        domain="chemistry",
        output_dir=Path("/tmp/workspace"),
    )


def _harness(**env: str) -> HarnessConfig:
    return HarnessConfig(
        harness_id="h1",
        task_id="toy_molecule_default",
        env={"tool_policy": "fixed", **env},
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fixed", ToolSelectionStrategy.FIXED),
        ("score_based", ToolSelectionStrategy.SCORE_BASED),
        ("score-based", ToolSelectionStrategy.SCORE_BASED),
        ("adaptive", ToolSelectionStrategy.SCORE_BASED),
        ("llm_select", ToolSelectionStrategy.LLM_SELECT),
        ("unknown", ToolSelectionStrategy.FIXED),
    ],
)
def test_normalize_tool_strategy(raw: str, expected: ToolSelectionStrategy) -> None:
    assert normalize_tool_strategy(raw) == expected


def test_fixed_policy_uses_configured_plugins() -> None:
    policy = ToolPolicy(
        ToolPolicyConfig(
            strategy=ToolSelectionStrategy.FIXED,
            fixed_plugins=["rdkit", "paperqa", "missing"],
            prefer_available=False,
        )
    )
    selection = policy.select()
    assert selection.strategy == ToolSelectionStrategy.FIXED
    assert selection.selected_plugins == ["rdkit", "paperqa"]
    assert selection.tools
    assert all(tool.plugin in selection.selected_plugins for tool in selection.tools)


def test_fixed_policy_defaults_to_available_plugins() -> None:
    policy = ToolPolicy(ToolPolicyConfig(strategy=ToolSelectionStrategy.FIXED))
    selection = policy.select()
    known = {plugin.name for plugin in list_plugins()}
    assert set(selection.selected_plugins).issubset(known)
    assert selection.tools


def test_score_based_policy_ranks_plugins() -> None:
    policy = ToolPolicy(
        ToolPolicyConfig(
            strategy=ToolSelectionStrategy.SCORE_BASED,
            plugin_scores={
                "rdkit": 0.95,
                "chemcrow": 0.2,
                "openmm": 0.8,
                "paperqa": 0.1,
                "bionemo": 0.05,
            },
            max_plugins=2,
            min_score=0.5,
            prefer_available=False,
        )
    )
    selection = policy.select(task=_task())
    assert selection.strategy == ToolSelectionStrategy.SCORE_BASED
    assert selection.selected_plugins == ["rdkit", "openmm"]
    assert selection.scores["rdkit"] == pytest.approx(0.95)


def test_score_based_uses_evaluation_scores() -> None:
    policy = ToolPolicy(
        ToolPolicyConfig(
            strategy=ToolSelectionStrategy.SCORE_BASED,
            max_plugins=1,
            prefer_available=False,
        )
    )
    selection = policy.select(
        evaluation_scores={"chemcrow": 0.99, "rdkit": 0.1},
    )
    assert selection.selected_plugins == ["chemcrow"]


def test_llm_select_falls_back_to_fixed() -> None:
    policy = ToolPolicy(ToolPolicyConfig(strategy=ToolSelectionStrategy.LLM_SELECT))
    selection = policy.select()
    assert selection.strategy == ToolSelectionStrategy.LLM_SELECT
    assert selection.selected_plugins
    assert "not implemented" in selection.rationale.lower()


def test_tool_policy_config_from_harness() -> None:
    harness = _harness(
        tool_policy="score_based",
        fixed_plugins="rdkit,paperqa",
        plugin_scores='{"rdkit": 0.9, "openmm": 0.4}',
        max_plugins="2",
        min_plugin_score="0.3",
    )
    config = tool_policy_config_from_harness(harness)
    assert config.strategy == ToolSelectionStrategy.SCORE_BASED
    assert config.fixed_plugins == ["rdkit", "paperqa"]
    assert config.plugin_scores["rdkit"] == pytest.approx(0.9)
    assert config.max_plugins == 2
    assert config.min_score == pytest.approx(0.3)


def test_apply_tool_policy_updates_for_outer_loop() -> None:
    base = ToolPolicyConfig(strategy=ToolSelectionStrategy.FIXED)
    updated = apply_tool_policy_updates(
        base,
        {
            "tool_policy": "score_based",
            "plugin_scores": {"rdkit": 0.88, "chemcrow": 0.3},
            "max_plugins": 2,
        },
    )
    assert updated.strategy == ToolSelectionStrategy.SCORE_BASED
    assert updated.plugin_scores["rdkit"] == pytest.approx(0.88)
    assert updated.max_plugins == 2


def test_outer_loop_can_version_tool_policy(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    base = registry.create_base("task-001", tool_policy="fixed")
    child = registry.create_version(
        base,
        change_reason="switch to score-based tools",
        updates={
            "tool_policy": "score_based",
            "plugin_scores": {"rdkit": 0.9, "openmm": 0.7},
            "max_plugins": 1,
        },
    )
    config = child.to_harness_config()
    assert config.env["tool_policy"] == "score_based"

    policy = ToolPolicy.from_harness(config)
    selection = policy.select()
    assert selection.strategy == ToolSelectionStrategy.SCORE_BASED
    assert selection.selected_plugins == ["rdkit"]


def test_run_selected_tool_enforces_policy() -> None:
    policy = ToolPolicy(
        ToolPolicyConfig(
            strategy=ToolSelectionStrategy.FIXED,
            fixed_plugins=["rdkit"],
            prefer_available=False,
        )
    )
    selection = policy.select()
    blocked = run_selected_tool(selection, "paperqa", "answer_question", {"query": "x"})
    assert blocked["success"] is False
    assert "not enabled" in blocked["error"]

    allowed = run_selected_tool(selection, "rdkit", "validate_smiles", {"smiles": "CCO"})
    assert "success" in allowed


def test_validate_plugin_names() -> None:
    valid = validate_plugin_names(["rdkit", "missing", "openmm"])
    assert "rdkit" in valid
    assert "openmm" in valid
    assert "missing" not in valid


def test_selection_serializes_for_prompt() -> None:
    policy = ToolPolicy.from_harness(_harness(tool_policy="fixed", fixed_plugins="rdkit"))
    payload = policy.select().to_prompt_dict()
    text = json.dumps(payload)
    assert "strategy" in text
    assert "selected_plugins" in text
