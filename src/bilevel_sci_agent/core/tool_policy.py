"""Harness-controlled tool and plugin selection policies."""

from __future__ import annotations

import ast
import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from bilevel_sci_agent.core.schema import HarnessConfig, TaskSpec
from bilevel_sci_agent.plugins import get_plugin, list_plugins


class ToolSelectionStrategy(str, Enum):
    """How the harness chooses which scientific tools are exposed to the inner loop."""

    FIXED = "fixed"
    LLM_SELECT = "llm_select"
    SCORE_BASED = "score_based"


class ToolPolicyConfig(BaseModel):
    """Parameters for tool selection."""

    strategy: ToolSelectionStrategy = ToolSelectionStrategy.FIXED
    fixed_plugins: list[str] = Field(default_factory=list)
    plugin_scores: dict[str, float] = Field(default_factory=dict)
    max_plugins: int = Field(default=3, ge=1)
    min_score: float = Field(default=0.0)
    prefer_available: bool = True


class SelectedTool(BaseModel):
    """One tool entry exposed to the prompt/runtime."""

    plugin: str
    name: str
    description: str
    available: bool


class ToolSelection(BaseModel):
    """Result of applying a tool policy."""

    strategy: ToolSelectionStrategy
    selected_plugins: list[str] = Field(default_factory=list)
    tools: list[SelectedTool] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    rationale: str = ""

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "selected_plugins": self.selected_plugins,
            "tools": [tool.model_dump() for tool in self.tools],
            "scores": self.scores,
            "rationale": self.rationale,
        }


class ToolPolicy:
    """Select scientific tool plugins according to harness policy."""

    def __init__(self, config: ToolPolicyConfig | None = None) -> None:
        self.config = config or ToolPolicyConfig()

    @classmethod
    def from_harness(cls, harness: HarnessConfig | None) -> ToolPolicy:
        return cls(tool_policy_config_from_harness(harness))

    def select(
        self,
        *,
        task: TaskSpec | None = None,
        evaluation_scores: dict[str, float] | None = None,
        llm_client: Any | None = None,
    ) -> ToolSelection:
        strategy = self.config.strategy
        if strategy == ToolSelectionStrategy.FIXED:
            return self._select_fixed()
        if strategy == ToolSelectionStrategy.SCORE_BASED:
            return self._select_score_based(task=task, evaluation_scores=evaluation_scores)
        return self._select_llm_stub(llm_client=llm_client)

    def _select_fixed(self) -> ToolSelection:
        catalog = _plugin_catalog()
        if self.config.fixed_plugins:
            names = [name for name in self.config.fixed_plugins if name in catalog]
        else:
            names = list(catalog.keys())

        if self.config.prefer_available:
            available = [name for name in names if catalog[name]["available"]]
            if available:
                names = available

        tools = _tools_for_plugins(names, catalog)
        return ToolSelection(
            strategy=ToolSelectionStrategy.FIXED,
            selected_plugins=names,
            tools=tools,
            rationale="Using fixed plugin allowlist from harness configuration.",
        )

    def _select_score_based(
        self,
        *,
        task: TaskSpec | None,
        evaluation_scores: dict[str, float] | None,
    ) -> ToolSelection:
        catalog = _plugin_catalog()
        scores = self._resolve_scores(catalog, task=task, evaluation_scores=evaluation_scores)
        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )
        selected = [
            name
            for name, score in ranked
            if score >= self.config.min_score and name in catalog
        ][: self.config.max_plugins]

        if not selected and ranked:
            selected = [ranked[0][0]]

        tools = _tools_for_plugins(selected, catalog)
        return ToolSelection(
            strategy=ToolSelectionStrategy.SCORE_BASED,
            selected_plugins=selected,
            tools=tools,
            scores={name: scores.get(name, 0.0) for name in selected},
            rationale="Selected highest-scoring plugins under harness score_based policy.",
        )

    def _select_llm_stub(self, *, llm_client: Any | None) -> ToolSelection:
        del llm_client
        fallback = self.model_copy_with_strategy(ToolSelectionStrategy.FIXED)
        selection = fallback._select_fixed()
        selection.strategy = ToolSelectionStrategy.LLM_SELECT
        selection.rationale = (
            "llm_select is not implemented yet; falling back to fixed plugin allowlist."
        )
        return selection

    def model_copy_with_strategy(self, strategy: ToolSelectionStrategy) -> ToolPolicy:
        return ToolPolicy(self.config.model_copy(update={"strategy": strategy}))

    def _resolve_scores(
        self,
        catalog: dict[str, dict[str, Any]],
        *,
        task: TaskSpec | None,
        evaluation_scores: dict[str, float] | None,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for name, meta in catalog.items():
            base = self.config.plugin_scores.get(name)
            if base is None and evaluation_scores:
                base = evaluation_scores.get(name)
            if base is None:
                base = _default_plugin_score(meta, task=task)
            scores[name] = float(base)
        return scores


def normalize_tool_strategy(raw: str | None) -> ToolSelectionStrategy:
    """Map harness tool_policy strings to supported strategies."""
    value = (raw or "fixed").strip().lower().replace("-", "_")
    aliases = {
        "adaptive": ToolSelectionStrategy.SCORE_BASED,
        "score": ToolSelectionStrategy.SCORE_BASED,
        "scores": ToolSelectionStrategy.SCORE_BASED,
        "llm": ToolSelectionStrategy.LLM_SELECT,
    }
    if value in aliases:
        return aliases[value]
    try:
        return ToolSelectionStrategy(value)
    except ValueError:
        return ToolSelectionStrategy.FIXED


def tool_policy_config_from_harness(harness: HarnessConfig | None) -> ToolPolicyConfig:
    """Parse tool policy settings from harness env / metadata."""
    if harness is None:
        return ToolPolicyConfig()
    env = harness.env or {}
    return ToolPolicyConfig(
        strategy=normalize_tool_strategy(env.get("tool_policy")),
        fixed_plugins=_parse_list(env.get("fixed_plugins")),
        plugin_scores=_parse_score_mapping(env.get("plugin_scores")),
        max_plugins=max(1, int(env.get("max_plugins", "3"))),
        min_score=float(env.get("min_plugin_score", env.get("min_score", "0.0"))),
        prefer_available=_parse_bool(env.get("prefer_available"), default=True),
    )


def apply_tool_policy_updates(config: ToolPolicyConfig, updates: dict[str, Any]) -> ToolPolicyConfig:
    """Merge outer-loop harness updates into a tool policy config."""
    data = config.model_dump()
    if "tool_policy" in updates:
        data["strategy"] = normalize_tool_strategy(str(updates["tool_policy"]))
    if "fixed_plugins" in updates:
        value = updates["fixed_plugins"]
        data["fixed_plugins"] = value if isinstance(value, list) else _parse_list(str(value))
    if "plugin_scores" in updates:
        value = updates["plugin_scores"]
        data["plugin_scores"] = value if isinstance(value, dict) else _parse_score_mapping(str(value))
    for key in ("max_plugins", "min_plugin_score", "min_score", "prefer_available"):
        if key in updates:
            mapped = "min_score" if key == "min_plugin_score" else key
            data[mapped] = updates[key]
    return ToolPolicyConfig.model_validate(data)


def _plugin_catalog() -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for plugin in list_plugins():
        catalog[plugin.name] = plugin.describe()
    return catalog


def _tools_for_plugins(
    plugin_names: list[str],
    catalog: dict[str, dict[str, Any]],
) -> list[SelectedTool]:
    tools: list[SelectedTool] = []
    for plugin_name in plugin_names:
        meta = catalog.get(plugin_name)
        if meta is None:
            continue
        for spec in meta.get("tools", []):
            tools.append(
                SelectedTool(
                    plugin=plugin_name,
                    name=str(spec.get("name", "")),
                    description=str(spec.get("description", "")),
                    available=bool(meta.get("available", False)),
                )
            )
    return tools


def _default_plugin_score(meta: dict[str, Any], *, task: TaskSpec | None) -> float:
    available = bool(meta.get("available", False))
    if not available:
        return 0.0
    if task is None:
        return 1.0
    domain = str(meta.get("domain", "")).lower()
    task_domain = task.domain.lower()
    if domain and task_domain and domain in task_domain or task_domain in domain:
        return 1.0
    return 0.5


def _parse_list(raw: str | list[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_score_mapping(raw: str | dict[str, Any] | None) -> dict[str, float]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return {str(key): float(value) for key, value in raw.items()}
    text = str(raw).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(text)
    if not isinstance(parsed, dict):
        return {}
    return {str(key): float(value) for key, value in parsed.items()}


def _parse_bool(raw: str | bool | None, *, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def validate_plugin_names(plugin_names: list[str]) -> list[str]:
    """Return only plugin names known to the registry."""
    known = {plugin.name for plugin in list_plugins()}
    return [name for name in plugin_names if name in known]


def run_selected_tool(selection: ToolSelection, plugin: str, tool_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Execute a tool if it is part of the current selection."""
    allowed = {(item.plugin, item.name) for item in selection.tools}
    if (plugin, tool_name) not in allowed:
        return {
            "success": False,
            "value": None,
            "error": f"Tool {plugin}.{tool_name} is not enabled by the active tool policy.",
        }
    backend = get_plugin(plugin)
    if backend is None:
        return {"success": False, "value": None, "error": f"Unknown plugin: {plugin}"}
    return backend.run_tool(tool_name, inputs)
