"""Real AI4S plugin registry and discovery."""

from __future__ import annotations

from typing import Type

from bilevel_sci_agent.plugins.base import ScientificToolPlugin
from bilevel_sci_agent.plugins.bionemo_plugin import BioNeMoPlugin
from bilevel_sci_agent.plugins.chemcrow_plugin import ChemCrowPlugin
from bilevel_sci_agent.plugins.openmm_plugin import OpenMMPlugin
from bilevel_sci_agent.plugins.paperqa_plugin import PaperQAPlugin
from bilevel_sci_agent.plugins.rdkit_plugin import RDKitPlugin

PLUGIN_TYPES: list[Type[ScientificToolPlugin]] = [
    RDKitPlugin,
    BioNeMoPlugin,
    ChemCrowPlugin,
    OpenMMPlugin,
    PaperQAPlugin,
]

_BUILTIN_PLUGINS: dict[str, ScientificToolPlugin] = {
    cls.name: cls() for cls in PLUGIN_TYPES  # type: ignore[attr-defined]
}


def list_plugins() -> list[ScientificToolPlugin]:
    """Return all registered plugin instances."""
    return list(_BUILTIN_PLUGINS.values())


def get_plugin(name: str) -> ScientificToolPlugin | None:
    """Lookup a plugin by name."""
    return _BUILTIN_PLUGINS.get(name)


def available_plugins() -> list[ScientificToolPlugin]:
    """Return plugins whose optional dependencies are currently importable."""
    return [plugin for plugin in list_plugins() if plugin.available()]


def describe_all_plugins() -> list[dict]:
    """Serialize plugin metadata for prompts and experiment configs."""
    return [plugin.describe() for plugin in list_plugins()]


__all__ = [
    "BioNeMoPlugin",
    "ChemCrowPlugin",
    "OpenMMPlugin",
    "PaperQAPlugin",
    "RDKitPlugin",
    "ScientificToolPlugin",
    "ToolSpec",
    "available_plugins",
    "describe_all_plugins",
    "get_plugin",
    "list_plugins",
]
