"""Tests for AI4S plugin stubs."""

from __future__ import annotations

import pytest

from bilevel_sci_agent.plugins import (
    available_plugins,
    describe_all_plugins,
    get_plugin,
    list_plugins,
)
from bilevel_sci_agent.plugins.base import ScientificToolPlugin, ToolSpec
from bilevel_sci_agent.plugins.bionemo_plugin import BioNeMoPlugin
from bilevel_sci_agent.plugins.chemcrow_plugin import ChemCrowPlugin
from bilevel_sci_agent.plugins.openmm_plugin import OpenMMPlugin
from bilevel_sci_agent.plugins.paperqa_plugin import PaperQAPlugin
from bilevel_sci_agent.plugins.rdkit_plugin import RDKitPlugin


@pytest.mark.parametrize(
    ("plugin_cls", "domain"),
    [
        (RDKitPlugin, "chemistry"),
        (BioNeMoPlugin, "biology"),
        (ChemCrowPlugin, "chemistry"),
        (OpenMMPlugin, "molecular_dynamics"),
        (PaperQAPlugin, "literature"),
    ],
)
def test_plugin_interface_shape(plugin_cls: type[ScientificToolPlugin], domain: str) -> None:
    plugin = plugin_cls()
    assert plugin.name == plugin_cls.name
    assert plugin.domain == domain
    assert isinstance(plugin.available(), bool)
    tools = plugin.describe_tools()
    assert tools
    assert all(isinstance(spec, ToolSpec) for spec in tools)


def test_registry_lists_all_plugins() -> None:
    plugins = list_plugins()
    names = {plugin.name for plugin in plugins}
    assert names == {"rdkit", "bionemo", "chemcrow", "openmm", "paperqa"}


def test_get_plugin_lookup() -> None:
    assert get_plugin("rdkit") is not None
    assert get_plugin("missing") is None


def test_run_tool_returns_structured_dict_when_unavailable() -> None:
    plugin = RDKitPlugin()
    if plugin.available():
        pytest.skip("RDKit installed in environment; testing unavailable path via mock")
    result = plugin.run_tool("validate_smiles", {"smiles": "CCO"})
    assert result["success"] is False
    assert result["error"]
    assert "not available" in result["error"].lower()


def test_describe_all_plugins_serializable() -> None:
    payload = describe_all_plugins()
    assert len(payload) == 5
    for item in payload:
        assert "name" in item
        assert "domain" in item
        assert "tools" in item
        assert isinstance(item["available"], bool)


def test_available_plugins_subset() -> None:
    available = available_plugins()
    assert len(available) <= len(list_plugins())
    assert all(plugin.available() for plugin in available)
