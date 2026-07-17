"""ChemCrow chemistry agent plugin (stub)."""

from __future__ import annotations

from typing import Any, ClassVar

from bilevel_sci_agent.plugins.base import ScientificToolPlugin, ToolSpec, _import_optional


class ChemCrowPlugin(ScientificToolPlugin):
    """LLM-driven chemistry toolkit orchestration (ChemCrow-style).

    TODO:
    - Connect to ChemCrow / LangChain tool collections when API keys present.
    - Map inner-loop proposals to safe, sandboxed ChemCrow tool calls.
    - Add literature-aware reaction planning with citation metadata.
    - Enforce allowlist of ChemCrow tools in outer-loop harness policy.
    """

    name: ClassVar[str] = "chemcrow"
    domain: ClassVar[str] = "chemistry"

    def available(self) -> bool:
        # TODO: require OPENAI_API_KEY or configured LLM profile + chemcrow package.
        return _import_optional("chemcrow")

    def describe_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="plan_synthesis",
                description="Propose a retrosynthesis or reaction route for a target SMILES.",
                inputs={"target_smiles": "str", "constraints": "list[str]"},
                outputs={"route": "list[dict]", "rationale": "str"},
            ),
            ToolSpec(
                name="lookup_reaction",
                description="Query reaction databases for similar transformations.",
                inputs={"reactants": "list[str]", "products": "list[str]"},
                outputs={"matches": "list[dict]"},
            ),
            ToolSpec(
                name="safety_check",
                description="Flag hazardous reagents or conditions for a proposed route.",
                inputs={"route": "list[dict]"},
                outputs={"warnings": "list[str]", "allowed": "bool"},
            ),
        ]

    def run_tool(self, tool_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if not self.available():
            return self.unavailable(tool_name)
        return self.not_implemented(tool_name)


plugin = ChemCrowPlugin()
