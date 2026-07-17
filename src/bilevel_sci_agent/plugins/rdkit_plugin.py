"""RDKit cheminformatics plugin (stub)."""

from __future__ import annotations

from typing import Any, ClassVar

from bilevel_sci_agent.plugins.base import ScientificToolPlugin, ToolSpec, _import_optional


class RDKitPlugin(ScientificToolPlugin):
    """Cheminformatics via RDKit: validation, descriptors, substructure filters.

    TODO:
    - Wire ``rdkit`` optional dependency in ``pyproject.toml`` extras.
    - Replace mock QED/SA in ``tools/molecule_tools.py`` when backend=rdkit.
    - Add Morgan fingerprints and BRICS fragmentation helpers.
    - Support SDF/CSV batch scoring for inner-loop proposals.
    """

    name: ClassVar[str] = "rdkit"
    domain: ClassVar[str] = "chemistry"

    def available(self) -> bool:
        # TODO: also verify RDKit can parse a probe SMILES without segfault.
        return _import_optional("rdkit")

    def describe_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="validate_smiles",
                description="Validate and canonicalize a SMILES string with RDKit.",
                inputs={"smiles": "str"},
                outputs={"canonical_smiles": "str", "valid": "bool"},
            ),
            ToolSpec(
                name="compute_descriptors",
                description="Compute RDKit molecular descriptors (MW, logP, TPSA, QED).",
                inputs={"smiles": "str"},
                outputs={"descriptors": "dict[str, float]"},
            ),
            ToolSpec(
                name="filter_substructure",
                description="Check SMARTS substructure constraints on a candidate.",
                inputs={"smiles": "str", "smarts": "str"},
                outputs={"matches": "bool"},
            ),
        ]

    def run_tool(self, tool_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if not self.available():
            return self.unavailable(tool_name)
        # TODO: dispatch to RDKit implementations.
        return self.not_implemented(tool_name)


plugin = RDKitPlugin()
