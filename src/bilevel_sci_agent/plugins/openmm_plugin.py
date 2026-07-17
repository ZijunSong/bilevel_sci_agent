"""OpenMM molecular dynamics plugin (stub)."""

from __future__ import annotations

from typing import Any, ClassVar

from bilevel_sci_agent.plugins.base import ScientificToolPlugin, ToolSpec, _import_optional


class OpenMMPlugin(ScientificToolPlugin):
    """Molecular dynamics and free-energy workflows via OpenMM.

    TODO:
    - Add ``openmm`` optional dependency and system XML preparation helpers.
    - Support short equilibration / minimization jobs from inner-loop commands.
    - Stream trajectory metrics (RMSD, energy) back to verifier-friendly JSON.
    - Schedule long runs via external job runner instead of inner-loop timeout.
    """

    name: ClassVar[str] = "openmm"
    domain: ClassVar[str] = "molecular_dynamics"

    def available(self) -> bool:
        return _import_optional("openmm")

    def describe_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="minimize_structure",
                description="Energy-minimize a prepared OpenMM system.",
                inputs={"system_xml": "str", "pdb_path": "str", "steps": "int"},
                outputs={"minimized_pdb": "str", "potential_energy": "float"},
            ),
            ToolSpec(
                name="run_short_md",
                description="Run a short MD simulation and return summary statistics.",
                inputs={"system_xml": "str", "pdb_path": "str", "nanoseconds": "float"},
                outputs={"trajectory_path": "str", "rmsd": "list[float]", "avg_energy": "float"},
            ),
            ToolSpec(
                name="compute_rmsd",
                description="Compute RMSD between two PDB structures.",
                inputs={"reference_pdb": "str", "aligned_pdb": "str"},
                outputs={"rmsd_angstrom": "float"},
            ),
        ]

    def run_tool(self, tool_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if not self.available():
            return self.unavailable(tool_name)
        return self.not_implemented(tool_name)


plugin = OpenMMPlugin()
