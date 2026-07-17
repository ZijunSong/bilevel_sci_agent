"""NVIDIA BioNeMo plugin (stub)."""

from __future__ import annotations

from typing import Any, ClassVar

from bilevel_sci_agent.plugins.base import ScientificToolPlugin, ToolSpec, _import_optional


class BioNeMoPlugin(ScientificToolPlugin):
    """Protein / biomolecular models via BioNeMo toolkit.

    TODO:
    - Add optional extra ``bionemo`` with container or local install notes.
    - Configure model checkpoints path via env ``BIONEMO_MODEL_DIR``.
    - Expose ESMFold / ProtT5 embeddings for structure-aware inner loops.
    - Integrate with harness tool_policy for GPU job submission.
    """

    name: ClassVar[str] = "bionemo"
    domain: ClassVar[str] = "biology"

    def available(self) -> bool:
        # TODO: check CUDA + bionemo CLI or Python package presence.
        return _import_optional("bionemo")

    def describe_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="predict_structure",
                description="Predict protein 3D structure from amino-acid sequence.",
                inputs={"sequence": "str"},
                outputs={"pdb_path": "str", "confidence": "float"},
            ),
            ToolSpec(
                name="embed_sequence",
                description="Return residue-level embeddings for a protein sequence.",
                inputs={"sequence": "str", "model": "str"},
                outputs={"embeddings": "list[list[float]]"},
            ),
            ToolSpec(
                name="score_binding",
                description="Score protein-ligand or protein-protein binding (placeholder).",
                inputs={"receptor_pdb": "str", "ligand_smiles": "str"},
                outputs={"score": "float"},
            ),
        ]

    def run_tool(self, tool_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if not self.available():
            return self.unavailable(tool_name)
        return self.not_implemented(tool_name)


plugin = BioNeMoPlugin()
