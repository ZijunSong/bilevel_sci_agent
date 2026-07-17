"""Mock molecule tools for toy AI4S workflows."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from bilevel_sci_agent.tools.base import (
    BaseSciTool,
    MoleculeToolProtocol,
    ToolBackend,
    ToolResult,
)

SMILES_PATTERN = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#/\\%.]+$")
_MUTATION_OPS = ("replace_atom", "append_methyl", "add_branch", "swap_case")


def validate_smiles(smiles: str) -> ToolResult[bool]:
    """Validate SMILES syntax with lightweight mock rules."""
    return get_default_molecule_tools().validate_smiles(smiles)


def compute_mock_qed(smiles: str) -> ToolResult[float]:
    """Compute deterministic pseudo-QED in [0, 1]."""
    return get_default_molecule_tools().compute_mock_qed(smiles)


def compute_mock_sa_score(smiles: str) -> ToolResult[float]:
    """Compute deterministic pseudo synthetic-accessibility score."""
    return get_default_molecule_tools().compute_mock_sa_score(smiles)


def mutate_smiles(smiles: str) -> ToolResult[str]:
    """Apply one deterministic mutation to a SMILES string."""
    return get_default_molecule_tools().mutate_smiles(smiles)


def rank_candidates(candidates: list[str]) -> ToolResult[list[dict[str, Any]]]:
    """Rank candidate SMILES by mock QED (higher is better)."""
    return get_default_molecule_tools().rank_candidates(candidates)


def get_default_molecule_tools() -> MockMoleculeTools:
    return MockMoleculeTools()


class MockMoleculeTools(BaseSciTool, MoleculeToolProtocol):
    """Deterministic mock molecule tools without external chemistry libraries."""

    name = "mock_molecule_tools"
    backend = ToolBackend.MOCK

    def describe(self) -> dict[str, str]:
        return {
            "name": self.name,
            "backend": self.backend.value,
            "capabilities": "validate_smiles, compute_mock_qed, compute_mock_sa_score, mutate_smiles, rank_candidates",
            "note": "Mock backend for development; replace with RDKit/BioNeMo/ChemCrow backends later.",
        }

    def validate_smiles(self, smiles: str) -> ToolResult[bool]:
        normalized = smiles.strip()
        if not normalized:
            return ToolResult.fail("SMILES must be a non-empty string")
        if len(normalized) > 512:
            return ToolResult.fail("SMILES exceeds maximum mock length of 512")
        if not SMILES_PATTERN.match(normalized):
            return ToolResult.fail(f"Invalid SMILES character set: {smiles!r}")
        if normalized.count("(") != normalized.count(")"):
            return ToolResult.fail("Unbalanced parentheses in SMILES")
        if normalized.count("[") != normalized.count("]"):
            return ToolResult.fail("Unbalanced brackets in SMILES")
        return ToolResult.ok(True, backend=self.backend)

    def compute_mock_qed(self, smiles: str) -> ToolResult[float]:
        validation = self.validate_smiles(smiles)
        if not validation.success:
            return ToolResult.fail(validation.error or "Invalid SMILES")
        normalized = smiles.strip()
        char_sum = sum(ord(ch) for ch in normalized)
        base = (char_sum % 700) / 1000.0 + 0.2
        aromatic_bonus = min(normalized.count("c") + normalized.count("n"), 8) * 0.035
        branch_penalty = normalized.count("(") * 0.015
        length_penalty = max(0, len(normalized) - 28) * 0.004
        raw = base + aromatic_bonus - branch_penalty - length_penalty
        return ToolResult.ok(round(max(0.0, min(1.0, raw)), 4), backend=self.backend)

    def compute_mock_sa_score(self, smiles: str) -> ToolResult[float]:
        """Return pseudo synthetic accessibility in [1, 10]; lower is easier."""
        validation = self.validate_smiles(smiles)
        if not validation.success:
            return ToolResult.fail(validation.error or "Invalid SMILES")
        normalized = smiles.strip()
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
        base = 1.0 + (int(digest[:8], 16) % 700) / 100.0
        complexity = normalized.count("(") * 0.45 + normalized.count("[") * 0.35
        length_term = max(0, len(normalized) - 20) * 0.05
        score = base + complexity + length_term
        return ToolResult.ok(round(max(1.0, min(10.0, score)), 3), backend=self.backend)

    def mutate_smiles(self, smiles: str) -> ToolResult[str]:
        validation = self.validate_smiles(smiles)
        if not validation.success:
            return ToolResult.fail(validation.error or "Invalid SMILES")
        normalized = smiles.strip()
        op_index = sum(ord(ch) for ch in normalized) % len(_MUTATION_OPS)
        op = _MUTATION_OPS[op_index]

        if op == "replace_atom" and len(normalized) > 0:
            idx = op_index % len(normalized)
            chars = list(normalized)
            chars[idx] = "C" if chars[idx].lower() != "c" else "c"
            mutated = "".join(chars)
        elif op == "append_methyl":
            mutated = normalized + "C"
        elif op == "add_branch":
            mutated = f"{normalized}(C)" if not normalized.endswith(")") else f"({normalized})"
        else:
            mutated = normalized.swapcase()

        revalidation = self.validate_smiles(mutated)
        if not revalidation.success:
            return ToolResult.fail(f"Mutation produced invalid SMILES: {mutated!r}")
        return ToolResult.ok(mutated, backend=self.backend, operation=op)

    def rank_candidates(self, candidates: list[str]) -> ToolResult[list[dict[str, Any]]]:
        if not candidates:
            return ToolResult.fail("Candidate list must be non-empty")

        ranked: list[dict[str, Any]] = []
        for smiles in candidates:
            qed = self.compute_mock_qed(smiles)
            sa = self.compute_mock_sa_score(smiles)
            if not qed.success or qed.value is None:
                return ToolResult.fail(qed.error or f"Failed to score candidate {smiles!r}")
            if not sa.success or sa.value is None:
                return ToolResult.fail(sa.error or f"Failed to score SA for {smiles!r}")
            ranked.append(
                {
                    "smiles": smiles.strip(),
                    "mock_qed": qed.value,
                    "mock_sa_score": sa.value,
                }
            )
        ranked.sort(key=lambda item: (item["mock_qed"], -item["mock_sa_score"]), reverse=True)
        for index, item in enumerate(ranked, start=1):
            item["rank"] = index
        return ToolResult.ok(ranked, backend=self.backend, count=len(ranked))


class RDKitMoleculeTools(MockMoleculeTools):
    """Placeholder for future RDKit-backed implementation."""

    name = "rdkit_molecule_tools"
    backend = ToolBackend.RDKIT

    def compute_mock_qed(self, smiles: str) -> ToolResult[float]:
        raise NotImplementedError("RDKit backend not wired yet")


class BioNeMoMoleculeTools(MockMoleculeTools):
    backend = ToolBackend.BIONEMO

    def compute_mock_qed(self, smiles: str) -> ToolResult[float]:
        raise NotImplementedError("BioNeMo backend not wired yet")


class ChemCrowMoleculeTools(MockMoleculeTools):
    backend = ToolBackend.CHEMCROW

    def mutate_smiles(self, smiles: str) -> ToolResult[str]:
        raise NotImplementedError("ChemCrow backend not wired yet")
