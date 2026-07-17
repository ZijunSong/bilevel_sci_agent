"""Base interfaces for AI4S tool integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ToolBackend(str, Enum):
    """Execution backend for scientific tools."""

    MOCK = "mock"
    RDKIT = "rdkit"
    BIONEMO = "bionemo"
    CHEMCROW = "chemcrow"
    OPENMM = "openmm"
    PYSCF = "pyscf"


class ToolResult(BaseModel, Generic[T]):
    """Standard wrapper for tool outputs."""

    success: bool
    value: T | None = None
    error: str | None = None
    backend: ToolBackend = ToolBackend.MOCK
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, value: T, *, backend: ToolBackend = ToolBackend.MOCK, **metadata: Any) -> ToolResult[T]:
        return cls(success=True, value=value, backend=backend, metadata=metadata)

    @classmethod
    def fail(cls, error: str, *, backend: ToolBackend = ToolBackend.MOCK) -> ToolResult[T]:
        return cls(success=False, error=error, backend=backend)


class BaseSciTool(ABC):
    """Abstract scientific tool with pluggable backends."""

    name: str = "sci_tool"
    backend: ToolBackend = ToolBackend.MOCK

    @abstractmethod
    def describe(self) -> dict[str, str]:
        """Return human-readable tool metadata for agent prompts."""

    def backend_name(self) -> str:
        return self.backend.value


class MoleculeToolProtocol(ABC):
    """Molecule manipulation and scoring tool contract."""

    backend: ToolBackend

    @abstractmethod
    def validate_smiles(self, smiles: str) -> ToolResult[bool]:
        ...

    @abstractmethod
    def compute_mock_qed(self, smiles: str) -> ToolResult[float]:
        ...

    @abstractmethod
    def compute_mock_sa_score(self, smiles: str) -> ToolResult[float]:
        ...

    @abstractmethod
    def mutate_smiles(self, smiles: str) -> ToolResult[str]:
        ...

    @abstractmethod
    def rank_candidates(self, candidates: list[str]) -> ToolResult[list[dict[str, Any]]]:
        ...


def get_molecule_tools(backend: ToolBackend = ToolBackend.MOCK) -> MoleculeToolProtocol:
    """Factory for molecule tools; non-mock backends are reserved for future work."""
    if backend == ToolBackend.MOCK:
        from bilevel_sci_agent.tools.molecule_tools import MockMoleculeTools

        return MockMoleculeTools()
    raise NotImplementedError(
        f"Backend {backend.value!r} is not implemented yet. "
        "Reserved for RDKit, BioNeMo, ChemCrow, OpenMM, PySCF integrations."
    )
