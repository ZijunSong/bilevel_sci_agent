"""Tests for mock molecule tools."""

import pytest

from bilevel_sci_agent.tools.base import ToolBackend, get_molecule_tools
from bilevel_sci_agent.tools.molecule_tools import (
    MockMoleculeTools,
    compute_mock_qed,
    mutate_smiles,
    rank_candidates,
    validate_smiles,
)


def test_validate_smiles_accepts_simple_molecule() -> None:
    result = validate_smiles("c1ccccc1")
    assert result.success is True
    assert result.value is True


def test_validate_smiles_rejects_invalid_chars() -> None:
    result = validate_smiles("not_a_smiles!")
    assert result.success is False
    assert result.error is not None


def test_compute_mock_qed_is_deterministic() -> None:
    a = compute_mock_qed("CCO")
    b = compute_mock_qed("CCO")
    assert a.success is True
    assert a.value == b.value
    assert 0.0 <= a.value <= 1.0


def test_compute_mock_sa_score_range() -> None:
    tools = MockMoleculeTools()
    result = tools.compute_mock_sa_score("CC(=O)O")
    assert result.success is True
    assert 1.0 <= result.value <= 10.0


def test_mutate_smiles_returns_valid_smiles() -> None:
    result = mutate_smiles("CCO")
    assert result.success is True
    assert validate_smiles(result.value).success is True
    assert result.value != ""


def test_rank_candidates_orders_by_qed() -> None:
    candidates = ["CCO", "c1ccccc1", "CC(=O)O"]
    result = rank_candidates(candidates)
    assert result.success is True
    assert len(result.value) == 3
    scores = [item["mock_qed"] for item in result.value]
    assert scores == sorted(scores, reverse=True)
    assert result.value[0]["rank"] == 1


def test_get_molecule_tools_mock_backend() -> None:
    tools = get_molecule_tools(ToolBackend.MOCK)
    assert tools.backend == ToolBackend.MOCK


def test_reserved_backend_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="rdkit"):
        get_molecule_tools(ToolBackend.RDKIT)
