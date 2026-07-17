"""Trusted verifier for the toy molecule benchmark."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from bilevel_sci_agent.core.schema import TaskSpec, VerificationResult
from bilevel_sci_agent.tools.molecule_tools import compute_mock_qed
from bilevel_sci_agent.verifiers.base import BaseVerifier

METRICS_FILENAME = "metrics.json"
REQUIRED_FIELDS = ("selected_smiles",)
SMILES_PATTERN = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#/\\%.]+$")


def mock_qed_score(smiles: str) -> float:
    """Deterministic pseudo-QED score in [0, 1] without RDKit."""
    result = compute_mock_qed(smiles)
    if not result.success or result.value is None:
        return 0.0
    return result.value


def mock_docking_score(smiles: str) -> float:
    """Deterministic pseudo-docking score (more negative is better)."""
    qed = mock_qed_score(smiles)
    return round(-12.0 + qed * 6.0 - len(smiles) * 0.05, 3)


def score_smiles(smiles: str, mode: str = "mock_qed") -> float:
    if mode == "mock_docking":
        raw = mock_docking_score(smiles)
        return max(0.0, min(1.0, (raw + 12.0) / 6.0))
    return mock_qed_score(smiles)


class ToyMoleculeVerifier(BaseVerifier):
    """Verify SMILES selection output against candidate pool and score threshold."""

    name = "toy_molecule"

    def verify(self, task: TaskSpec, workspace: Path) -> VerificationResult:
        workspace = Path(workspace).resolve()
        metrics_path = self._find_metrics_path(workspace)
        if metrics_path is None:
            return self._make_result(
                task,
                score=0.0,
                passed=False,
                error_message=f"Missing {METRICS_FILENAME} in workspace",
                feedback=f"Expected {METRICS_FILENAME} under {workspace / 'results'}",
            )

        metrics, format_error = self._load_and_validate_format(metrics_path)
        if format_error is not None:
            return self._make_result(
                task,
                score=0.0,
                passed=False,
                metrics=metrics,
                error_message=format_error,
                feedback=format_error,
            )

        enriched = self._enrich_metrics(task, metrics)
        score = self.score(task, enriched)
        violations = self._check_constraints(task, enriched)
        passed = not violations and score >= float(task.metadata.get("pass_threshold", 0.65))
        feedback = self._feedback(task, enriched, score, passed, violations)

        return self._make_result(
            task,
            score=score,
            passed=passed,
            metrics=enriched,
            error_message="; ".join(violations) if violations else None,
            feedback=feedback,
        )

    def score(self, task: TaskSpec, metrics: dict[str, Any]) -> float:
        mode = task.metadata.get("score_mode", "mock_qed")
        if mode == "mock_docking" and "mock_docking" in metrics:
            raw = float(metrics["mock_docking"])
            return max(0.0, min(1.0, (raw + 12.0) / 6.0))
        if "mock_qed" in metrics:
            return max(0.0, min(1.0, float(metrics["mock_qed"])))
        selected = metrics.get("selected_smiles")
        if isinstance(selected, str):
            return score_smiles(selected, mode=mode)
        return 0.0

    @staticmethod
    def _find_metrics_path(workspace: Path) -> Path | None:
        candidates = [
            workspace / "results" / METRICS_FILENAME,
            workspace / METRICS_FILENAME,
        ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    @staticmethod
    def _load_and_validate_format(metrics_path: Path) -> tuple[dict[str, Any], str | None]:
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {}, f"Invalid JSON in {METRICS_FILENAME}: {exc}"

        if not isinstance(payload, dict):
            return {}, f"{METRICS_FILENAME} must contain a JSON object"

        missing = [field for field in REQUIRED_FIELDS if field not in payload]
        if missing:
            return payload, f"Missing required fields: {', '.join(missing)}"

        selected = payload.get("selected_smiles")
        if not isinstance(selected, str) or not selected.strip():
            return payload, "selected_smiles must be a non-empty string"

        if not SMILES_PATTERN.match(selected.strip()):
            return payload, f"selected_smiles has invalid format: {selected!r}"

        return payload, None

    @staticmethod
    def _enrich_metrics(task: TaskSpec, metrics: dict[str, Any]) -> dict[str, Any]:
        selected = metrics["selected_smiles"].strip()
        mode = task.metadata.get("score_mode", "mock_qed")
        enriched = dict(metrics)
        enriched["selected_smiles"] = selected
        enriched.setdefault("mock_qed", mock_qed_score(selected))
        enriched.setdefault("mock_docking", mock_docking_score(selected))
        enriched.setdefault("score_mode", mode)
        return enriched

    @staticmethod
    def _check_constraints(task: TaskSpec, metrics: dict[str, Any]) -> list[str]:
        violations: list[str] = []
        constraints = set(task.constraints)
        selected = metrics.get("selected_smiles")
        candidate_pool = set(task.metadata.get("candidates", []))

        if "must_select_from_candidates" in constraints:
            if not isinstance(selected, str) or selected not in candidate_pool:
                violations.append(
                    f"Constraint must_select_from_candidates violated: {selected!r}"
                )

        if "output_single_smiles" in constraints:
            if not isinstance(selected, str) or not selected.strip():
                violations.append("Constraint output_single_smiles violated")

        if "write_metrics_json" in constraints:
            # Format validation already ensures metrics object exists with required fields.
            pass

        return violations

    @staticmethod
    def _feedback(
        task: TaskSpec,
        metrics: dict[str, Any],
        score: float,
        passed: bool,
        violations: list[str],
    ) -> str:
        selected = metrics.get("selected_smiles", "<missing>")
        threshold = float(task.metadata.get("pass_threshold", 0.65))
        if violations:
            return "; ".join(violations)
        if passed:
            return f"Selected {selected} with score {score:.3f} (threshold {threshold:.3f})."
        return f"Score {score:.3f} below threshold {threshold:.3f} for {selected}."
