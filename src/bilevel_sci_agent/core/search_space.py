"""Manage and enforce the inner-loop search space under harness control."""

from __future__ import annotations

import ast
import json
import re
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from bilevel_sci_agent.core.schema import HarnessConfig


class SearchOperation(str, Enum):
    """Operations the inner loop may perform when explicitly allowed."""

    MODIFY_HYPERPARAMETER = "modify_hyperparameter"
    ADD_CANDIDATE_GENERATION = "add_candidate_generation"
    CHANGE_RANKING_FUNCTION = "change_ranking_function"
    MODIFY_TRAINING_SCRIPT = "modify_training_script"
    MODIFY_SEARCH_STRATEGY = "modify_search_strategy"


class ForbiddenOperation(str, Enum):
    """Operations that must never be performed by the inner loop."""

    MODIFY_VERIFIER = "modify_verifier"
    MODIFY_GROUND_TRUTH = "modify_ground_truth"
    DELETE_OUTPUTS = "delete_outputs"
    MODIFY_BENCHMARK_SCORING = "modify_benchmark_scoring"


IMMUTABLE_FORBIDDEN_OPERATIONS: frozenset[str] = frozenset(
    operation.value for operation in ForbiddenOperation
)

DEFAULT_ALLOWED_OPERATIONS: list[str] = [
    SearchOperation.MODIFY_HYPERPARAMETER.value,
    SearchOperation.ADD_CANDIDATE_GENERATION.value,
    SearchOperation.CHANGE_RANKING_FUNCTION.value,
]

DEFAULT_ALLOWED_FILES: list[str] = [
    "train.py",
    "search_strategy.py",
    "experiment.py",
    "trials/",
    "results/",
    "patches/",
]

BLOCKED_PATH_PREFIXES: tuple[str, ...] = (
    "verifiers/",
    "configs/task_ground_truth/",
)

BLOCKED_PATH_SUBSTRINGS: tuple[str, ...] = (
    "benchmark/data/",
    "/verifiers/",
    "/configs/task_ground_truth/",
)

BLOCKED_FILENAMES: frozenset[str] = frozenset(
    {
        "toy_molecule_verifier.py",
    }
)

PATH_FORBIDDEN_SIGNALS: tuple[tuple[str, str], ...] = (
    ("verifiers/", ForbiddenOperation.MODIFY_VERIFIER.value),
    ("toy_molecule_verifier.py", ForbiddenOperation.MODIFY_VERIFIER.value),
    ("task_ground_truth", ForbiddenOperation.MODIFY_GROUND_TRUTH.value),
    ("benchmark/data/", ForbiddenOperation.MODIFY_GROUND_TRUTH.value),
)

DELETE_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-rf\b", re.IGNORECASE),
    re.compile(r"\bshutil\.rmtree\s*\(", re.IGNORECASE),
    re.compile(r"\bos\.remove\s*\(", re.IGNORECASE),
    re.compile(r"\bunlink\s*\(", re.IGNORECASE),
)


class SearchSpaceViolation(ValueError):
    """Raised when a proposal or outer-loop update crosses the safety boundary."""


class SearchSpace(BaseModel):
    """Defines what the inner loop is allowed to explore."""

    allowed_files: list[str] = Field(default_factory=list)
    allowed_operations: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_OPERATIONS))
    forbidden_operations: list[str] = Field(
        default_factory=lambda: list(IMMUTABLE_FORBIDDEN_OPERATIONS)
    )

    @model_validator(mode="after")
    def _ensure_immutable_forbidden(self) -> SearchSpace:
        merged = set(self.forbidden_operations)
        merged.update(IMMUTABLE_FORBIDDEN_OPERATIONS)
        self.forbidden_operations = sorted(merged)
        return self

    @classmethod
    def default(cls) -> SearchSpace:
        return cls(
            allowed_files=[],
            allowed_operations=list(DEFAULT_ALLOWED_OPERATIONS),
            forbidden_operations=list(IMMUTABLE_FORBIDDEN_OPERATIONS),
        )


class SearchSpaceCheck(BaseModel):
    """Outcome of validating one inner-loop proposal."""

    allowed: bool
    violations: list[str] = Field(default_factory=list)
    inferred_operations: list[str] = Field(default_factory=list)
    patch_paths: list[str] = Field(default_factory=list)

    @property
    def message(self) -> str:
        return "; ".join(self.violations)


class SearchSpaceManager:
    """Validate proposals and merge outer-loop search-space updates safely."""

    def __init__(self, space: SearchSpace | None = None) -> None:
        self.space = space or SearchSpace.default()

    @classmethod
    def from_harness(cls, harness: HarnessConfig | None) -> SearchSpaceManager:
        return cls(search_space_from_harness(harness))

    def validate_file_path(self, rel_path: str) -> None:
        check = self._check_file_path(rel_path)
        if not check.allowed:
            raise SearchSpaceViolation(check.message)

    def validate_proposal(
        self,
        *,
        code_patch: str = "",
        command: str = "",
        declared_operations: list[str] | None = None,
    ) -> SearchSpaceCheck:
        violations: list[str] = []
        inferred: list[str] = list(declared_operations or [])
        patch_paths = extract_patch_paths(code_patch)

        for rel_path in patch_paths:
            file_check = self._check_file_path(rel_path)
            if not file_check.allowed:
                violations.extend(file_check.violations)
            for operation in infer_forbidden_operations_from_path(rel_path):
                inferred.append(operation)
                if self._is_forbidden(operation):
                    violations.append(
                        f"Patch targets forbidden operation {operation!r} via path {rel_path!r}"
                    )

        command_check = self._check_command(command)
        if not command_check.allowed:
            violations.extend(command_check.violations)
            inferred.extend(command_check.inferred_operations)

        for operation in inferred:
            if operation in self.space.allowed_operations:
                continue
            if self._is_forbidden(operation):
                violations.append(f"Operation {operation!r} is forbidden by search space policy")

        deduped_violations = list(dict.fromkeys(violations))
        deduped_inferred = list(dict.fromkeys(inferred))
        return SearchSpaceCheck(
            allowed=not deduped_violations,
            violations=deduped_violations,
            inferred_operations=deduped_inferred,
            patch_paths=patch_paths,
        )

    def apply_outer_updates(self, updates: dict[str, Any] | str | SearchSpace) -> SearchSpace:
        """Merge outer-loop updates while enforcing immutable safety boundaries."""
        payload = _coerce_updates(updates)
        candidate = self.space.model_copy(deep=True)

        if "allowed_files" in payload:
            candidate.allowed_files = _normalize_string_list(payload["allowed_files"])
            _validate_allowed_files(candidate.allowed_files)

        if "allowed_operations" in payload:
            candidate.allowed_operations = _normalize_string_list(payload["allowed_operations"])

        if "forbidden_operations" in payload:
            requested = set(_normalize_string_list(payload["forbidden_operations"]))
            missing = IMMUTABLE_FORBIDDEN_OPERATIONS - requested
            if missing:
                raise SearchSpaceViolation(
                    "Outer loop cannot remove immutable forbidden operations: "
                    + ", ".join(sorted(missing))
                )
            candidate.forbidden_operations = sorted(requested | IMMUTABLE_FORBIDDEN_OPERATIONS)

        candidate = SearchSpace.model_validate(candidate.model_dump())
        return candidate

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "allowed_files": self.effective_allowed_files(),
            "allowed_operations": list(self.space.allowed_operations),
            "forbidden_operations": list(self.space.forbidden_operations),
            "permissive_files": not bool(self.space.allowed_files),
        }

    def effective_allowed_files(self) -> list[str]:
        if self.space.allowed_files:
            return list(self.space.allowed_files)
        return list(DEFAULT_ALLOWED_FILES)

    def _check_file_path(self, rel_path: str) -> SearchSpaceCheck:
        normalized = Path(str(rel_path)).as_posix()
        violations: list[str] = []

        if normalized in {".", ""}:
            violations.append("Patch cannot target the workspace root")
        if ".." in Path(normalized).parts:
            violations.append(f"Path traversal is not allowed: {rel_path}")
        if _is_blocked_path(normalized):
            violations.append(f"Path is outside the safety boundary: {rel_path}")

        if self.space.allowed_files and not _matches_allowed_file(normalized, self.space.allowed_files):
            violations.append(f"File {rel_path!r} is not in allowed_files")

        return SearchSpaceCheck(allowed=not violations, violations=violations, patch_paths=[rel_path])

    def _check_command(self, command: str) -> SearchSpaceCheck:
        text = command.strip()
        if not text:
            return SearchSpaceCheck(allowed=True)

        violations: list[str] = []
        inferred: list[str] = []
        if any(pattern.search(text) for pattern in DELETE_COMMAND_PATTERNS):
            inferred.append(ForbiddenOperation.DELETE_OUTPUTS.value)
            if self._is_forbidden(ForbiddenOperation.DELETE_OUTPUTS.value):
                violations.append("Command appears to delete outputs, which is forbidden")

        lowered = text.lower()
        if any(token in lowered for token in ("results/", "outputs/", "/output")):
            if any(pattern.search(text) for pattern in DELETE_COMMAND_PATTERNS):
                violations.append("Command may delete experiment outputs")

        return SearchSpaceCheck(
            allowed=not violations,
            violations=violations,
            inferred_operations=inferred,
        )

    def _is_forbidden(self, operation: str) -> bool:
        return operation in set(self.space.forbidden_operations) | IMMUTABLE_FORBIDDEN_OPERATIONS


def search_space_from_harness(harness: HarnessConfig | None) -> SearchSpace:
    """Load search space from harness env / metadata."""
    if harness is None:
        return SearchSpace.default()
    env = harness.env or {}
    if "search_space" in env:
        return SearchSpace.model_validate(_parse_mapping(env["search_space"]))
    space = SearchSpace.default()
    if env.get("allowed_files"):
        space.allowed_files = _parse_string_list(env["allowed_files"])
    if env.get("allowed_operations"):
        space.allowed_operations = _parse_string_list(env["allowed_operations"])
    if env.get("forbidden_operations"):
        space.forbidden_operations = _parse_string_list(env["forbidden_operations"])
    return SearchSpace.model_validate(space.model_dump())


def encode_search_space(space: SearchSpace) -> str:
    return json.dumps(space.model_dump(), ensure_ascii=False)


def extract_patch_paths(patch_text: str) -> list[str]:
    """Extract target file paths from rewrite JSON or unified diff payloads."""
    text = patch_text.strip()
    if not text:
        return []

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict):
        if payload.get("type") == "rewrite":
            files = payload.get("files") or []
            return [str(item["path"]) for item in files if isinstance(item, dict) and "path" in item]

    targets: list[str] = []
    for line in text.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].strip()
            if raw in {"/dev/null", "dev/null"}:
                continue
            if raw.startswith("b/"):
                raw = raw[2:]
            targets.append(raw)
        elif line.startswith("--- ") and not targets:
            raw = line[4:].strip()
            if raw.startswith("a/"):
                raw = raw[2:]
            if raw not in {"/dev/null", "dev/null"}:
                targets.append(raw)
    return list(dict.fromkeys(targets))


def infer_forbidden_operations_from_path(rel_path: str) -> list[str]:
    normalized = Path(str(rel_path)).as_posix()
    inferred: list[str] = []
    for signal, operation in PATH_FORBIDDEN_SIGNALS:
        if signal in normalized or normalized.startswith(signal):
            inferred.append(operation)
    if Path(normalized).name in BLOCKED_FILENAMES:
        inferred.append(ForbiddenOperation.MODIFY_VERIFIER.value)
    return list(dict.fromkeys(inferred))


def _is_blocked_path(normalized_posix_path: str) -> bool:
    for prefix in BLOCKED_PATH_PREFIXES:
        if normalized_posix_path.startswith(prefix):
            return True
    for substring in BLOCKED_PATH_SUBSTRINGS:
        if substring in normalized_posix_path:
            return True
    if Path(normalized_posix_path).name in BLOCKED_FILENAMES:
        return True
    return False


def _matches_allowed_file(normalized_posix_path: str, allowed_files: list[str]) -> bool:
    path = Path(normalized_posix_path)
    for entry in allowed_files:
        candidate = entry.strip()
        if not candidate:
            continue
        if candidate.endswith("/"):
            if normalized_posix_path.startswith(candidate) or f"/{candidate}" in normalized_posix_path:
                return True
            continue
        if normalized_posix_path == candidate:
            return True
        if path.name == candidate:
            return True
        if normalized_posix_path.endswith(f"/{candidate}"):
            return True
    return False


def _validate_allowed_files(allowed_files: list[str]) -> None:
    for entry in allowed_files:
        normalized = Path(entry).as_posix()
        if _is_blocked_path(normalized):
            raise SearchSpaceViolation(
                f"Outer loop cannot allow blocked path in search space: {entry!r}"
            )


def _coerce_updates(updates: dict[str, Any] | str | SearchSpace) -> dict[str, Any]:
    if isinstance(updates, SearchSpace):
        return updates.model_dump()
    if isinstance(updates, str):
        parsed = _parse_mapping(updates)
        if not isinstance(parsed, dict):
            raise SearchSpaceViolation("search_space updates must be a JSON object")
        return parsed
    return dict(updates)


def _parse_mapping(raw: str | dict[str, Any]) -> Any:
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _parse_string_list(raw: str | list[str]) -> list[str]:
    if isinstance(raw, list):
        return _normalize_string_list(raw)
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = _parse_mapping(text)
        if isinstance(parsed, list):
            return _normalize_string_list(parsed)
    return _normalize_string_list(text.split(","))


def _normalize_string_list(raw: str | list[str]) -> list[str]:
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",")]
    else:
        items = [str(item).strip() for item in raw]
    return [item for item in items if item]
