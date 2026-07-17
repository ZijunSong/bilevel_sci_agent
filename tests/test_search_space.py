"""Tests for inner-loop search space management."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.core.harness import HarnessRegistry
from bilevel_sci_agent.core.schema import HarnessConfig
from bilevel_sci_agent.core.search_space import (
    ForbiddenOperation,
    SearchSpace,
    SearchSpaceManager,
    SearchSpaceViolation,
    encode_search_space,
    extract_patch_paths,
    search_space_from_harness,
)


def _harness(**env: str) -> HarnessConfig:
    return HarnessConfig(
        harness_id="h1",
        task_id="task-001",
        env=env,
    )


def _rewrite_patch(path: str, content: str = "x = 1\n") -> str:
    return json.dumps(
        {
            "type": "rewrite",
            "files": [{"path": path, "content": content}],
        }
    )


def test_default_search_space_keeps_immutable_forbidden() -> None:
    space = SearchSpace.default()
    assert ForbiddenOperation.MODIFY_VERIFIER.value in space.forbidden_operations
    assert ForbiddenOperation.DELETE_OUTPUTS.value in space.forbidden_operations


def test_permissive_mode_allows_workspace_files() -> None:
    manager = SearchSpaceManager(SearchSpace.default())
    check = manager.validate_proposal(code_patch=_rewrite_patch("experiment.py"))
    assert check.allowed is True


def test_restricted_allowed_files_blocks_other_paths() -> None:
    space = SearchSpace(
        allowed_files=["train.py", "search_strategy.py"],
        allowed_operations=["modify_hyperparameter"],
    )
    manager = SearchSpaceManager(space)

    allowed = manager.validate_proposal(code_patch=_rewrite_patch("train.py"))
    blocked = manager.validate_proposal(code_patch=_rewrite_patch("experiment.py"))

    assert allowed.allowed is True
    assert blocked.allowed is False
    assert "allowed_files" in blocked.message


def test_verifier_paths_trigger_forbidden_operation() -> None:
    manager = SearchSpaceManager(SearchSpace.default())
    check = manager.validate_proposal(code_patch=_rewrite_patch("verifiers/toy.py"))
    assert check.allowed is False
    assert ForbiddenOperation.MODIFY_VERIFIER.value in check.inferred_operations


def test_delete_outputs_command_blocked() -> None:
    manager = SearchSpaceManager(SearchSpace.default())
    check = manager.validate_proposal(command="rm -rf results/")
    assert check.allowed is False
    assert "delete outputs" in check.message.lower()


def test_extract_patch_paths_for_rewrite_and_diff() -> None:
    rewrite_paths = extract_patch_paths(_rewrite_patch("train.py"))
    assert rewrite_paths == ["train.py"]

    diff = "\n".join(
        [
            "--- train.py",
            "+++ train.py",
            "@@ -1 +1 @@",
            "-old",
            "+new",
            "",
        ]
    )
    assert extract_patch_paths(diff) == ["train.py"]


def test_outer_loop_can_expand_allowed_files_within_boundary() -> None:
    manager = SearchSpaceManager(
        SearchSpace(allowed_files=["train.py"], allowed_operations=["modify_hyperparameter"])
    )
    updated = manager.apply_outer_updates(
        {"allowed_files": ["train.py", "search_strategy.py"]}
    )
    assert updated.allowed_files == ["train.py", "search_strategy.py"]


def test_outer_loop_cannot_allow_verifier_paths() -> None:
    manager = SearchSpaceManager(SearchSpace.default())
    with pytest.raises(SearchSpaceViolation, match="blocked path"):
        manager.apply_outer_updates({"allowed_files": ["verifiers/toy.py"]})


def test_outer_loop_cannot_remove_immutable_forbidden() -> None:
    manager = SearchSpaceManager(SearchSpace.default())
    with pytest.raises(SearchSpaceViolation, match="immutable"):
        manager.apply_outer_updates({"forbidden_operations": ["modify_verifier"]})


def test_search_space_from_harness_json() -> None:
    payload = {
        "allowed_files": ["train.py", "search_strategy.py"],
        "allowed_operations": ["modify_hyperparameter", "change_ranking_function"],
        "forbidden_operations": list(SearchSpace.default().forbidden_operations),
    }
    harness = _harness(search_space=encode_search_space(SearchSpace.model_validate(payload)))
    loaded = search_space_from_harness(harness)
    assert loaded.allowed_files == ["train.py", "search_strategy.py"]
    assert "change_ranking_function" in loaded.allowed_operations


def test_outer_registry_versions_search_space(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    base = registry.create_base("task-001")
    child = registry.create_version(
        base,
        change_reason="tighten search space",
        updates={
            "search_space": encode_search_space(
                SearchSpace(
                    allowed_files=["train.py", "search_strategy.py"],
                    allowed_operations=["modify_hyperparameter"],
                )
            )
        },
    )
    config = child.to_harness_config()
    loaded = SearchSpaceManager.from_harness(config)
    assert loaded.space.allowed_files == ["train.py", "search_strategy.py"]


def test_to_prompt_dict_marks_permissive_mode() -> None:
    manager = SearchSpaceManager(SearchSpace.default())
    payload = manager.to_prompt_dict()
    assert payload["permissive_files"] is True
    assert "modify_hyperparameter" in payload["allowed_operations"]
