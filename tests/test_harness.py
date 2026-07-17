"""Tests for versioned harness registry."""

import json
from pathlib import Path

import pytest

from bilevel_sci_agent.core.harness import HarnessRegistry, HarnessVersion
from bilevel_sci_agent.core.schema import HarnessConfig


def test_create_base_and_version_chain(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    base = registry.create_base(
        "task-001",
        change_reason="initial",
        inner_prompt_version="v1",
        max_inner_iters=20,
    )
    assert base.harness_id == "h001"
    assert base.parent_id is None
    assert base.task_id == "task-001"

    child = registry.create_version(
        base,
        change_reason="increase search budget",
        updates={"max_inner_iters": 30, "retry_policy": "exponential"},
    )
    assert child.harness_id == "h002"
    assert child.parent_id == "h001"
    assert child.max_inner_iters == 30
    assert child.change_reason == "increase search budget"

    lineage = registry.lineage(child.harness_id)
    assert [item.harness_id for item in lineage] == ["h001", "h002"]


def test_to_harness_config_roundtrip(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    version = registry.create_base(
        "task-001",
        inner_prompt_version="v2",
        max_inner_iters=15,
        retry_policy="simple",
        context_policy="last_k",
        tool_policy="adaptive",
        reflection_enabled=False,
    )
    config = version.to_harness_config()
    assert config.harness_id == "h001"
    assert config.env["max_iterations"] == "15"
    assert config.env["inner_prompt_version"] == "v2"
    assert config.env["context_policy"] == "last_k"
    assert config.env["reflection_enabled"] == "False"

    restored = HarnessVersion.from_harness_config(config, change_reason="restored")
    assert restored.max_inner_iters == 15
    assert restored.inner_prompt_version == "v2"


def test_rollback_sets_active_version(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    base = registry.create_base("task-001")
    child = registry.create_version(base, change_reason="experiment", updates={"max_inner_iters": 25})
    registry.save(child, active=True)

    assert registry.get_active("task-001").harness_id == "h002"
    rolled = registry.rollback("task-001", "h001")
    assert rolled.harness_id == "h001"
    assert registry.get_active("task-001").harness_id == "h001"


def test_list_versions_for_task(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    base = registry.create_base("task-a")
    registry.create_version(base, change_reason="v2", updates={"inner_prompt_version": "v2"})
    registry.create_base("task-b")

    task_a_versions = registry.list_versions("task-a")
    assert len(task_a_versions) == 2
    assert {item.harness_id for item in task_a_versions} == {"h001", "h002"}


def test_registry_persists_to_disk(tmp_path: Path) -> None:
    store = tmp_path / "registry"
    registry = HarnessRegistry(store)
    registry.create_base("task-001", change_reason="persist me")

    reloaded = HarnessRegistry(store)
    version = reloaded.get("h001")
    assert version is not None
    assert version.change_reason == "persist me"
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tasks"]["task-001"]["active_harness_id"] == "h001"


def test_rollback_rejects_foreign_task(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    base = registry.create_base("task-a")
    with pytest.raises(ValueError, match="belongs to task"):
        registry.rollback("task-b", base.harness_id)


def test_get_or_create_from_config(tmp_path: Path) -> None:
    registry = HarnessRegistry(tmp_path / "registry")
    config = HarnessConfig(harness_id="custom-h1", task_id="task-001")
    version = registry.get_or_create_from_config("task-001", config)
    again = registry.get_or_create_from_config("task-001", config)
    assert version.harness_id == again.harness_id == "custom-h1"
