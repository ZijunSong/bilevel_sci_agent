"""Versioned harness configuration and registry."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from bilevel_sci_agent.core.schema import HarnessConfig, _utc_now

RetryPolicy = Literal["simple", "exponential", "none"]
ContextPolicy = Literal["full_history", "last_k", "compressed"]
ToolPolicy = Literal["fixed", "llm_select", "score_based", "adaptive"]


class HarnessVersion(BaseModel):
    """Versioned harness specification for inner-loop search control."""

    harness_id: str
    parent_id: str | None = None
    task_id: str
    change_reason: str = ""
    inner_prompt_version: str = "v1"
    max_inner_iters: int = Field(default=20, ge=1)
    retry_policy: RetryPolicy = "simple"
    context_policy: ContextPolicy = "full_history"
    tool_policy: ToolPolicy = "fixed"
    reflection_enabled: bool = True
    version_index: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=_utc_now)
    working_dir: Path | None = None
    output_dir: Path | None = None
    timeout_seconds: int | None = Field(default=None, ge=1)
    max_retries: int = Field(default=3, ge=0)
    sandbox: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("working_dir", "output_dir", mode="before")
    @classmethod
    def _resolve_paths(cls, value: Path | str | None) -> Path | None:
        if value is None:
            return None
        return Path(value).resolve()

    def to_harness_config(self) -> HarnessConfig:
        """Convert a versioned harness into runtime ``HarnessConfig``."""
        return HarnessConfig(
            harness_id=self.harness_id,
            task_id=self.task_id,
            output_dir=self.output_dir,
            working_dir=self.working_dir,
            max_retries=self.max_retries,
            timeout_seconds=self.timeout_seconds,
            sandbox=self.sandbox,
            env={
                "max_iterations": str(self.max_inner_iters),
                "inner_prompt_version": self.inner_prompt_version,
                "retry_policy": self.retry_policy,
                "context_policy": self.context_policy,
                "tool_policy": self.tool_policy,
                "reflection_enabled": str(self.reflection_enabled),
                **{str(k): str(v) for k, v in self.metadata.items()},
            },
        )

    @classmethod
    def from_harness_config(
        cls,
        config: HarnessConfig,
        *,
        parent_id: str | None = None,
        change_reason: str = "",
        version_index: int = 0,
        inner_prompt_version: str = "v1",
        max_inner_iters: int = 20,
        retry_policy: RetryPolicy = "simple",
        context_policy: ContextPolicy = "full_history",
        tool_policy: ToolPolicy = "fixed",
        reflection_enabled: bool = True,
    ) -> HarnessVersion:
        env = dict(config.env)
        return cls(
            harness_id=config.harness_id,
            parent_id=parent_id,
            task_id=config.task_id or "",
            change_reason=change_reason,
            inner_prompt_version=env.pop("inner_prompt_version", inner_prompt_version),
            max_inner_iters=int(env.pop("max_iterations", max_inner_iters)),
            retry_policy=env.pop("retry_policy", retry_policy),  # type: ignore[arg-type]
            context_policy=env.pop("context_policy", context_policy),  # type: ignore[arg-type]
            tool_policy=env.pop("tool_policy", tool_policy),  # type: ignore[arg-type]
            reflection_enabled=env.pop("reflection_enabled", str(reflection_enabled)).lower() == "true",
            version_index=version_index,
            working_dir=config.working_dir,
            output_dir=config.output_dir,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
            sandbox=config.sandbox,
            metadata=env,
        )

    def apply_updates(self, updates: dict[str, Any]) -> HarnessVersion:
        """Return a new version with selected fields updated."""
        data = self.model_dump()
        inner_loop = dict(updates.get("inner_loop") or {})
        merged = {**updates}
        merged.pop("inner_loop", None)
        merged.update(inner_loop)
        allowed = {
            "inner_prompt_version",
            "max_inner_iters",
            "retry_policy",
            "context_policy",
            "tool_policy",
            "reflection_enabled",
            "timeout_seconds",
            "max_retries",
            "sandbox",
            "working_dir",
            "output_dir",
        }
        for key, value in merged.items():
            if key in allowed:
                data[key] = value
            else:
                data.setdefault("metadata", {})[key] = value
        return HarnessVersion.model_validate(data)


class HarnessRegistry:
    """Persist and manage harness version history with rollback."""

    MANIFEST_FILENAME = "manifest.json"
    VERSIONS_DIRNAME = "versions"

    def __init__(self, store_dir: Path | str) -> None:
        self.store_dir = Path(store_dir).resolve()
        self.versions_dir = self.store_dir / self.VERSIONS_DIRNAME
        self.manifest_path = self.store_dir / self.MANIFEST_FILENAME
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)

    def create_base(
        self,
        task_id: str,
        *,
        change_reason: str = "initial harness",
        **fields: Any,
    ) -> HarnessVersion:
        """Create the first harness version for a task."""
        version = HarnessVersion(
            harness_id=self._next_harness_id(),
            parent_id=None,
            task_id=task_id,
            change_reason=change_reason,
            version_index=0,
            **fields,
        )
        self.save(version, active=True)
        return version

    def get_or_create_from_config(
        self,
        task_id: str,
        config: HarnessConfig,
        *,
        change_reason: str = "imported harness config",
    ) -> HarnessVersion:
        existing = self.get(config.harness_id)
        if existing is not None:
            return existing
        version = HarnessVersion.from_harness_config(
            config,
            parent_id=None,
            change_reason=change_reason,
            version_index=len(self.list_versions(task_id)),
        )
        version.harness_id = config.harness_id
        self.save(version, active=True)
        return version

    def create_version(
        self,
        parent: HarnessVersion | str,
        *,
        change_reason: str,
        updates: dict[str, Any] | None = None,
    ) -> HarnessVersion:
        """Create a child harness version from a parent."""
        parent_version = parent if isinstance(parent, HarnessVersion) else self.get_required(str(parent))
        child = parent_version.apply_updates(updates or {})
        child.harness_id = self._next_harness_id()
        child.parent_id = parent_version.harness_id
        child.change_reason = change_reason
        child.version_index = parent_version.version_index + 1
        child.created_at = datetime.now(timezone.utc)
        self.save(child, active=False)
        return child

    def save(self, version: HarnessVersion, *, active: bool = False) -> Path:
        path = self.versions_dir / f"{version.harness_id}.json"
        path.write_text(version.model_dump_json(indent=2), encoding="utf-8")
        manifest = self._load_manifest()
        task_entry = self._task_entry(version.task_id, manifest)
        if version.harness_id not in task_entry["version_ids"]:
            task_entry["version_ids"].append(version.harness_id)
        task_entry["next_version_index"] = max(
            task_entry.get("next_version_index", 0),
            version.version_index + 1,
        )
        if active:
            task_entry["active_harness_id"] = version.harness_id
        manifest["tasks"][version.task_id] = task_entry
        self._write_manifest(manifest)
        return path

    def get(self, harness_id: str) -> HarnessVersion | None:
        path = self.versions_dir / f"{harness_id}.json"
        if not path.is_file():
            return None
        return HarnessVersion.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def get_required(self, harness_id: str) -> HarnessVersion:
        version = self.get(harness_id)
        if version is None:
            raise KeyError(f"Harness version not found: {harness_id}")
        return version

    def get_active(self, task_id: str) -> HarnessVersion | None:
        entry = self._task_entry(task_id, self._load_manifest(), create=False)
        if entry is None:
            return None
        active_id = entry.get("active_harness_id")
        if not active_id:
            return None
        return self.get(active_id)

    def list_versions(self, task_id: str) -> list[HarnessVersion]:
        entry = self._task_entry(task_id, self._load_manifest(), create=False)
        if entry is None:
            return []
        versions = [self.get(hid) for hid in entry.get("version_ids", [])]
        return [version for version in versions if version is not None]

    def lineage(self, harness_id: str) -> list[HarnessVersion]:
        """Return versions from root to the requested harness."""
        chain: list[HarnessVersion] = []
        current = self.get_required(harness_id)
        while True:
            chain.append(current)
            if current.parent_id is None:
                break
            current = self.get_required(current.parent_id)
        chain.reverse()
        return chain

    def rollback(self, task_id: str, harness_id: str) -> HarnessVersion:
        """Set the active harness for a task to a previous version."""
        version = self.get_required(harness_id)
        if version.task_id != task_id:
            raise ValueError(
                f"Harness {harness_id} belongs to task {version.task_id}, not {task_id}"
            )
        manifest = self._load_manifest()
        task_entry = self._task_entry(task_id, manifest)
        if harness_id not in task_entry.get("version_ids", []):
            raise ValueError(f"Harness {harness_id} is not registered for task {task_id}")
        task_entry["active_harness_id"] = harness_id
        manifest["tasks"][task_id] = task_entry
        self._write_manifest(manifest)
        return version

    def _next_harness_id(self) -> str:
        existing = list(self.versions_dir.glob("h*.json"))
        numeric = []
        for path in existing:
            stem = path.stem
            if stem.startswith("h") and stem[1:].isdigit():
                numeric.append(int(stem[1:]))
        next_num = (max(numeric) + 1) if numeric else 1
        return f"h{next_num:03d}"

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            return {"tasks": {}}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _task_entry(
        self,
        task_id: str,
        manifest: dict[str, Any] | None = None,
        *,
        create: bool = True,
    ) -> dict[str, Any] | None:
        manifest = manifest or self._load_manifest()
        tasks = manifest.setdefault("tasks", {})
        if task_id not in tasks:
            if not create:
                return None
            tasks[task_id] = {
                "active_harness_id": None,
                "version_ids": [],
                "next_version_index": 0,
            }
        return tasks[task_id]
