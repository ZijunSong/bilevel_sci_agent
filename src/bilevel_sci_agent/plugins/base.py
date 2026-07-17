"""Base types and registry for real AI4S tool plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    """Metadata for one tool exposed by a scientific plugin."""

    name: str
    description: str
    inputs: dict[str, str] = Field(
        default_factory=dict,
        description="Input field name -> type or schema hint.",
    )
    outputs: dict[str, str] = Field(
        default_factory=dict,
        description="Output field name -> type or schema hint.",
    )


class ScientificToolPlugin(ABC):
    """Unified interface for optional third-party AI4S backends.

    Plugins are discovered at runtime. When :meth:`available` returns ``False``,
    the agent should fall back to mock tools or skip backend-specific actions.
  """

    name: ClassVar[str]
    domain: ClassVar[str]

    @abstractmethod
    def available(self) -> bool:
        """Return ``True`` when optional dependencies and runtime are ready."""

    @abstractmethod
    def describe_tools(self) -> list[ToolSpec]:
        """List tools this plugin can execute via :meth:`run_tool`."""

    @abstractmethod
    def run_tool(self, tool_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        """Execute one named tool and return a JSON-serializable result dict.

        Expected keys: ``success`` (bool), ``value`` (any), ``error`` (str | None).
        """

    def describe(self) -> dict[str, Any]:
        """Plugin-level metadata for prompts and harness configuration."""
        return {
            "name": self.name,
            "domain": self.domain,
            "available": self.available(),
            "tools": [spec.model_dump() for spec in self.describe_tools()],
        }

    @staticmethod
    def ok(value: Any = None, **metadata: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"success": True, "value": value, "error": None}
        if metadata:
            payload["metadata"] = metadata
        return payload

    @staticmethod
    def fail(error: str, **metadata: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"success": False, "value": None, "error": error}
        if metadata:
            payload["metadata"] = metadata
        return payload

    def unavailable(self, tool_name: str | None = None) -> dict[str, Any]:
        label = tool_name or self.name
        return self.fail(
            f"{label} backend is not available. Install optional dependencies and retry.",
            plugin=self.name,
            domain=self.domain,
        )

    def not_implemented(self, tool_name: str) -> dict[str, Any]:
        return self.fail(
            f"Tool {tool_name!r} is not implemented yet for plugin {self.name!r}.",
            plugin=self.name,
            tool=tool_name,
            status="todo",
        )


def _import_optional(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False
