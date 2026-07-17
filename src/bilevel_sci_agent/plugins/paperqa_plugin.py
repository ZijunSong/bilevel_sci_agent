"""PaperQA literature plugin (stub)."""

from __future__ import annotations

from typing import Any, ClassVar

from bilevel_sci_agent.plugins.base import ScientificToolPlugin, ToolSpec, _import_optional


class PaperQAPlugin(ScientificToolPlugin):
    """Literature QA and evidence retrieval via PaperQA-style tooling.

    TODO:
    - Integrate paperqa / future PaperQA2 client with local PDF index path.
    - Feed retrieved citations into outer-loop prompt templates.
    - Cache query results under ``outputs/runs/{run_id}/literature/``.
    - Add harness policy for max papers / tokens per inner-loop round.
    """

    name: ClassVar[str] = "paperqa"
    domain: ClassVar[str] = "literature"

    def available(self) -> bool:
        return _import_optional("paperqa")

    def describe_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="search_literature",
                description="Search indexed papers for relevant passages to a scientific question.",
                inputs={"query": "str", "top_k": "int"},
                outputs={"hits": "list[dict]", "query": "str"},
            ),
            ToolSpec(
                name="answer_with_citations",
                description="Generate an evidence-backed answer with inline citations.",
                inputs={"question": "str", "context_papers": "list[str]"},
                outputs={"answer": "str", "citations": "list[dict]"},
            ),
            ToolSpec(
                name="index_pdfs",
                description="Build or refresh a local literature index from PDF files.",
                inputs={"pdf_dir": "str"},
                outputs={"index_path": "str", "document_count": "int"},
            ),
        ]

    def run_tool(self, tool_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if not self.available():
            return self.unavailable(tool_name)
        return self.not_implemented(tool_name)


plugin = PaperQAPlugin()
