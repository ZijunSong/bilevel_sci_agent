"""Typer-based CLI entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from bilevel_sci_agent.core.config import RunConfig
from bilevel_sci_agent.utils.paths import ensure_run_directory, find_project_root

app = typer.Typer(
    name="bilevel-sci-agent",
    help="Bilevel scientific agent CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command("init-run")
def init_run(
    run_id: Optional[str] = typer.Option(
        None,
        "--run-id",
        "-r",
        help="Custom run identifier; auto-generated if omitted.",
    ),
    project_root: Optional[Path] = typer.Option(
        None,
        "--project-root",
        "-p",
        help="Project root directory; auto-detected if omitted.",
    ),
    description: str = typer.Option(
        "",
        "--description",
        "-d",
        help="Optional description for this run.",
    ),
) -> None:
    """Initialize a run directory under outputs/runs/{run_id}/."""
    root = project_root or find_project_root()
    config_kwargs: dict = {"project_root": root, "description": description}
    if run_id is not None:
        config_kwargs["run_id"] = run_id
    config = RunConfig(**config_kwargs)
    run_dir = ensure_run_directory(config)
    console.print(f"[green]Run initialized:[/green] {run_dir}")
    console.print(f"[dim]run_id={config.run_id}[/dim]")


@app.command("version")
def version() -> None:
    """Print package version."""
    from bilevel_sci_agent import __version__

    console.print(__version__)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
