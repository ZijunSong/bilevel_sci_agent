"""CLI entry point for config-driven experiments.

Usage::

    python -m bilevel_sci_agent.runners.run --config configs/experiments/bilevel_toy.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bilevel_sci_agent.runners.runner import run_experiment
from bilevel_sci_agent.utils.paths import find_project_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a bilevel sci agent experiment from YAML config")
    parser.add_argument(
        "--config",
        "-c",
        required=True,
        type=Path,
        help="Path to experiment config (e.g. configs/experiments/bilevel_toy.yaml)",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root; auto-detected from config path if omitted",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Override run id (defaults to config or auto-generated)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root
    if project_root is None:
        try:
            project_root = find_project_root(args.config.parent)
        except FileNotFoundError:
            project_root = find_project_root()

    output_path = run_experiment(
        args.config,
        project_root=project_root,
        run_id=args.run_id,
    )
    print(f"Experiment completed: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
