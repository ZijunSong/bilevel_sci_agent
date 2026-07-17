#!/usr/bin/env python3
"""Plot experiment results from JSONL artifacts and baseline comparison CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bilevel_sci_agent.visualization.plot_results import PLOT_FILENAMES, generate_all_plots


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate experiment visualization plots.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Run directory containing inner_trials.jsonl and outer_trials.jsonl",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        help="Baseline comparison CSV (e.g. outputs/comparison/*/results.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for PNG outputs (default: <run-dir>/plots or ./plots)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.run_dir is None and args.comparison_csv is None:
        parser.error("Provide at least one of --run-dir or --comparison-csv")

    outputs = generate_all_plots(
        run_dir=args.run_dir,
        comparison_csv=args.comparison_csv,
        output_dir=args.output_dir,
    )
    for name, path in outputs.items():
        expected = PLOT_FILENAMES.get(name, f"{name}.png")
        print(f"Wrote {expected}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
