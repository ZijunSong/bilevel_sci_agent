#!/usr/bin/env python3
"""Run baseline comparison suite via YAML config."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bilevel_sci_agent.runners.run import main

if __name__ == "__main__":
    default_config = str(ROOT / "configs/experiments/baselines_toy.yaml")
    if "--config" not in sys.argv and "-c" not in sys.argv:
        sys.argv[1:1] = ["--config", default_config]
    raise SystemExit(main())
