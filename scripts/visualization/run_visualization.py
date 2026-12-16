"""Explore saved benchmarks and backtests in the optional local dashboard."""

import sys
from pathlib import Path

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
from trading_system.visualization.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
