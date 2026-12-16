"""Inspect existing learning artifacts without training or checkpoint loading."""

import sys
from pathlib import Path

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
from trading_system.pipelines.diagnose_learning import main


if __name__ == "__main__":
    raise SystemExit(main())
