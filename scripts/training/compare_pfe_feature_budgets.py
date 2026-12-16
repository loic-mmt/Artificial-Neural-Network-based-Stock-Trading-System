"""Compare 256/512/1024 candidates on CPU using the existing PFE cache."""
import os
import sys
from pathlib import Path

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401,E402

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

from trading_system.pipelines.compare_pfe_budgets import main  # noqa: E402

if __name__ == "__main__":
    main()
