"""CPU-only PFE filtering and out-of-sample univariate diagnostics."""
import os
import sys
from pathlib import Path

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401,E402

# Bound BLAS parallelism before NumPy/SciPy import. No GPU or network usage.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

from trading_system.training.pfe_screening import main  # noqa: E402

if __name__ == "__main__":
    main()
