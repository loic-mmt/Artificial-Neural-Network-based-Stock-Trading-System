"""Matched post-open daily/H1 benchmark with resumable full-portfolio training."""
import os
import sys
from pathlib import Path

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent/"pyproject.toml").is_file())
sys.path.insert(0,str(ROOT/"scripts"))
import _bootstrap  # noqa: F401,E402

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name,"2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

from trading_system.pipelines.post_open_intraday import main  # noqa: E402

if __name__=="__main__":
    main()
