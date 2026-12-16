"""Build pinned PFE C++ kernels on this Windows PC without modifying its sources."""

# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path

import os
from pathlib import Path
import subprocess
import sys
import sysconfig

from scripts.pfe.ohlcv.download_us_hourly_pfe import ROOT, initialize


def main():
    if sys.platform != "win32":
        raise ValueError("Use PFE's standard build on other platforms.")
    initialize(ROOT / ".cache/PFE")
    import pybind11
    base = Path(sys.base_prefix)
    library = base / "libs" / f"python{sys.version_info.major}{sys.version_info.minor}.lib"
    if not library.is_file():
        raise ValueError("CPython development import library not found.")
    output = ROOT / ".cache/PFE/src/pfe" / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    if output.exists():
        raise ValueError("Native binary already exists; do not overwrite a registered backend.")
    command = [sys.executable, "-m", "ziglang", "c++", "-O3", "-std=c++17", "-shared",
               "-target", "x86_64-windows-gnu", "-fno-fast-math", "-ffp-contract=off",
               str(ROOT / ".cache/PFE/cpp/native.cpp"), "-I" + pybind11.get_include(),
               "-I" + str(base / "include"), str(library), "-o", str(output)]
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(ROOT / ".cache/zig-global"),
               ZIG_LOCAL_CACHE_DIR=str(ROOT / ".cache/zig-local"))
    subprocess.run(command, env=env, check=True)
    print(output)


if __name__ == "__main__":
    main()
