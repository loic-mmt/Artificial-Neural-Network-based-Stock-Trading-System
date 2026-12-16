"""Transform new registered options receipts without polling/recomputing features.

Companion only: never downloads, modifies collectors, or infers missing data.
"""
from __future__ import annotations

# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.pfe.context.build_us_pfe_additional_features import ROOT, OUTPUT, OPTIONS
from scripts.pfe.ohlcv.download_us_hourly_pfe import atomic_json


def receipt_signature(directory):
    """Metadata-only polling; content/checksum validation occurs in the builder."""
    return tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                 for p in sorted((directory / "receipts").glob("*.json")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--options-dir", type=Path, default=OPTIONS)
    parser.add_argument("--interval", type=float, default=30.)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if not 5 <= args.interval <= 300:
        parser.error("Use a polling interval between 5 and 300 seconds")
    state_dir = args.output_dir / "options"
    state_dir.mkdir(parents=True, exist_ok=True)
    lock = state_dir / ".watcher.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    state = dict(pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat())
    previous = None
    try:
        while not (args.output_dir / "STOP_OPTIONS_TRANSFORMS").exists():
            signature = receipt_signature(args.options_dir)
            if signature != previous:
                # A simultaneous manual local/context build owns this lock briefly.
                if (args.output_dir / ".writer.lock").exists():
                    if args.once:
                        raise ValueError("Additional feature builder already active")
                else:
                    print(f"Options transforms: checking {len(signature)} registered tickers", flush=True)
                    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/pfe/context/build_us_pfe_additional_features.py"),
                        "--stage", "options", "--resume", "--output-dir", str(args.output_dir),
                        "--options-dir", str(args.options_dir)], check=True, cwd=ROOT)
                    previous = signature
            report = state_dir / "report.json"
            if report.exists() and json.loads(report.read_text())["status"] == "complete":
                state["status"] = "complete"
                break
            state.update(status="waiting_for_registered_options_receipts", registered_tickers=len(signature),
                         checked_at=datetime.now(timezone.utc).isoformat())
            atomic_json(state_dir / "watcher.json", state)
            if args.once:
                break
            time.sleep(args.interval)
        else:
            state["status"] = "stopped"
    except BaseException as error:
        state.update(status="needs_attention", error_type=type(error).__name__)
        raise
    finally:
        atomic_json(state_dir / "watcher.json", state)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
