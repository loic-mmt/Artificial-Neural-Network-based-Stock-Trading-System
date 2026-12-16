"""Versioned completion helpers; never mutate the frozen PFE/options stages."""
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

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from scripts.pfe.ohlcv.download_us_hourly_pfe import ROOT, PFE_REVISION, initialize, atomic_json
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import atomic_parquet, sha256, digest, profile, aggregate_profiles
from scripts.pfe.context.build_us_pfe_additional_features import existing, write_block, read_verified, canonical_daily

sys.path.insert(0, str(ROOT / "src"))
CONFIG = ROOT / "configs/data/active/us_pfe_completion_v2.json"
BASE = ROOT / "data/derived/pfe-us-hourly/one-year-20251014-20261014-causal-v1"
ADDITIONAL = ROOT / "data/derived/pfe-us-hourly/additional-20251014-20261014-v1"
ECONOMIC = ROOT / "data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v6"
EXTERNAL_OLD = ROOT / "data/external/pfe-context/one-year-20251014-20261014-v1"
RAW = ROOT / "data/external/pfe-completion/one-year-20251014-20261014-v2"
OUTPUT = ROOT / "data/derived/pfe-us-hourly/completion-20251014-20261014-v2"
DAILY = ROOT / "data/processed/mt5_stocks_us_daily_clean.parquet"
START, END = "2025-10-14T00:00:00Z", "2026-10-14T00:00:00Z"


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def locked(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".writer.lock"
    try:
        with lock.open("x", encoding="utf-8") as stream:
            json.dump(dict(pid=os.getpid(), started_at=now()), stream)
    except FileExistsError:
        raise ValueError(f"Active/stale writer lock: {lock}; check its PID") from None
    try:
        yield
    finally:
        lock.unlink()


def recipe(directory, inputs, *, resume, code_paths):
    directory = Path(directory)
    path = directory / "recipe.json"
    content = dict(version=1, pfe_revision=PFE_REVISION, start=START, end_exclusive=END,
        inputs=sealed_inputs(inputs),
        code=sealed_code(code_paths), point_in_time=False)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not resume or {k: v for k, v in saved.items() if k != "captured_at"} != content:
            raise ValueError("Changed completion recipe or missing --resume; choose a new destination")
        return saved
    if directory.exists() and any(p.name != ".writer.lock" for p in directory.iterdir()):
        raise ValueError("Unregistered nonempty completion destination")
    content["captured_at"] = now()
    atomic_json(path, content)
    return content


def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def grid():
    """Verify one source receipt per ticker; read keys only, not 4.5 GiB of features."""
    import pandas as pd
    frames, inputs = {}, {}
    for path in sorted((BASE / "receipts").glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        frame = read_verified(BASE, saved, columns=["timestamp", "ticker", "structural_bar_close"])
        if frame.duplicated(["timestamp", "ticker"]).any():
            raise ValueError("Duplicate source feature keys")
        if not frame.structural_bar_close.eq(frame.timestamp + pd.Timedelta("1h")).all():
            raise ValueError("Source clock mismatch")
        frames[saved["ticker"]] = frame
        inputs[saved["ticker"]] = saved["features"]["sha256"]
    decisions = pd.DatetimeIndex(sorted(set().union(*(set(f.structural_bar_close) for f in frames.values()))))
    return frames, decisions, inputs


def numeric(frame):
    import numpy as np
    converted = frame.astype(float)
    if np.isinf(converted.to_numpy()).any():
        raise ValueError("Infinite completion feature")
    return converted


def save_stage(root, stage, ticker, frame, recipe_hash, inputs):
    saved = existing(root, stage, ticker, recipe_hash, inputs)
    return saved or write_block(root, stage, ticker, numeric(frame), recipe_hash, inputs)


def stage_report(root, stage, *, expected, receipts):
    import pandas as pd
    block = Path(root) / stage
    inventory = aggregate_profiles(block, receipts) if receipts else pd.DataFrame()
    if len(inventory):
        atomic_parquet(inventory, block / "feature_inventory.parquet")
    report = dict(status="complete" if len(receipts) == expected else "partial", stage=stage,
        completed_tickers=len(receipts), expected_tickers=expected,
        rows=sum(r["rows"] for r in receipts), columns=len(receipts[0]["columns"]) if receipts else 0,
        feature_bytes=sum(r["features"]["bytes"] for r in receipts),
        all_missing=int(inventory.all_missing.sum()) if len(inventory) else 0,
        point_in_time=False, selection="none; exploratory full-year inventory")
    atomic_json(block / "report.json", report)
    return report


def captured(directory, source):
    path = Path(directory) / "receipts" / (source + ".json")
    if not path.exists():
        return None, None
    item = json.loads(path.read_text(encoding="utf-8"))
    if item["status"] not in ("ready", "partial"):
        return None, item
    import pandas as pd
    table = Path(directory) / item["path"]
    if sha256(table) != item["sha256"]:
        raise ValueError("Changed capture: " + source)
    return pd.read_parquet(table), item
