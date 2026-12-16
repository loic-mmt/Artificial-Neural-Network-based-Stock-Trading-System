"""Isolated counterparty extension: never mutate the frozen traded universe."""

# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path
from pathlib import Path
import time
from scripts.pfe.us_pfe_completion_common import (
    ROOT,BASE,ECONOMIC,initialize,now,locked,recipe,sha256,digest,atomic_json,
    atomic_parquet,read_verified,save_stage,stage_report,existing,
)
CONFIG=ROOT/'configs/data/active/us_counterparty_securities_v1.json'
RAW=ROOT/'data/external/pfe-counterparties/20251014-20261014-v1'
OUTPUT=ROOT/'data/derived/pfe-counterparties/20251014-20261014-v1'


def settings():
    import json
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def read_json(path):
    import json
    return json.loads(Path(path).read_bytes())


def verify_entry(root,entry):
    root=Path(root).resolve();path=(root/entry['path']).resolve()
    if root not in path.parents or sha256(path)!=entry['sha256']:raise ValueError('Changed/unregistered counterparty artifact')
    return path


def io_retry(action,attempts=8):
    for index in range(attempts):
        try:return action()
        except PermissionError:
            if index==attempts-1:raise
            time.sleep(.25*(index+1))


def currency_code(value):
    # GBP is pounds; GBp/GBX is pennies. Case folding would destroy this distinction.
    return 'GBp' if value in ('GBp','GBX') else value.upper()


def venue_schedule(market):
    from pfe.data.sessions import exchange_schedule
    try:return exchange_schedule('2025-01-01','2026-12-31',calendar=market['calendar'])
    except (ValueError,KeyError):return None
