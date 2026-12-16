"""Small, immutable LSE probes for minute bars and action schemas; no bulk job."""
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
import json
import os
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import ROOT, RAW, CONFIG, initialize, locked, recipe, atomic_json,sha256,now


def collect(args):
    from dotenv import dotenv_values
    from pfe.data.qualification import BoundedLSETransport
    from pfe.data.lse_transport import LSEDataTransport
    from pfe.data.sessions import normalize_session_schedule
    env_values=dotenv_values(ROOT/".env")
    key=os.environ.get("LSE_API_KEY") or env_values.get("LSE_API_KEY")
    if not key: raise ValueError("LSE_API_KEY absent")
    root=Path(args.output_dir)
    with locked(root):
        prior=Path(args.reuse_from) if args.reuse_from else None
        inputs=[CONFIG]+([prior/"recipe.json"] if prior else [])
        rec=recipe(root,inputs,resume=args.resume,code_paths=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py",
            ROOT/"scripts/pfe/download_us_pfe_completion.py"])
        if prior:
            from scripts.pfe.download_us_pfe_completion import adopt_capture
            adopt_capture(root,prior)
        discovery=BoundedLSETransport(key,timeout=45)
        rows=LSEDataTransport(key,timeout=45)
        probes=[("usage","/usage",None),("meta","/meta",None),
            ("aapl_minute","/candles",dict(symbol="AAPL",dataset="stocks",start="2025-10-14T00:00:00",
                end="2025-10-15T00:00:00",timeframe="1m",order="asc",limit=5000)),
            ("aapl_splits","/ref/stock_splits",dict(symbol="AAPL",start="2025-10-14",
                end="2026-10-14",order="asc",limit=5000)),
            ("aapl_dividends","/ref/dividends",dict(symbol="AAPL",start="2025-10-14",
                end="2026-10-14",order="asc",limit=5000))]
        results={}
        for source,endpoint,params in probes:
            path=root/"receipts"/(source+".json")
            if path.exists():
                item=json.loads(path.read_text(encoding="utf-8"))
                if item["status"]=="ready":
                    if sha256(root/item["path"])!=item["sha256"]: raise ValueError("Changed market probe")
                results[source]=item
                continue
            print("LSE qualification: "+source,flush=True)
            try:
                response=discovery.get(endpoint,max_bytes=2097152) if params is None else rows.get(
                    endpoint,params,max_bytes=2097152)
                target=root/"pages"/(source+".json")
                atomic_json(target,response.payload)
                item=dict(status="ready",endpoint=endpoint,params=params,
                    path=target.relative_to(root).as_posix(),sha256=sha256(target),
                    bytes=response.byte_count,received_at=now(),hash_scope="sanitized parsed JSON, not original HTTP bytes")
                if isinstance(response.payload,list):
                    item["rows"]=len(response.payload)
                    item["fields"]=sorted(set().union(*(set(r) for r in response.payload))) if response.payload else []
            except Exception as error:
                message=str(error).replace(key,"[redacted]")
                import re
                message=re.sub(r"https?://\S+","[URL omitted]",message)[:200]
                item=dict(status="failed",error_type=type(error).__name__,reason=message)
            atomic_json(path,item); results[source]=item
        report=dict(updated_at=now(),probes=results,bulk_exports_created=0,point_in_time=False)
        atomic_json(root/"report.json",report)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=RAW/"market_probe_v2")
    parser.add_argument("--reuse-from",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    initialize(ROOT/".cache/PFE")
    result=collect(args)
    print(json.dumps({k:{field:value for field,value in row.items() if field in
        ("status","rows","fields","bytes","error_type")} for k,row in result["probes"].items()},indent=2))


if __name__=="__main__": main()
