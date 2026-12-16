"""Bounded/resumable 1m -> intrabar H1 sidecars, preserving the frozen OHLCV panel."""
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
import shutil
import time

from scripts.pfe.us_pfe_completion_common import (
    ROOT, BASE, OUTPUT, initialize, now, locked, recipe, sha256, digest,
    atomic_json, atomic_parquet, read_verified, save_stage, stage_report, existing,
)
from scripts.pfe.ohlcv.download_us_hourly_pfe import quarantine_nonpositive_prices, window_bounds

PLAN=ROOT/"configs/data/active/us_minute_pfe_v1.json"
HOURLY=ROOT/"data/external/lse/us-hourly-20261014"
RAW=ROOT/"data/external/lse/us-minute-20251014-20261014-v1"
SESSION_NAMES=("session.return_from_open","session.opening_range_high","session.opening_range_low",
    "session.opening_range_position","session.opening_range_coverage","session.overnight_gap",
    "session.night_gap","session.weekend_gap")


class Budget:
    """Crash-conservative byte reservations and persistent request cap across resumes."""
    def __init__(self,root,plan):
        self.path=Path(root)/"budget.json"
        self.plan=plan; self.last=0.
        self.state=json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else dict(requests=0,bytes=0)

    def get(self,transport,endpoint,params=None,*,cap=None):
        cap=cap or self.plan["max_response_bytes"]
        if (self.state["requests"]>=self.plan["max_requests"] or
                self.state["bytes"]+cap>self.plan["max_total_response_bytes"]):
            raise ValueError("Explicit minute request/traffic budget exhausted; no further request issued")
        delay=max(0.,60/self.plan["calls_per_minute"]-(time.monotonic()-self.last))
        if delay: time.sleep(delay)
        self.last=time.monotonic()
        self.state["requests"]+=1; self.state["bytes"]+=cap
        self.state["updated_at"]=now(); atomic_json(self.path,self.state)
        response=(transport.get(endpoint,max_bytes=cap) if params is None else
                  transport.get(endpoint,params,max_bytes=cap))
        self.state["bytes"]+=response.byte_count-cap
        atomic_json(self.path,self.state)
        return response


def check_quota(usage,plan):
    if usage.get("calls_per_minute",0)<plan["calls_per_minute"]:
        raise ValueError("Configured call rate exceeds current LSE entitlement")
    if usage.get("max_rows_per_request",0)<plan["page_limit"]:
        raise ValueError("Configured page size exceeds current LSE entitlement")
    if usage.get("historical_data_months",0)!=-1:
        raise ValueError("Historical minute depth restricted; qualification required")
    for period in ("week","month"):
        remaining=usage.get("bytes_cap_"+period,0)-usage.get("bytes_used_"+period,0)
        if remaining<plan["max_response_bytes"]+plan["quota_reserve_bytes"]:
            raise ValueError("LSE remaining quota below the reserved margin")


def normalize_minute(rows,start,end,symbol):
    import pandas as pd
    from pfe import normalize_bars
    if not rows: return pd.DataFrame()
    if any(row.get("symbol",symbol)!=symbol for row in rows): raise ValueError("Minute endpoint mixed symbols")
    frame=pd.DataFrame(rows)
    clock="timestamp" if "timestamp" in frame else "ts"
    frame[clock]=pd.to_datetime(frame[clock],utc=True,format="mixed")
    frame=frame.loc[frame[clock].ge(start)&frame[clock].lt(end)]
    frame=frame[[clock,"open","high","low","close","volume"]].drop_duplicates()
    if not len(frame): return pd.DataFrame()
    return normalize_bars(frame,timestamp_column=clock,source_timezone="UTC",frequency="1min")


def collect_ticker(root,binding,plan,transport,store,budget):
    import pandas as pd
    ticker,symbol=binding["ticker"],binding["provider_symbol"]
    path=root/"receipts"/(ticker+".json")
    if path.exists():
        item=json.loads(path.read_text(encoding="utf-8"))
        if sha256(root/item["path"])!=item["sha256"]: raise ValueError("Changed minute source")
        return item
    selection=dict(ticker=ticker,symbol=symbol,timeframe="1m",plan_sha256=sha256(PLAN))
    collection=store.begin("lse","us_minute_pilot",selection)
    manifest=store.recover(collection); saved_pages={p["page_id"] for p in manifest["pages"]}
    first,last=pd.Timestamp(plan["warmup_start"]),pd.Timestamp(plan["end"])
    parts=[]; rejected_count=0
    for window,(begin,end) in enumerate(window_bounds(first,last,plan["window_days"])):
        cursor,page=begin,0
        while cursor<end:
            if (root/"STOP").exists(): raise InterruptedError("Minute STOP requested")
            identifier=f"window-{window:03d}-page-{page:04d}"
            params=dict(symbol=symbol,dataset="stocks",timeframe="1m",order="asc",limit=plan["page_limit"],
                start=cursor.strftime("%Y-%m-%dT%H:%M:%S"),end=end.strftime("%Y-%m-%dT%H:%M:%S"))
            if identifier in saved_pages:
                saved=json.loads(store.read_page(collection,identifier))
                if saved["request"]!=params: raise ValueError("Minute cursor changed")
            else:
                from pfe.data.qualification import DiscoveryError
                for attempt in range(3):
                    try:
                        response=budget.get(transport,"/candles",params)
                        break
                    except DiscoveryError as error:
                        retryable=any(code in str(error) for code in ("HTTP 429","HTTP 500","HTTP 502","HTTP 503","HTTP 504","request failed"))
                        if not retryable or attempt==2: raise
                        time.sleep(15*(attempt+1))
                saved=dict(request=params,rows=response.payload,received_at=now(),response_bytes=response.byte_count)
                store.write_page(collection,identifier,saved,row_count=len(response.payload),
                    metadata=dict(received_at=saved["received_at"],response_bytes=response.byte_count))
            rows=saved["rows"]
            if not rows: break
            valid,rejected=quarantine_nonpositive_prices(rows)
            rejected_count+=len(rejected)
            if rejected:
                store.write_page(collection,"invalid-prices-"+identifier,
                    dict(reason="nonpositive OHLC price",rows=rejected),row_count=len(rejected))
            table=normalize_minute(valid,cursor,end,symbol)
            if len(table): parts.append(table)
            stamps=pd.to_datetime([row.get("timestamp",row.get("ts")) for row in rows],utc=True)
            following=stamps.max()+pd.Timedelta("1min")
            if following<=cursor: raise ValueError("Minute cursor did not advance")
            cursor=following; page+=1
            if page%10==0: print(f"Minute {ticker}: {sum(len(p) for p in parts)} rows",flush=True)
    if not parts: raise ValueError("No minute observations in selected historical window")
    frame=pd.concat(parts).sort_index()
    if frame.index.duplicated().any():
        duplicate=frame.loc[frame.index.duplicated(keep=False)].reset_index().drop_duplicates()
        if duplicate.iloc[:,0].duplicated().any(): raise ValueError("Conflicting repeated minute observations")
        frame=frame.loc[~frame.index.duplicated(keep="first")]
    frame.index.name="timestamp"
    target_rows=int(((frame.index>=pd.Timestamp(plan["start"]))&(frame.index<pd.Timestamp(plan["end"]))).sum())
    if not target_rows: raise ValueError("No minute observations within the pilot; raw pages preserved")
    target=root/"processed"/(ticker+".parquet")
    atomic_parquet(frame.reset_index(),target)
    item=dict(ticker=ticker,provider_symbol=symbol,rows=len(frame),path=target.relative_to(root).as_posix(),
        sha256=sha256(target),bytes=target.stat().st_size,collection_id=collection,received_at=now(),
        first=frame.index.min().isoformat(),last=frame.index.max().isoformat(),target_rows=target_rows,
        quarantined_rows=rejected_count,point_in_time=False,market_completeness="unqualified")
    store.write_page(collection,"completion",item,complete=True)
    atomic_json(path,item)
    return item


def session_features(bars):
    import numpy as np
    import pandas as pd
    from pfe import compute_selected_features
    values=compute_selected_features(bars,SESSION_NAMES,source_frequency="1min",gap_policy="allow")
    local=bars.index.tz_convert("America/New_York")
    exact=(local.hour==9)&(local.minute==30)
    observed=pd.Series(exact,index=bars.index).groupby(local.normalize()).cummax()
    values.loc[~observed]=np.nan
    close_local=(bars.index+pd.Timedelta("1min")).tz_convert("America/New_York")
    range_ready=(close_local.hour*60+close_local.minute)>=9*60+45
    opening=[c for c in values if c.startswith("session.opening_range_")]
    values.loc[~range_ready,opening]=np.nan
    return values


def intrabar_features(bars,keys,hourly,plan):
    import numpy as np
    import pandas as pd
    from pfe import enrich_bars, feature_backend
    with feature_backend(plan["backend"]):
        native=enrich_bars(bars,"1h",source_frequency="1min",segments=plan["segments"],
            bins=plan["bins"],internal_scales=tuple(plan["internal_scales"]),partial="drop")
        sessions=session_features(bars)
    target=pd.DatetimeIndex(keys.timestamp)
    matched=native.reindex(target)
    reference=hourly.reindex(target)
    fields=["open","high","low","close","volume"]
    present=matched[fields].notna().all(axis=1)&reference[fields].notna().all(axis=1)
    agree=np.isclose(matched[fields],reference[fields],rtol=plan["hourly_rtol"],
        atol=plan["hourly_atol"]).all(axis=1)&present.to_numpy()
    feature=matched.drop(columns=[*fields,"available_at"]).rename(columns=lambda c:"intrabar."+c)
    # Preserve quality diagnostics even for a price mismatch, not incompatible path values.
    sensitive=[c for c in feature if not c.startswith("intrabar.quality.")]
    feature.loc[~agree,sensitive]=np.nan
    lookup=sessions.reindex(target+pd.Timedelta("59min"))
    lookup.index=target
    lookup=lookup.rename(columns=lambda c:"minute_"+c)
    lookup.loc[~agree]=np.nan
    feature=pd.concat([feature,lookup],axis=1)
    feature["intrabar.mask.observed"]=present.astype(float)
    feature["intrabar.mask.h1_matches_ohlcv"]=agree.astype(float)
    feature["intrabar.mask.point_in_time"]=0.
    denominator=reference[fields].abs().where(reference[fields].ne(0))
    error=(matched[fields]-reference[fields]).abs()/denominator
    feature["intrabar.quality.h1_price_max_relative_error"]=error[["open","high","low","close"]].max(axis=1)
    feature["intrabar.quality.h1_volume_relative_error"]=error.volume
    return feature,native


def execute(args):
    import pandas as pd
    from dotenv import dotenv_values
    from pfe.data.qualification import BoundedLSETransport
    from pfe.data.lse_transport import LSEDataTransport
    from pfe.data.storage import RawStore
    plan=json.loads(PLAN.read_text(encoding="utf-8"))
    root=Path(args.raw_dir); output=Path(args.output_dir)/"intrabar"
    if shutil.disk_usage(ROOT).free<plan["minimum_free_disk_bytes"]:
        raise ValueError("Less than explicit 16 GiB disk safety margin")
    env_values=dotenv_values(ROOT/".env")
    key=os.environ.get("LSE_API_KEY") or env_values.get("LSE_API_KEY")
    if args.stage!="features" and not key: raise ValueError("LSE_API_KEY absent")
    with locked(root),locked(output):
        rec=recipe(root,[PLAN,HOURLY/"inventory.json",BASE/"report.json"],resume=args.resume,
            code_paths=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py"])
        derived=recipe(output,[PLAN,root/"recipe.json"],resume=args.resume,
            code_paths=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py"])
        budget=Budget(root,plan)
        if key and args.stage!="features":
            discovery=BoundedLSETransport(key,timeout=60)
            usage=budget.get(discovery,"/usage",cap=1048576).payload
            check_quota(usage,plan)
            atomic_json(root/"quota_at_start.json",dict(received_at=now(),usage=usage))
        transport=LSEDataTransport(key,timeout=60) if key else None
        store=RawStore(root/"raw",max_page_bytes=16777216)
        available={p.stem for p in (BASE/"receipts").glob("*.json")}
        bindings=json.loads((HOURLY/"inventory.json").read_text(encoding="utf-8"))["bindings"]
        bindings=[b for b in bindings if b["ticker"] in available and b["provider_symbol"] is not None]
        receipts=[]; source_records=[]; processed=0
        for binding in bindings:
            ticker=binding["ticker"]
            if (root/"STOP").exists(): break
            if key and args.stage!="features":
                usage=budget.get(discovery,"/usage",cap=1048576).payload
                check_quota(usage,plan)
            source_path=root/"receipts"/(ticker+".json")
            if args.stage=="features":
                if not source_path.exists(): continue
                source=json.loads(source_path.read_text(encoding="utf-8"))
                if sha256(root/source["path"])!=source["sha256"]: raise ValueError("Changed minute source")
            else:
                print(f"Minute collect {ticker}",flush=True)
                source=collect_ticker(root,binding,plan,transport,store,budget)
            source_records.append(source)
            if args.stage!="download":
                base_receipt=json.loads((BASE/"receipts"/(ticker+".json")).read_text(encoding="utf-8"))
                deps=dict(minute=source["sha256"],hourly=base_receipt["source_sha256"],
                          keys=base_receipt["features"]["sha256"],recipe=digest(derived))
                saved=existing(output,"publication_proxy",ticker,digest(derived),deps)
                if saved is None:
                    minute=pd.read_parquet(root/source["path"]).set_index("timestamp")
                    hourly_path=HOURLY/"processed"/(ticker+".parquet")
                    if sha256(hourly_path)!=deps["hourly"]: raise ValueError("Frozen hourly source changed")
                    hourly=pd.read_parquet(hourly_path).set_index("timestamp")
                    keys=read_verified(BASE,base_receipt,columns=["timestamp","ticker","structural_bar_close"])
                    values,native=intrabar_features(minute,keys,hourly,plan)
                    atomic_parquet(native.reset_index(),output/"native_hourly"/(ticker+".parquet"))
                    saved=save_stage(output,"publication_proxy",ticker,values,digest(derived),deps)
                receipts.append(saved)
                print(f"Minute features {ticker}: {saved['rows']} rows, {len(saved['columns'])} columns",flush=True)
            processed+=1
            report=dict(status="complete" if len(source_records)==len(bindings) else "partial",
                completed=len(source_records),expected=len(bindings),current=ticker,updated_at=now(),
                requests=budget.state["requests"],response_bytes=budget.state["bytes"],point_in_time=False)
            atomic_json(root/"progress.json",report)
            if receipts: stage_report(output,"publication_proxy",expected=len(bindings),receipts=receipts)
            if args.stop_after and processed>=args.stop_after: break
        report=dict(status="complete" if len(source_records)==len(bindings) else "partial",
            completed=len(source_records),expected=len(bindings),updated_at=now(),point_in_time=False,
            source_rows=sum(s["rows"] for s in source_records),requests=budget.state["requests"],
            response_bytes=budget.state["bytes"],bulk_exports_created=0,
            stopped=(root/"STOP").exists(),source_records=source_records)
        atomic_json(root/"report.json",report)
        if receipts: stage_report(output,"publication_proxy",expected=len(bindings),receipts=receipts)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("download","features","all"),default="all")
    parser.add_argument("--raw-dir",type=Path,default=RAW)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--stop-after",type=int,default=0,help="Stop after N tickers this invocation; resume same recipe")
    args=parser.parse_args(argv)
    if args.stop_after<0: raise ValueError("stop-after must be nonnegative")
    initialize(ROOT/".cache/PFE")
    result=execute(args)
    print(json.dumps({k:v for k,v in result.items() if k!="source_records"},indent=2))


if __name__=="__main__": main()
