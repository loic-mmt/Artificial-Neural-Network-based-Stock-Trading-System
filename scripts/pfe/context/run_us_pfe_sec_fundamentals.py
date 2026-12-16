"""Bounded SEC fundamentals on the pilot grid; receipt and acceptance proxy stay distinct."""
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

from scripts.pfe.us_pfe_completion_common import (
    ROOT, BASE, RAW, OUTPUT, CONFIG, ECONOMIC, initialize, now, locked, recipe, sha256,
    digest, atomic_json, atomic_parquet, grid, save_stage, stage_report, existing,
)
from scripts.pfe.download_us_pfe_completion import raw_capture


def acceptance_proxy(facts):
    """Explicit exploratory acceptance+one-day view; never overwrite actual receipts."""
    import pandas as pd
    out=facts.copy()
    accepted=pd.to_datetime(out.accepted_at,utc=True,format="mixed")
    published=pd.to_datetime(out.published_at,utc=True,format="mixed")
    anchor=published.fillna(accepted)
    usable=anchor.notna()
    out["receipt_available_at"]=out.available_at
    out.loc[usable,"available_at"]=anchor.loc[usable]+pd.Timedelta("1D")
    out.loc[usable,"availability_basis"]="reconstructed"
    out["point_in_time"]=False
    out["timing_policy"]="published/accepted + 1D exploratory proxy; NOT historical dissemination proof"
    return out


def collect(args):
    import pandas as pd
    from dotenv import dotenv_values
    from pfe.data.http import BoundedHTTPTransport
    from pfe.data.sec import SECClient
    from pfe.data.storage import RawStore
    root=Path(args.raw_dir)/"sec"
    env_values=dotenv_values(ROOT/".env")
    contact=os.environ.get("SEC_USER_AGENT") or env_values.get("SEC_USER_AGENT")
    if not contact:
        result=dict(status="blocked",reason="SEC_USER_AGENT with real application/contact absent")
        atomic_json(root/"status.json",result)
        return result
    # Validate before any request; the contact is never part of a receipt/recipe/log.
    transport=BoundedHTTPTransport(allowed_hosts=("www.sec.gov","data.sec.gov"),
        headers={"User-Agent":contact,"Accept":"application/json"},min_interval=.5,timeout=45)
    with locked(root):
        rec=recipe(root,[CONFIG,ECONOMIC/"instruments.parquet"],resume=args.resume,
            code_paths=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py"])
        try:
            body,receipt=raw_capture(root,"company_tickers","https://www.sec.gov/files/company_tickers.json",
                                     transport,max_bytes=4194304)
            payload=json.loads(body)
            if not isinstance(payload,dict) or not all(isinstance(v,dict) for v in payload.values()):
                raise ValueError("SEC ticker registry schema differs")
            entries=pd.DataFrame(payload.values())
            if not {"ticker","cik_str"}.issubset(entries): raise ValueError("SEC registry keys absent")
        except Exception as error:
            result=dict(status="blocked",reason="SEC ticker registry unavailable",error_type=type(error).__name__)
            atomic_json(root/"status.json",result)
            return result
        universe=pd.read_parquet(ECONOMIC/"instruments.parquet")
        universe=universe.loc[universe.hourly_available,["ticker","issuer_id"]]
        if entries.ticker.duplicated().any(): raise ValueError("Ambiguous SEC ticker registry")
        bindings=universe.merge(entries[["ticker","cik_str"]],on="ticker",how="left",validate="one_to_one")
        bindings["registry_received_at"]=receipt["received_at"]
        bindings["historical_identity_certified"]=False
        atomic_parquet(bindings,root/"bindings.parquet")
        client=SECClient(contact,transport=transport,
            store=RawStore(root/"raw",max_page_bytes=33554432),max_requests_per_second=2,max_bytes=33554432)
        ciks=sorted({str(int(v)).zfill(10) for v in bindings.cik_str.dropna()})
        if args.max_issuers: ciks=ciks[:args.max_issuers]
        records={}
        for position,cik in enumerate(ciks,1):
            path=root/"receipts"/(cik+".json")
            if path.exists():
                saved=json.loads(path.read_text(encoding="utf-8"))
                if saved["status"] in ("ready","partial"):
                    for field in ("facts","filings"):
                        if sha256(root/saved[field]["path"])!=saved[field]["sha256"]:
                            raise ValueError("Changed SEC artifact")
                    records[cik]=saved
                    continue
                if not args.retry_failed:
                    records[cik]=saved
                    continue
            print(f"SEC {position}/{len(ciks)} CIK {cik}",flush=True)
            occupied=sum(p.stat().st_size for p in (root/"raw").rglob("*.bin"))
            if occupied>args.max_raw_bytes:
                records[cik]=dict(status="blocked",reason="Explicit SEC archive budget reached")
                break
            try:
                data=client.download(cik,audit_id="hourly-completion-20261016-v1",include_history=False,
                    max_pages=2,max_filings=1000,forms=("10-K","10-Q","10-K/A","10-Q/A"),
                    start="2023-01-01",end="2026-10-14",availability="receipt")
                saved=dict(status="ready" if data.complete else "partial",collection_id=data.collection_id,
                    rows=len(data.facts),filing_count=len(data.filings),point_in_time=False)
                for name,table in (("facts",data.facts),("filings",data.filings)):
                    target=root/name/(cik+".parquet")
                    atomic_parquet(table,target)
                    saved[name]=dict(path=target.relative_to(root).as_posix(),sha256=sha256(target),
                        bytes=target.stat().st_size)
            except Exception as error:
                # SECClient/transport omit request headers. Still avoid exception messages.
                saved=dict(status="failed",reason="Bounded SEC request/normalization failed",
                           error_type=type(error).__name__)
            atomic_json(path,saved)
            records[cik]=saved
            atomic_json(root/"progress.json",dict(completed=sum(r["status"]=="ready" for r in records.values()),
                expected=len(ciks),current=cik,updated_at=now()))
        result=dict(status="complete" if len(records)==len(ciks) and all(
            r["status"]=="ready" for r in records.values()) else "partial",recipe_sha256=digest(rec),
            records=records,expected_issuers=len(ciks),bindings=len(bindings),
            unmatched_tickers=bindings.loc[bindings.cik_str.isna(),"ticker"].tolist(),
            point_in_time=False,receipt_time_preserved=True,current_identity_mapping_only=True)
        atomic_json(root/"report.json",result)
        atomic_json(root/"status.json",{k:v for k,v in result.items() if k!="records"})
    return result


def build(args):
    import pandas as pd
    from pfe import compute_fundamental_features
    source=Path(args.raw_dir)/"sec"
    report_path=source/"report.json"
    if not report_path.exists(): return dict(status="blocked",reason="No completed SEC capture report")
    report=json.loads(report_path.read_text(encoding="utf-8"))
    output=Path(args.output_dir)/"sec"
    with locked(output):
        rec=recipe(output,[CONFIG,report_path,source/"bindings.parquet",BASE/"recipe.json"],
            resume=args.resume,code_paths=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py"])
        frames,_,keys=grid()
        bindings=pd.read_parquet(source/"bindings.parquet").set_index("ticker")
        cache,receipts={},[]
        for ticker,frame in frames.items():
            value=bindings.loc[ticker,"cik_str"]
            if pd.isna(value): continue
            cik=str(int(value)).zfill(10)
            saved=report["records"].get(cik)
            if not saved or saved["status"] not in ("ready","partial"): continue
            inputs=dict(keys=keys[ticker],facts=saved["facts"]["sha256"],recipe=digest(rec))
            prior=existing(output,"publication_proxy",ticker,digest(rec),inputs)
            if prior is None:
                if cik not in cache:
                    path=source/saved["facts"]["path"]
                    if sha256(path)!=saved["facts"]["sha256"]: raise ValueError("Changed SEC facts")
                    cache[cik]=acceptance_proxy(pd.read_parquet(path))
                facts=cache[cik]
                if not len(facts): continue
                decisions=pd.DatetimeIndex(frame.structural_bar_close)
                parts=[]
                for period in ("quarter","annual"):
                    result=compute_fundamental_features(decisions,facts=facts,entity_id="sec:cik:"+cik,
                        period_kind=period,basis="us_gaap",currency="USD",max_age="550D")
                    result=result[[c for c in result if c!="available_at"]]
                    result=result.rename(columns=lambda c:"sec_"+period+"."+c)
                    parts.append(result)
                values=pd.concat(parts,axis=1)
                values.index=pd.DatetimeIndex(frame.timestamp)
                prior=save_stage(output,"publication_proxy",ticker,values,digest(rec),inputs)
            receipts.append(prior)
            print(f"SEC features {len(receipts)}/{len(frames)} {ticker}",flush=True)
        summary=stage_report(output,"publication_proxy",expected=len(frames),receipts=receipts)
        summary.update(timing="acceptance/publication + 1D exploratory proxy, never certified dissemination",
                       actual_receipts_preserved=True)
        atomic_json(output/"report.json",summary)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("collect","build","all"),default="all")
    parser.add_argument("--raw-dir",type=Path,default=RAW)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--retry-failed",action="store_true")
    parser.add_argument("--max-issuers",type=int,default=0,help="Pilot only; use a different raw/output directory")
    parser.add_argument("--max-raw-bytes",type=int,default=1073741824)
    args=parser.parse_args(argv)
    if args.max_issuers<0 or args.max_raw_bytes<33554432: raise ValueError("Invalid SEC capture budget")
    initialize(ROOT/".cache/PFE")
    if args.stage in ("collect","all"):
        result=collect(args)
        print(json.dumps({k:v for k,v in result.items() if k!="records"},indent=2))
    if args.stage in ("build","all"):
        print(json.dumps(build(args),indent=2))


if __name__=="__main__": main()
