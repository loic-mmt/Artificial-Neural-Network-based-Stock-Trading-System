"""Sparse PFE fundamentals: recompute at filing/expiry epochs, not at every hour."""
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
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import (
    ROOT, CONFIG, BASE, RAW, OUTPUT, initialize, now, locked, recipe, sha256, digest,
    atomic_json, atomic_parquet, grid, existing, save_stage, stage_report,
)
from scripts.pfe.context.run_us_pfe_sec_fundamentals import acceptance_proxy


def sparse_states(facts,decisions,*,entity_id,period,max_age="550D"):
    import pandas as pd
    from pfe import compute_fundamental_features
    decisions=pd.DatetimeIndex(decisions).as_unit("ns")
    available=pd.to_datetime(facts.available_at,utc=True,format="mixed")
    boundaries=set(available)|set(available+pd.Timedelta(max_age)+pd.Timedelta("1ns"))
    boundaries.update(pd.to_datetime(facts.period_end.dropna(),utc=True))
    boundaries.add(decisions.min())
    chosen=pd.DatetimeIndex(sorted(t for t in boundaries if decisions.min()<=t<=decisions.max())).as_unit("ns")
    native=compute_fundamental_features(chosen,facts=facts,entity_id=entity_id,
        period_kind=period,basis="us_gaap",currency="USD",max_age=max_age)
    native=native[[c for c in native if c.startswith(("fundamentals.","mask.fundamentals."))]]
    native.index.name="known_from"
    return native.reset_index()


def align_states(states,decisions):
    import pandas as pd
    decisions=pd.DatetimeIndex(decisions).as_unit("ns")
    states=states.copy()
    states["known_from"]=pd.to_datetime(states.known_from,utc=True).dt.as_unit("ns")
    joined=pd.merge_asof(pd.DataFrame(dict(decision_at=decisions)),states,
        left_on="decision_at",right_on="known_from",direction="backward")
    elapsed=(joined.decision_at-joined.known_from).dt.total_seconds()
    for column in joined:
        if column.startswith("fundamentals.") and column.endswith("age_seconds"):
            joined[column]+=elapsed
    # Native PFE uses UTC civil dates, not fractional elapsed days.
    if "fundamentals.period_age_days" in joined:
        joined["fundamentals.period_age_days"]+=(joined.decision_at.dt.normalize()
            -joined.known_from.dt.normalize()).dt.days
    result=joined.drop(columns=["decision_at","known_from"])
    result.index=decisions
    return result


def cached_states(root,cik,facts,decisions,entity_id,period,recipe_hash,input_hash):
    import pandas as pd
    directory=Path(root)/"states"/cik
    meta=directory/(period+".json")
    if meta.exists():
        saved=json.loads(meta.read_text(encoding="utf-8"))
        path=directory/saved["path"]
        if saved["recipe_sha256"]!=recipe_hash or saved["input_sha256"]!=input_hash or sha256(path)!=saved["sha256"]:
            raise ValueError("Changed SEC sparse state cache")
        return pd.read_parquet(path)
    states=sparse_states(facts,decisions,entity_id=entity_id,period=period)
    path=directory/(period+".parquet")
    atomic_parquet(states,path)
    atomic_json(meta,dict(path=path.name,sha256=sha256(path),recipe_sha256=recipe_hash,input_sha256=input_hash))
    return states


def execute(args):
    import pandas as pd
    source=Path(args.sec_dir) if args.sec_dir else Path(args.raw_dir)/"sec_vintages"
    output=Path(args.output_dir)/"sec_sparse_v2"
    if (source/".writer.lock").exists():
        return dict(status="waiting_for_collection",reason="SEC collector still active; no partial report frozen")
    if not (source/"report.json").exists():
        return dict(status="blocked",reason="No SEC capture report")
    report=json.loads((source/"report.json").read_text(encoding="utf-8"))
    with locked(output):
        rec=recipe(output,[CONFIG,source/"report.json",source/"bindings.parquet",BASE/"recipe.json"],
            resume=args.resume,code_paths=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py",
                ROOT/"scripts/pfe/context/run_us_pfe_sec_fundamentals.py"])
        grids,decisions,keys=grid()
        bindings=pd.read_parquet(source/"bindings.parquet").set_index("ticker")
        cache={}; receipts=[]; state_counts={}; missing=[]
        for ticker,frame in grids.items():
            number=bindings.loc[ticker,"cik_str"]
            if pd.isna(number): missing.append(ticker); continue
            cik=str(int(number)).zfill(10)
            saved=report["records"].get(cik)
            if not saved or saved["status"] not in ("ready","partial"):
                missing.append(ticker); continue
            inputs=dict(facts=saved["facts"]["sha256"],keys=keys[ticker],recipe=digest(rec))
            prior=existing(output,"publication_proxy",ticker,digest(rec),inputs)
            if prior is None:
                if cik not in cache:
                    path=source/saved["facts"]["path"]
                    if sha256(path)!=saved["facts"]["sha256"]: raise ValueError("Changed SEC source facts")
                    captured=pd.read_parquet(path)
                    facts=acceptance_proxy(captured)
                    if "receipt_available_at" in captured:
                        facts["receipt_available_at"]=captured.receipt_available_at
                    if not len(facts): missing.append(ticker); continue
                    cache[cik]={}
                    for period in ("quarter","annual"):
                        cache[cik][period]=cached_states(output,cik,facts,decisions,"sec:cik:"+cik,period,
                            digest(rec),saved["facts"]["sha256"])
                    state_counts[cik]={p:len(s) for p,s in cache[cik].items()}
                parts=[]
                for period,states in cache[cik].items():
                    values=align_states(states,pd.DatetimeIndex(frame.structural_bar_close))
                    parts.append(values.rename(columns=lambda c:"sec_"+period+"."+c))
                features=pd.concat(parts,axis=1)
                features.index=pd.DatetimeIndex(frame.timestamp)
                prior=save_stage(output,"publication_proxy",ticker,features,digest(rec),inputs)
            receipts.append(prior)
            print(f"Sparse SEC {len(receipts)}/{len(grids)} {ticker}",flush=True)
        result=stage_report(output,"publication_proxy",expected=len(grids),receipts=receipts)
        result.update(updated_at=now(),missing_tickers=missing,state_counts=state_counts,
            timing="accepted/publication + 1D exploratory proxy; true receipts retained",
            point_in_time=False,numerical_engine="native PFE; cached by filing/expiry epoch",
            state_period_age="UTC calendar-day difference, not fractional days")
        atomic_json(output/"report.json",result)
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path,default=RAW)
    parser.add_argument("--sec-dir",type=Path,help="Default: offline prepared sec_vintages capture")
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    initialize(ROOT/".cache/PFE")
    result=execute(args)
    print(json.dumps({k:v for k,v in result.items() if k!="state_counts"},indent=2))


if __name__=="__main__": main()
