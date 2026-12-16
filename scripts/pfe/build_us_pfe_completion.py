"""Materialize missing local/public PFE features on the original one-year grid."""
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
    ROOT, CONFIG, BASE, ADDITIONAL, EXTERNAL_OLD, OUTPUT, RAW, DAILY,
    START, END, config, now, initialize, locked, recipe, sha256, digest,
    atomic_json, atomic_parquet, grid, numeric, save_stage, stage_report, captured,
    canonical_daily, read_verified, existing,
)


def schedule():
    from pfe import exchange_schedule
    return exchange_schedule("2023-01-01", "2026-12-31", "XNYS")


def macro_completion(decisions):
    import pandas as pd
    from pfe import compute_fred_features
    report = json.loads((EXTERNAL_OLD / "report.json").read_text(encoding="utf-8"))
    parts, source_frames = [], {}
    for identifier, receipt in report["sources"].items():
        if identifier in ("CBOE_VIX", "SEC", "UCDP") or receipt["status"] != "ready":
            continue
        observations = read_verified(EXTERNAL_OLD, {"features": receipt})
        source_frames[identifier] = observations
        names = tuple(f"macro.{identifier}.{suffix}" for suffix in (
            "revision", "mean_w12", "std_w12", "slope_w12"))
        result = compute_fred_features(decisions, observations=observations, names=names,
            windows=(12,), max_age="7D" if identifier in ("DFF", "DGS2", "DGS10") else "65D")
        parts.append(result.loc[:, list(names)])
    # Rates share Percent units, daily frequency and seasonal-adjustment convention.
    if {"DGS2", "DGS10"}.issubset(source_frames):
        combined = pd.concat([source_frames["DGS2"], source_frames["DGS10"]], ignore_index=True)
        names = ("macro.pair[DGS10,DGS2].spread", "macro.pair[DGS10,DGS2].ratio")
        result = compute_fred_features(decisions, observations=combined,
            pairs=(("DGS10", "DGS2"),), names=names, windows=(12,), max_age="7D")
        parts.append(result.loc[:, list(names)])
    return numeric(pd.concat(parts, axis=1))


def reference_completion(decisions, calendar):
    import pandas as pd
    from pfe import compute_reference_features
    from scripts.pfe.context.build_us_pfe_additional_features import REFS
    source = ROOT / "data/processed/us_market_context_daily.parquet"
    data = pd.read_parquet(source)
    parts = []
    for identifier in REFS:
        observations = canonical_daily(data, identifier, identifier.lower()+"_close", calendar,
            "local_daily_reference_20261015")
        names = tuple(f"reference[{identifier}].{suffix}" for suffix in (
            "level", "return", "log_return", "point_in_time", "price_basis_known",
            *(f"{metric}_w{window}" for window in (5, 20, 60)
              for metric in ("mean", "std", "zscore", "momentum"))))
        result = compute_reference_features(decisions, references=observations,
            reference_ids=(identifier,), windows=(5,20,60), names=names, max_age="4D")
        parts.append(result.loc[:, list(names)].rename(columns=lambda c: "completion." + c))
    report=json.loads((EXTERNAL_OLD/"report.json").read_text(encoding="utf-8"))
    receipt=report["sources"]["CBOE_VIX"]
    observations=read_verified(EXTERNAL_OLD,{"features":receipt})
    observations=observations.loc[observations.observation_date.isin(calendar.index)
        & observations.observation_date.between("2025-04-01","2026-10-13")].copy()
    days=observations.observation_date
    observations["observed_at"]=pd.to_datetime(days.map(calendar.close_at),utc=True)
    observations["available_at"]=(pd.DatetimeIndex(days).tz_localize("America/New_York")
        +pd.DateOffset(days=1)).tz_convert("UTC")
    for key,value in dict(instrument_id="VIX",symbol="VIX",asset_class="volatility",currency=None,
        calendar="XNYS_reconstructed_daily_proxy",frequency="daily",price_adjustment="unknown",
        availability_basis="reconstructed").items(): observations[key]=value
    suffixes=("level","return","log_return","point_in_time","price_basis_known",
        *(f"{metric}_w{window}" for window in (5,20,60) for metric in ("mean","std","zscore","momentum")))
    names=tuple("reference[VIX]."+suffix for suffix in suffixes)
    result=compute_reference_features(decisions,references=observations,reference_ids=("VIX",),
        windows=(5,20,60),names=names,max_age="4D")
    parts.append(result.loc[:,list(names)].rename(columns=lambda c:"completion."+c))
    return numeric(pd.concat(parts, axis=1))


def daily_quality(data, decisions, calendar, ticker):
    import numpy as np
    import pandas as pd
    from pfe import normalize_daily_bars, compute_daily_features
    selected = data.loc[data.ticker.eq(ticker) & pd.to_datetime(data.date,utc=True).ge(
        pd.Timestamp("2025-04-01T00:00:00Z"))].copy()
    dates = pd.to_datetime(selected.date, utc=True).dt.strftime("%Y-%m-%d")
    selected = selected.loc[dates.isin(calendar.index)].reset_index(drop=True)
    dates = pd.to_datetime(selected.date, utc=True).dt.strftime("%Y-%m-%d")
    available = (pd.DatetimeIndex(dates).tz_localize("America/New_York")
                 + pd.DateOffset(days=1)).tz_convert("UTC")
    frame = selected[["open","high","low","close","volume"]].copy()
    frame["session_date"], frame["available_at"] = dates, available
    frame["point_in_time"] = False
    canonical = normalize_daily_bars(frame, schedule=calendar, instrument_id=ticker,
        entity_id="security:"+ticker, source_id="local_daily_snapshot", currency="USD",
        price_adjustment="unknown", volume_adjustment="unknown", session_scope="unknown",
        availability_basis="unknown")
    # Request no OHLCV indicators: only the native daily metadata/quality outputs.
    native = compute_daily_features(canonical, schedule=calendar, groups=(), include_masks=False)
    fields = [c for c in native if c.startswith("quality.")]
    chosen = native[["available_at", "session_close", *fields]].sort_values("available_at")
    joined = pd.merge_asof(pd.DataFrame(dict(decision_at=decisions)), chosen,
        left_on="decision_at", right_on="available_at", direction="backward")
    out = pd.DataFrame(index=decisions)
    for field in fields:
        out["daily."+field] = pd.to_numeric(joined[field], errors="coerce").to_numpy(dtype=float,na_value=np.nan)
    out["daily.quality.age_seconds"] = (joined.decision_at-joined.session_close).dt.total_seconds().to_numpy()
    out["daily.quality.availability_age_seconds"] = (joined.decision_at-joined.available_at).dt.total_seconds().to_numpy()
    fresh = joined.available_at.notna() & (joined.decision_at-joined.available_at).le(pd.Timedelta("4D"))
    for field in out:
        if not field.endswith("age_seconds"):
            out.loc[~fresh.to_numpy(),field] = np.nan
    out["daily.mask.fresh"] = fresh.to_numpy(dtype=float)
    out["daily.mask.point_in_time"] = 0.
    out["daily.quality.price_basis_known"] = 0.
    out["daily.quality.volume_basis_known"] = 0.
    return numeric(out)


def political_completion(decisions, raw):
    """Explicit retrospective state reconstruction, never a receipt-time PIT claim."""
    import re
    import pandas as pd
    from pfe import compute_political_features
    path = raw / "receipts/politics_house_government.json"
    if not path.exists():
        return None
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["status"] != "ready":
        return None
    body = raw / receipt["path"]
    if sha256(body) != receipt["sha256"]:
        raise ValueError("Changed official politics evidence")
    # Restrict verification to the 119th Congress row, not other occurrences on the page.
    text = body.read_text(encoding="utf-8", errors="strict")
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", text, flags=re.S|re.I)
    selected = [re.sub(r"<[^>]+>", " ", row) for row in rows if "119th" in row]
    if len(selected) != 1 or len(re.findall("Republican",selected[0],re.I)) < 3 or "Trump" not in selected[0]:
        raise ValueError("Official political row differs from the reviewed 119th Congress state")
    records = []
    for state, instant in (("president","2025-01-20T17:00:00Z"),
                           ("house","2025-01-03T17:00:00Z"),("senate","2025-01-03T17:00:00Z")):
        records.append(dict(record_id=state+"_119", state_kind=state, party="republican",
            effective_from=instant, available_at=instant, source_id="house_history_proxy",
            revision_id=receipt["sha256"], point_in_time=False,
            ingested_at=receipt["received_at"], source_url=receipt["url"],
            availability_basis="reconstructed",
            timing_note="explicit retrospective effective-date reconstruction; NOT publication"))
    history = pd.DataFrame(records)
    # The original receipt remains intact; only this explicitly named exploratory view uses the proxy.
    atomic_parquet(history, raw / "political_history_exploratory.parquet")
    result = compute_political_features(decisions, history=history)
    names = [c for c in result if any(part in c for part in
             (".president.",".house.",".senate.","unified_government","divided_government",".mask.government"))]
    return numeric(result[names].rename(columns=lambda c:c.replace("politics.","politics_retrospective.",1)))


def public_context(decisions, raw):
    import pandas as pd
    from pfe import compute_fred_features, compute_reference_features
    parts, status = [], {}
    for identifier in config()["fred_series"]:
        observations, receipt = captured(raw, "fred_"+identifier)
        if observations is None:
            status[identifier] = "unavailable"
            continue
        suffixes = ("level","change","pct_change","revision","is_revision","age_seconds",
                    "observation_age_seconds","point_in_time",*(f"{metric}_w{window}"
                     for window in (5,20,60) for metric in ("mean","std","zscore","slope")))
        names = tuple(f"macro.{identifier}.{s}" for s in suffixes)
        result = compute_fred_features(decisions, observations=observations, names=names,
                                      windows=(5,20,60), max_age="10D")
        parts.append(result.loc[:,list(names)])
        reference=observations.copy()
        definitions={"DEXUSEU":("EURUSD_H10","fx","EUR","USD"),
            "DEXJPUS":("USDJPY_H10","fx","USD","JPY"),
            "DEXTAUS":("USDTWD_H10","fx","USD","TWD"),
            "DCOILWTICO":("WTI_SPOT_EIA","commodity",None,None),
            "DHHNGSP":("HENRY_HUB_SPOT_EIA","commodity",None,None)}
        symbol,kind,base_currency,quote_currency=definitions[identifier]
        for key,value in dict(instrument_id=symbol,symbol=symbol,asset_class=kind,
            currency=quote_currency if kind=="fx" else "USD",base_currency=base_currency,
            quote_currency=quote_currency,calendar="FRED_daily_economic_labels",frequency="daily",
            price_adjustment="unknown",observed_at=pd.NaT).items(): reference[key]=value
        if kind=="fx": reference["unit"]=quote_currency+"/"+base_currency
        reference_names=tuple(f"reference[{symbol}].{suffix}" for suffix in (
            "level","return","log_return","point_in_time","price_basis_known","age_seconds",
            *(f"{metric}_w{window}" for window in (5,20,60)
              for metric in ("mean","std","zscore","momentum"))))
        computed=compute_reference_features(decisions,references=reference,reference_ids=(symbol,),
            windows=(5,20,60),names=reference_names,max_age="10D")
        parts.append(computed.loc[:,list(reference_names)])
        status[identifier] = dict(status=receipt["status"], quote=config()["fred_series"][identifier]["quote"])
    return numeric(pd.concat(parts,axis=1)) if parts else None, status


def prospective_context(raw, output):
    """Compute native receipt-aware outputs; historical holes are not filled."""
    import pandas as pd
    from pfe import compute_cot_features, compute_international_features, InternationalSeries, compute_gdelt_features
    stamp = pd.DatetimeIndex([pd.Timestamp(now())])
    reports = {}
    cot, _ = captured(raw,"cot_es")
    if cot is not None and len(cot):
        result = compute_cot_features(stamp,cot,entity_id="factor:cot_es_noncommercial",
            report="legacy_futures",long_metric="noncommercial_long",short_metric="noncommercial_short")
        atomic_parquet(result.reset_index(names="decision_at"), output/"prospective/cot.parquet")
        reports["cot"] = dict(status="computed_receipt_only",historical_usable=False,
            reason="Verified historical release times missing; no assumed Friday calendar, including shutdown periods")
    collected = [captured(raw,f"tsmc_{year}")[0] for year in config()["tsmc_years"]]
    collected = [f for f in collected if f is not None and len(f)]
    if collected:
        observations = pd.concat(collected,ignore_index=True)
        result = compute_international_features(stamp,observations,series=[InternationalSeries(
            "tsmc_revenue","external:tsmc","revenue","million_TWD","tsmc","monthly",
            max_age="45D",max_observation_age="90D")])
        atomic_parquet(result.reset_index(names="decision_at"),output/"prospective/tsmc.parquet")
        reports["tsmc"] = dict(status="computed_receipt_only",historical_usable=False,
            reason="Monthly release timestamps/archives not yet verified; current annual page is not an old vintage")
    detections,_=captured(raw,"gdelt_pilot_tail")
    if detections is not None and len(detections):
        result=compute_gdelt_features(stamp,detections,entity_id="context:us_market_news")
        atomic_parquet(result.reset_index(names="decision_at"),output/"prospective/gdelt.parquet")
        reports["gdelt"]=dict(status="computed_receipt_only",historical_usable=False,
            reason="Seven-day sampled detections, not annual ticker news; not verified financial events")
    ucdp=[captured(raw,"ucdp_"+item["version"].replace(".","_"))[0] for item in config()["ucdp"]]
    ucdp=[frame for frame in ucdp if frame is not None and len(frame)]
    if ucdp:
        from pfe import compute_conflict_features
        observations=pd.concat(ucdp,ignore_index=True)
        # A later download of an OLD month must not supersede a newer provider revision.
        # This is an explicitly current receipt view, never historical re-dating.
        observations["_version_order"]=observations.provider_version.map(
            lambda value:tuple(map(int,value.split("."))))
        observations=observations.sort_values("_version_order").drop_duplicates(
            ["entity_id","metric"],keep="last").drop(columns="_version_order")
        result=compute_conflict_features(stamp,observations,windows=("30D","90D"),
            limits=dict(max_history_rows=100000,max_decisions=1,max_output_cells=10000,max_work=500000))
        result["conflicts.quality.current_release_covers_decision"]=0.
        result["conflicts.quality.last_covered_day_age"]=(stamp[0]-pd.Timestamp(
            max(o["coverage_end"] for o in config()["ucdp"]),tz="UTC")).total_seconds()/86400
        atomic_parquet(result.reset_index(names="decision_at"),output/"prospective/ucdp.parquet")
        reports["ucdp"]=dict(status="computed_receipt_only",historical_usable=False,
            selected_records=len(observations),last_release_coverage="2026-08-31",
            reason="Public releases stop before pilot end; true historical release times unavailable. Counts describe observed corpus only.")
    atomic_json(output/"prospective/report.json",reports)
    return reports


def execute(args):
    import pandas as pd
    root=Path(args.output_dir)
    stage=args.stage
    code=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py"]
    with locked(root/stage):
        inputs=[CONFIG,BASE/"recipe.json"]
        if stage=="local":
            inputs += [DAILY,ROOT/"data/processed/us_market_context_daily.parquet",EXTERNAL_OLD/"report.json"]
        else:
            inputs += [Path(args.raw_dir)/"report.json"]
        rec=recipe(root/stage,inputs,resume=args.resume,code_paths=code)
        frames,decisions,hashes=grid()
        calendar=schedule()
        results={}
        global_inputs=dict(recipe=digest(rec),base_keys=digest(hashes))
        def global_values(build):
            values=build()
            if values is not None:
                values=values.copy()
                values.index=values.index-pd.Timedelta("1h")
            return values
        if stage=="local":
            for label,build in (("macro",lambda:macro_completion(decisions)),
                                ("references",lambda:reference_completion(decisions,calendar))):
                prior=existing(root,stage+"/"+label,"GLOBAL",digest(rec),global_inputs)
                receipt=prior or save_stage(root,stage+"/"+label,"GLOBAL",global_values(build),digest(rec),global_inputs)
                results[label]=stage_report(root,stage+"/"+label,expected=1,receipts=[receipt])
                print(f"PFE local {label}: {results[label]['columns']} columns",flush=True)
            daily=pd.read_parquet(DAILY)
            daily["date"]=pd.to_datetime(daily.date)
            receipts=[]
            for pos,(ticker,keys) in enumerate(frames.items(),1):
                dep=dict(global_inputs,ticker_keys=hashes[ticker])
                prior=existing(root,stage+"/daily",ticker,digest(rec),dep)
                if prior is None:
                    values=daily_quality(daily,pd.DatetimeIndex(keys.structural_bar_close),calendar,ticker)
                    values.index=pd.DatetimeIndex(keys.timestamp)
                    prior=save_stage(root,stage+"/daily",ticker,values,digest(rec),dep)
                receipts.append(prior)
                if pos%20==0: print(f"PFE daily quality: {pos}/{len(frames)}",flush=True)
            results["daily"]=stage_report(root,stage+"/daily",expected=len(frames),receipts=receipts)
        else:
            for label,build in (("market",lambda:public_context(decisions,Path(args.raw_dir))[0]),
                                ("politics",lambda:political_completion(decisions,Path(args.raw_dir)))):
                prior=existing(root,stage+"/"+label,"GLOBAL",digest(rec),global_inputs)
                if prior is None:
                    values=global_values(build)
                    if values is None:
                        results[label]=dict(status="blocked",reason="Required capture unavailable")
                        continue
                    prior=save_stage(root,stage+"/"+label,"GLOBAL",values,digest(rec),global_inputs)
                results[label]=stage_report(root,stage+"/"+label,expected=1,receipts=[prior])
                print(f"PFE public {label}: {results[label]['columns']} columns",flush=True)
            results["prospective"]=prospective_context(Path(args.raw_dir),root/stage)
        atomic_json(root/stage/"report.json",dict(completed_at=now(),blocks=results,point_in_time=False))
    return results


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("local","public"),default="local")
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--raw-dir",type=Path,default=RAW)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    initialize(ROOT/".cache/PFE")
    result=execute(args)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
