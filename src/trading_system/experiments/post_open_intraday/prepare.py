"""Common preparation; no networks trained and no sealed-holdout values fitted."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from trading_system.data.post_open_intraday.sources import inventory,schedule,build_prices,make_folds,utc
from trading_system.data.post_open_intraday.features import (
    morning_values,partition_labels,select_hourly,baseline_values,select_baseline,write_store,
)
from trading_system.data.post_open_intraday.dataset import FeatureStore,fit_normalization
from trading_system.data.post_open_intraday.graphs import build_adjacencies
from .artifacts import (
    atomic_write_json,code_identity,environment,bind_recipe,receipt,verified,sha256_file,stable_digest,read_json,
)


def preparation_recipe(config, columns, masks, sources):
    """Bind the resolved feature semantics as well as source bytes and code."""
    return {"schema":2,"study":asdict(config),"inputs":sources,
            "registry":{"columns":columns,"protected_masks":masks},
            "code":code_identity(),"environment":environment(),
            "non_pit_exploratory":True,"holdout_opened":False}


def prepare(root, output, config, *, audit_only=False, reuse_warmup_from=None):
    root,output = Path(root).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    columns,masks,sources,mapped = inventory(root,config)
    recipe = preparation_recipe(config,columns,masks,sources)
    signature = bind_recipe(output,"preparation-recipe.json",recipe)
    saved = verified(output,"prepared.json",signature)
    if saved:
        print("Preparation reused: all output checksums verified",flush=True)
        return saved
    audit = verified(output,"audit-complete.json",signature)
    if audit:
        prices = pd.read_parquet(output/"prices.parquet")
        clock = pd.read_parquet(output/"clock/schedule.parquet")
        details = read_json(output/"audit.json")
        warmup = utc(details["warmup_start"])
        hourly = {ticker:pd.read_parquet(mapped["hourly"][ticker]["path"],
            filters=[("timestamp",">=",warmup),("timestamp","<",utc(config.development_end))])
            for ticker in details["tickers"]}
    else:
        clock = schedule(root,output,config)
        prices,hourly,rejected,warmup = build_prices(root,output,clock,mapped,config)
        tickers = sorted(hourly)
        prices.to_parquet(output/"prices.parquet",index=False,compression="zstd")
        context = pd.read_parquet(root/config.daily_context)
        context["date"] = pd.to_datetime(context.date,utc=True)
        context = context.loc[context.date.lt(utc(config.development_end))]
        adjacency,provenance = build_adjacencies(prices,context,clock,tickers,config)
        days = sorted(adjacency)
        np.save(output/"adjacency.npy",np.stack([adjacency[d] for d in days]))
        atomic_write_json(output/"graph-provenance.json",provenance)
        atomic_write_json(output/"audit.json",{"tickers":tickers,"rejected":rejected,
            "warmup_start":warmup.isoformat(),"folds":make_folds(clock,config),
            "development_end_exclusive":config.development_end,"holdout_opened":False,
            "price_policy":config.price_source,
            "prefix_policy":"canonical daily history; no guessed 09:30 H1 opening",
            "decision":"after_regular_open_J; first-minute HLC forbidden",
            "execution":"open_proxy; next_minute_open sensitivity only",
            "state_policy":"Short/Flat/Long targets; no S3 trade-state inputs"})
        if "minute_open" in prices:
            development = prices.loc[prices.date.ge(utc(config.start))]
            coverage = {"rows":len(development),"minute_open_missing":int(development.minute_open.isna().sum()),
                "minute_close_missing":int(development.minute_close.isna().sum()),
                "next_minute_open_missing":int(development.next_minute_open.isna().sum()),
                "opening_provider_abs_difference_bps_median":float((
                    (development.minute_open/development.open-1).abs()*10000).median()),
                "note":"Cross-provider price differences are not pure execution latency. No minute value fills canonical prices."}
            atomic_write_json(output/"minute-price-audit.json",coverage)
        receipt(output,"audit-complete.json",["prices.parquet","clock/schedule.parquet","adjacency.npy",
            "graph-provenance.json","audit.json"]+(["minute-price-audit.json"] if (output/"minute-price-audit.json").exists() else []),
            {"signature":signature,"status":"audit_ready"})
    if audit_only:
        return read_json(output/"audit-complete.json")
    details = read_json(output/"audit.json")
    tickers = details["tickers"]
    baseline_marker = verified(output,"baseline-complete.json",signature)
    if baseline_marker is None:
        context = pd.read_parquet(root/config.daily_context)
        featured,baseline_columns = baseline_values(prices,context)
        baseline_names = list(baseline_columns)
        calendar = pd.DatetimeIndex(clock.date)
        # Baseline completed daily features are stored once; windows stay lazy.
        baseline = np.lib.format.open_memmap(output/"baseline.npy",mode="w+",dtype="float32",
            shape=(len(calendar),len(tickers),len(baseline_names)))
        for j,ticker in enumerate(tickers):
            baseline[:,j] = featured.loc[featured.ticker.eq(ticker)].set_index("date").reindex(calendar)[baseline_names].to_numpy(np.float32)
        baseline.flush()
        atomic_write_json(output/"baseline-columns.json",baseline_names)
        featured.to_parquet(output/"baseline-featured.parquet",index=False,compression="zstd")
        receipt(output,"baseline-complete.json",["baseline.npy","baseline-columns.json","baseline-featured.parquet"],{"signature":signature})
    else:
        featured = pd.read_parquet(output/"baseline-featured.parquet")
        baseline_columns = read_json(output/"baseline-columns.json")
    ready = verified(output,"selection-complete.json",signature)
    selections = []
    if ready:
        selections = [read_json(output/f"fold-{f['fold']}/selection.json")["hourly1024"]
                      for f in details["folds"]]
    else:
        morning_marker = verified(output,"morning-complete.json",signature)
        if morning_marker is None:
            rows,values = morning_values(root,output,prices,columns,config)
            receipt(output,"morning-complete.json",["morning.npy","morning-keys.parquet"],{"signature":signature})
        else:
            rows = pd.read_parquet(output/"morning-keys.parquet")
            values = np.load(output/"morning.npy",mmap_mode="r",allow_pickle=False)
        generated = ["morning.npy","morning-keys.parquet"]
        for fold in details["folds"]:
            folder = output/f"fold-{fold['fold']}"
            folder.mkdir(exist_ok=True)
            existing = verified(output,f"fold-{fold['fold']}/selection-complete.json",signature)
            if existing:
                selections.append(read_json(folder/"selection.json")["hourly1024"])
                generated += [f"fold-{fold['fold']}/ranking.csv",f"fold-{fold['fold']}/selection.json"]
                continue
            labels = partition_labels(prices,fold,config,"train")
            names,ranking = select_hourly(values,rows,columns,labels,config)
            old_names,old_selector = select_baseline(featured,baseline_columns,fold,config)
            selections.append(names)
            ranking.to_csv(folder/"ranking.csv",index=False)
            meta = {"fold":fold,"hourly1024":names,"daily32":old_names,"mandatory_current":["open_gap"],
                    "budget_scope":"history action + global context + current open_gap",
                    "fit_scope":"inner_TRAIN_only","selection_target":"three one-vs-rest morning volatility_position classes",
                    "shared_between_objectives":True,"baseline_selector":old_selector,
                    "protected_masks":masks,"masks_count_in_budget":False}
            atomic_write_json(folder/"selection.json",meta)
            generated += [f"fold-{fold['fold']}/ranking.csv",f"fold-{fold['fold']}/selection.json"]
            receipt(output,f"fold-{fold['fold']}/selection-complete.json",
                [f"fold-{fold['fold']}/ranking.csv",f"fold-{fold['fold']}/selection.json"],{"signature":signature})
        receipt(output,"selection-complete.json",generated,{"signature":signature})
    store_marker = verified(output,"store-complete.json",signature)
    if not store_marker:
        write_store(root,output,hourly,columns,selections,masks,config,warmup,mapped,
                    reuse_warmup_from=reuse_warmup_from)
        files = [p.relative_to(output).as_posix() for p in (output/"store").glob("*") if p.is_file()]
        files += [p.relative_to(output).as_posix() for p in (output/"warmup").glob("*") if p.is_file()]
        receipt(output,"store-complete.json",files,{"signature":signature})
    store = FeatureStore(output,config)
    for fold in details["folds"]:
        folder = output/f"fold-{fold['fold']}"
        selection = read_json(folder/"selection.json")
        for condition in ("daily32","hourly1024"):
            normal = fit_normalization(store,selection[condition],prices,fold,condition)
            atomic_write_json(folder/(condition+"-normalization.json"),normal)
        for split in ("train","inner","outer"):
            labels = partition_labels(prices,fold,config,split)
            labels.to_parquet(folder/(split+".parquet"),index=False,compression="zstd")
        print("Prepared fold " + str(fold["fold"]),flush=True)
    summary = []
    for fold in details["folds"]:
        selection = read_json(output/f"fold-{fold['fold']}/selection.json")
        chosen = set(selection["hourly1024"])
        grouped = {}
        for record in columns:
            if record["name"] in chosen:
                group = record["block"]+"/"+record["family"]
                grouped[group] = grouped.get(group,0)+1
        summary.append({"fold":fold["fold"],"hourly_total":len(chosen)+1,
            "daily_total":len(selection["daily32"])+1,"groups":grouped})
    atomic_write_json(output/"feature-summary.json",summary)
    # Capture only artifacts owned by preparation, not future training directories.
    files = [p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()
             and p.name not in ("prepared.json",".lock") and not p.name.endswith(".tmp")]
    return receipt(output,"prepared.json",files,{"signature":signature,"status":"prepared",
        "tickers":len(tickers),"folds":len(details["folds"]),"holdout_opened":False,
        "hourly_budget":config.features,"baseline_budget":config.baseline_features})
