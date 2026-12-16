"""Morning observations, TRAIN-only class ranking, and shared H1 feature storage."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from trading_system.artifacts.multimodal_study import atomic_write_json
from trading_system.features.expanded import compute_expanded_features, feature_columns, ExpandedFeatureSelector
from trading_system.labels.post_open_benchmark import build_post_open_labels
from trading_system.training.overfitting import OverfittingControlConfig, TrainOnlyFeatureSelector
from trading_system.training.feature_selection.ranking import temporal_ranking, cross_family_filter
from trading_system.training.feature_selection.budgets import nested_order
from trading_system.training.pfe_screening import BLOCKS
from .sources import utc, support


def ns(values):
    return pd.DatetimeIndex(values).as_unit("ns").asi8


def asof_indices(available_at, decision_at, *, max_age=None):
    known, query = ns(available_at), ns(decision_at)
    if len(known) and (np.diff(known) <= 0).any():
        raise ValueError("Availability clocks must be unique and sorted")
    indices = np.searchsorted(known, query, side="right") - 1
    if max_age is not None and len(known):
        age = query - known[np.clip(indices, 0, len(known)-1)]
        indices[age > pd.Timedelta(max_age).value] = -1
    return indices


def read_features(file, names, end):
    frame = pd.read_parquet(file, columns=["timestamp", "structural_bar_close", *names],
                            filters=[("timestamp", "<", utc(end))])
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if (frame.timestamp.duplicated().any() or not frame.structural_bar_close.eq(frame.timestamp+pd.Timedelta(hours=1)).all()):
        raise ValueError("Invalid H1 feature clock: " + str(file))
    return frame


def morning_values(root, output, prices, columns, config):
    rows = prices.loc[prices.date.ge(utc(config.start)) & prices.date.lt(utc(config.development_end))].reset_index(drop=True)
    values = np.lib.format.open_memmap(Path(output)/"morning.npy", mode="w+", dtype="float32",
                                     shape=(len(rows), len(columns)))
    values[:] = np.nan
    lookup = {r["name"]: i for i,r in enumerate(columns)}
    for block in BLOCKS:
        names = [r["name"] for r in columns if r["block"] == block.name]
        if not names:
            continue
        positions = [lookup[n] for n in names]
        for file in sorted((Path(root)/block.path/block.folder).glob("*.parquet")):
            indices = rows.index.to_numpy() if block.global_block else rows.index[rows.ticker.eq(file.stem)].to_numpy()
            if not len(indices):
                continue
            frame = read_features(file, names, config.development_end)
            where = asof_indices(frame.structural_bar_close, rows.loc[indices,"open_at"], max_age="4D")
            valid = where >= 0
            sampled = frame[names].to_numpy(dtype=np.float32)
            if np.isinf(sampled).any():
                raise ValueError("Infinite PFE candidate")
            values[np.ix_(indices[valid], positions)] = sampled[where[valid]]
        values.flush()
        print("Morning features " + block.name, flush=True)
    rows.to_parquet(Path(output)/"morning-keys.parquet", index=False)
    return rows, values


def partition_labels(prices, fold, config, split):
    first, last = utc(fold[split+"_start"]), utc(fold[split+"_end"])
    frame = prices.copy()
    # Retrospective corporate-action quality exclusions are labels only.
    # They cannot enter a class state that later influences a known label.
    exclusion = pd.Series(False, index=frame.index)
    for _, part in frame.groupby("ticker", sort=False):
        part = part.sort_values("date")
        count = part.label_price_unknown.astype(int).rolling(config.horizon, min_periods=1).sum().shift(-(config.horizon-1))
        exclusion.loc[part.index] = count.fillna(0).gt(0).to_numpy()
    frame["_label_known"] = ~exclusion
    labels = build_post_open_labels(frame, "volatility_position", horizon=config.horizon,
        volatility_window=config.volatility_window, long_threshold=config.long_threshold,
        short_threshold=config.short_threshold, exit_threshold=config.exit_threshold,
        min_holding_period=config.min_holding_period, cost_bps=config.cost_bps,
        partition_start=first, partition_end=last-pd.Timedelta(nanoseconds=1))
    labels = labels.loc[labels.date.ge(first) & labels.date.lt(last)].sort_values(["date","ticker"]).reset_index(drop=True)
    return labels


def select_hourly(values, rows, columns, labels, config):
    indexed = rows.set_index(["date","ticker"])
    selected = labels.loc[labels._label_known].copy()
    positions = indexed.index.get_indexer(pd.MultiIndex.from_frame(selected[["date","ticker"]]))
    if (positions < 0).any() or len(positions) < 100:
        raise ValueError("Too few known morning labels for feature ranking")
    x = np.asarray(values[positions], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(x,axis=0), np.nanmax(x,axis=0)
    keep = np.flatnonzero(np.isfinite(lo) & np.isfinite(hi) & (hi > lo))
    records = [columns[j] for j in keep]
    x = x[:,keep]
    keys = pd.DataFrame({"structural_bar_close": pd.to_datetime(selected.open_at,utc=True).to_numpy(),
                         "target_available_at": pd.to_datetime(selected.label_end_date,utc=True).map(
                             dict(zip(rows.date,rows.close_at))).to_numpy()})
    # Three one-vs-rest associations avoid treating class IDs as equally spaced returns.
    ranked = []
    for label in range(3):
        keys["target"] = selected.Label_id.eq(label).to_numpy(dtype=float)
        ranked.append(temporal_ranking(x, keys, records, min_observed=20))
    result = ranked[0].copy()
    for field in ("stability_score", "median_abs_pearson", "median_binned_effect"):
        result[field] = np.mean([r[field].to_numpy() for r in ranked],axis=0)
    result["supported_periods"] = np.max([r.supported_periods.to_numpy() for r in ranked],axis=0)
    result = cross_family_filter(x, result, threshold=config.correlation)
    order = nested_order(result)
    budget = config.features-1
    if len(order) < budget:
        raise ValueError(f"Only {len(order)} admissible morning candidates for required {budget}; no artificial padding")
    names = order[:budget]
    result["selected"] = result.name.isin(names)
    return names, result


def baseline_values(prices, context):
    frame = prices.copy()
    globals_ = context.copy()
    globals_["date"] = pd.to_datetime(globals_.date,utc=True)
    globals_["market_close"] = globals_["spy_close"]
    if "market_close" not in frame:
        frame = frame.merge(globals_[["date","market_close"]],on="date",how="left",validate="many_to_one")
    columns = feature_columns(("technical","market","sector"))
    features = compute_expanded_features(frame)
    return features, columns


def select_baseline(featured, columns, fold, config):
    # Snapshot at morning J = completed-session J-1, just as the historical runner.
    work = featured.sort_values(["ticker","date"]).copy()
    lagged = work.groupby("ticker",sort=False)[list(columns)].shift(1)
    lagged.index = work.index
    work.loc[:,list(columns)] = lagged
    train = work.loc[work.date.ge(utc(fold["train_start"])) & work.date.lt(utc(fold["train_end"]))]
    coverage = ExpandedFeatureSelector(.5).fit(train, columns)
    selector = TrainOnlyFeatureSelector(OverfittingControlConfig(max_features=config.baseline_features-1,
        max_feature_correlation=.95)).fit(train,coverage.columns,supervised=False)
    names = list(selector.columns)
    if len(names) != config.baseline_features-1:
        raise ValueError("Historical feature selector cannot supply the baseline budget")
    return names, {"coverage":coverage.state_dict(),"selector":selector.state_dict()}


def write_store(root, output, hourly, columns, selected_by_fold, masks, config, warmup, mapped, *, reuse_warmup_from=None):
    output = Path(output)
    folder = output/"store"
    folder.mkdir(exist_ok=True)
    selected = set().union(*map(set,selected_by_fold))
    registry = [r for r in columns if r["name"] in selected]
    node = [r["name"] for r in registry if not r["global_block"]]
    market = [r["name"] for r in registry if r["global_block"]]
    positions = {"node":{n:i for i,n in enumerate(node)},"market":{n:i for i,n in enumerate(market)}}
    pfe_names = [r["name"] for r in registry if r["block"] == "ohlcv"]
    warm_folder = output/"warmup"
    if pfe_names:
        request = {"stage":"warmup","output":str(warm_folder.resolve()),
            "pfe_checkout":str((Path(root)/config.pfe_checkout).resolve()),
            "start":warmup.isoformat(),"end":utc(config.start).isoformat(),"names":pfe_names,
            "sources":{ticker:mapped["hourly"][ticker] for ticker in hourly}}
        if reuse_warmup_from is not None:
            from .warmup import import_verified_warmup
            import_verified_warmup(root,output,request,reuse_warmup_from)
        support(root,output,request,config)
    clocks = {ticker:frame.timestamp.reset_index(drop=True) for ticker,frame in hourly.items()}
    global_clock = pd.DatetimeIndex(sorted(set().union(*(set(s) for s in clocks.values()))))
    np.save(folder/"market-times.npy",global_clock.as_unit("ns").asi8 + pd.Timedelta(hours=1).value)
    g = np.lib.format.open_memmap(folder/"market.npy",mode="w+",dtype="float32",shape=(len(global_clock),len(market)))
    g[:] = np.nan
    for block in BLOCKS:
        names = [r["name"] for r in registry if r["block"] == block.name]
        if not names or not block.global_block:
            continue
        files = list((Path(root)/block.path/block.folder).glob("*.parquet"))
        if len(files) != 1:
            raise ValueError("Global PFE block must have exactly one source")
        frame = read_features(files[0],names,config.development_end).set_index("timestamp")
        g[:,[positions["market"][n] for n in names]] = frame.reindex(global_clock)[names].to_numpy(np.float32)
    g.flush()
    for ticker,clock in clocks.items():
        np.save(folder/(ticker+"-times.npy"),ns(clock)+pd.Timedelta(hours=1).value)
        target = np.lib.format.open_memmap(folder/(ticker+".npy"),mode="w+",dtype="float32",shape=(len(clock),len(node)))
        target[:] = np.nan
        for block in BLOCKS:
            names = [r["name"] for r in registry if r["block"] == block.name and not block.global_block]
            if not names:
                continue
            path = Path(root)/block.path/block.folder/(ticker+".parquet")
            if not path.is_file() and block.name != "ohlcv":
                # Same policy as morning_values: an absent optional sidecar is
                # unknown, not a reason to drop a fixed-universe asset or fill it.
                continue
            frame = read_features(path,names,config.development_end)
            if block.name == "ohlcv":
                prefix = pd.read_parquet(warm_folder/(ticker+".parquet"))
                frame = pd.concat([prefix,frame],ignore_index=True).sort_values("timestamp")
                if frame.timestamp.duplicated().any():
                    raise ValueError("Warmup overlaps frozen annual features")
            target[:,[positions["node"][n] for n in names]] = frame.set_index("timestamp").reindex(pd.DatetimeIndex(clock))[names].to_numpy(np.float32)
        target.flush()
        print("Shared H1 store " + ticker,flush=True)
    atomic_write_json(folder/"columns.json",{"node":node,"market":market,"registry":registry,
        "protected_masks":masks,"masks_are_budget_features":False,
        "prefix_limit":"OHLCV recomputed offline; other pre-year sidecars unknown, never backfilled"})
    return registry
