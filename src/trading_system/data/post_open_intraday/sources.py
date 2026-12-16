"""Verified local inputs, XNYS sessions, and explicit regular-session prices."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from trading_system.artifacts.multimodal_study import atomic_write_json, sha256_file
from trading_system.training.pfe_screening import registry, read_json, BLOCKS


def utc(value):
    return pd.Timestamp(value, tz="UTC") if pd.Timestamp(value).tz is None else pd.Timestamp(value).tz_convert("UTC")


def inventory(root, config):
    root = Path(root)
    columns, masks, sources = registry(root)
    mapped = {}
    for key, folder, field in (("minute", config.minute_dir, "source_records"),
                               ("hourly", config.hourly_dir, "results")):
        directory = root / folder
        report = read_json(directory / "report.json")
        items = {r["ticker"]: r for r in report[field] if "path" in r and "sha256" in r}
        mapped[key] = {}
        sources.append({"path": (Path(folder) / "report.json").as_posix(),
                        "sha256": sha256_file(directory / "report.json"), "block": "receipt"})
        for ticker, item in items.items():
            path = directory / item["path"]
            sources.append({"path": path.relative_to(root).as_posix(), "sha256": item["sha256"], "block": key})
            mapped[key][ticker] = {"path": str(path.resolve()), "sha256": item["sha256"]}
    for name in (config.daily_context, config.daily_metadata):
        sources.append({"path": name, "sha256": sha256_file(root / name), "block": "context_metadata"})
    # Registered action observations are used only as price-quality guards,
    # never retroactively supplied as morning announcement features.
    actions = root / "data/external/pfe-completion/one-year-20251014-20261014-v2/actions_v2/normalized"
    mapped["actions"] = {}
    for p in sorted(actions.glob("*.parquet")):
        sources.append({"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p), "block": "actions"})
        mapped["actions"][p.stem] = str(p)
    for source in sources:
        if sha256_file(root / source["path"]) != source["sha256"]:
            raise ValueError("Changed registered input: " + source["path"])
    return columns, masks, sources, mapped


def support(root, output, request, config):
    request_path = Path(output) / ("support-" + request["stage"] + ".json")
    atomic_write_json(request_path, request)
    runtime = Path(root) / config.pfe_python
    if not runtime.is_file():
        raise ValueError("Missing isolated PFE runtime: " + str(runtime))
    subprocess.run([str(runtime), "-B", "-u", str(Path(root) / "scripts/training/prepare_post_open_support.py"),
                    "--request", str(request_path)], cwd=root, check=True)


def schedule(root, output, config):
    folder = Path(output) / "clock"
    path = folder / "schedule.parquet"
    if not path.exists():
        support(root, output, {"stage": "schedule", "start": (utc(config.start) - pd.Timedelta(days=620)).date().isoformat(),
                "end": (utc(config.development_end) - pd.Timedelta(days=1)).date().isoformat(),
                "output": str(folder.resolve())}, config)
    result = pd.read_parquet(path)
    for name in ("date", "open_at", "close_at"):
        result[name] = pd.to_datetime(result[name], utc=True)
    if (result.date.duplicated().any() or not result.date.is_monotonic_increasing
            or not result.open_at.lt(result.close_at).all()):
        raise ValueError("Invalid XNYS schedule")
    if not result.close_at.lt(utc(config.development_end)).all():
        raise ValueError("Schedule reaches sealed holdout")
    return result


def minute_daily(frame, clock, ticker):
    """Exact 09:30-bar OPEN only; never its final high/low/close as an input."""
    if frame.timestamp.duplicated().any() or not frame.timestamp.is_monotonic_increasing:
        raise ValueError("Minute bars must be sorted and unique")
    bars = frame.set_index("timestamp")
    for name in ("open", "high", "low", "close"):
        observed = pd.to_numeric(bars[name], errors="coerce")
        if (observed.dropna() <= 0).any() or np.isinf(observed).any():
            raise ValueError("Invalid minute prices: " + ticker)
    dates = pd.DatetimeIndex(clock.date)
    result = pd.DataFrame({"date": dates, "ticker": ticker,
        "open": bars.open.reindex(pd.DatetimeIndex(clock.open_at)).to_numpy(),
        "close": bars.close.reindex(pd.DatetimeIndex(clock.close_at - pd.Timedelta(minutes=1))).to_numpy(),
        "next_minute_open": bars.open.reindex(pd.DatetimeIndex(clock.open_at + pd.Timedelta(minutes=1))).to_numpy()})
    # Daily aggregates are label/past-session inputs, never morning-J inputs.
    ends = pd.DatetimeIndex(clock.close_at).as_unit("ns").asi8
    starts = pd.DatetimeIndex(clock.open_at).as_unit("ns").asi8
    stamps = pd.DatetimeIndex(bars.index).as_unit("ns").asi8
    assigned = np.searchsorted(starts, stamps, side="right") - 1
    valid = (assigned >= 0) & (assigned < len(clock))
    valid &= stamps < ends[np.clip(assigned, 0, len(clock)-1)]
    regular = bars.loc[valid].copy()
    regular["_day"] = assigned[valid]
    grouped = regular.groupby("_day").agg(high=("high", "max"), low=("low", "min"),
        volume=("volume", "sum"), observed_minutes=("open", "count"))
    for col in grouped:
        result[col] = grouped[col].reindex(range(len(clock))).to_numpy()
    result["expected_minutes"] = ((clock.close_at-clock.open_at).dt.total_seconds()/60).to_numpy()
    return result


def previous_h1_closes(frame, clock):
    values = frame.set_index("timestamp").close
    values.index = values.index + pd.Timedelta(hours=1)
    return values.reindex(pd.DatetimeIndex(clock.close_at)).to_numpy(float)


def make_folds(clock, config):
    days = clock.loc[clock.date.ge(utc(config.start)) & clock.date.lt(utc(config.development_end))].reset_index(drop=True)
    initial = int(len(days) * config.initial_train_fraction)
    edges = np.linspace(initial, len(days), config.n_folds+1).astype(int)
    result = []
    for i in range(config.n_folds):
        end = edges[i]
        train_end = end - config.gap_sessions
        inner_start = int(train_end * (1-config.inner_val_fraction))
        inner_end = inner_start - config.gap_sessions
        if inner_end <= config.horizon or edges[i+1]-end <= config.horizon:
            raise ValueError("Too few complete sessions after gap and target purging")
        result.append({"fold": i,
            "train_start": days.date.iloc[0].isoformat(),
            "train_end": days.date.iloc[inner_end].isoformat(),
            "inner_start": days.date.iloc[inner_start].isoformat(),
            "inner_end": days.date.iloc[train_end].isoformat(),
            "outer_start": days.date.iloc[end].isoformat(),
            "outer_end": (days.date.iloc[edges[i+1]] if edges[i+1] < len(days) else utc(config.development_end)).isoformat()})
    return result


def build_prices(root, output, clock, mapped, config):
    """Eligibility is frozen at earliest inner TRAIN; later quote defects fail."""
    dates = pd.DatetimeIndex(clock.date)
    prior = clock.loc[clock.date.lt(utc(config.start))]
    if len(prior) < max(config.context_sessions+5, config.graph_lookback+1):
        raise ValueError("Calendar lacks graph/context initialization")
    warmup = prior.date.iloc[-config.context_sessions-5]
    first_end = utc(make_folds(clock, config)[0]["train_end"])
    train = (dates >= utc(config.start)) & (dates < first_end)
    dev = (dates >= utc(config.start)) & (dates < utc(config.development_end))
    graph_prefix = (dates < utc(config.start)) & (dates >= prior.date.iloc[-config.graph_lookback-1])
    historical = pd.read_parquet(Path(root)/config.daily_metadata,filters=[
        ("date",">=",dates[0].tz_localize(None)),("date","<",utc(config.development_end).tz_localize(None))])
    historical["date"] = pd.to_datetime(historical.date,utc=True)
    by_ticker = {ticker:part.set_index("date") for ticker,part in historical.groupby("ticker")}
    parts, rejected, hourly = [], {}, {}
    for ticker in sorted(set(mapped["minute"]) & set(mapped["hourly"])):
        raw = pd.read_parquet(mapped["hourly"][ticker]["path"], filters=[("timestamp", ">=", dates[0]),
            ("timestamp", "<", utc(config.development_end))])
        raw = raw.sort_values("timestamp").reset_index(drop=True)
        if raw.timestamp.duplicated().any():
            raise ValueError("Duplicate H1 source timestamps: "+ticker)
        previous = previous_h1_closes(raw, clock)
        minute = pd.read_parquet(mapped["minute"][ticker]["path"], filters=[("timestamp", ">=", warmup),
            ("timestamp", "<", utc(config.development_end))])
        minute = minute.sort_values("timestamp").reset_index(drop=True)
        minute_prices = minute_daily(minute, clock, ticker)
        daily = minute_prices
        if config.price_source == "historical_daily":
            if ticker not in by_ticker:
                rejected[ticker] = {"reason":"no_canonical_daily_prices"}
                continue
            daily = by_ticker[ticker].reindex(dates).copy().reset_index(names="date")
            daily["ticker"] = ticker
            for col in ("next_minute_open","observed_minutes","expected_minutes"):
                daily[col] = minute_prices[col].to_numpy()
            daily["minute_open"] = minute_prices.open.to_numpy()
            daily["minute_close"] = minute_prices.close.to_numpy()
            daily["label_price_unknown"] = False
        else:
            daily["label_price_unknown"] = False
        before = daily.date.lt(utc(config.start)).to_numpy()
        # Prefix CLOSE is observed exactly at the regular-session close.
        # Unknown prefix opening/high/low/volume are NOT invented from a 10:00 bar.
        if config.price_source == "minute_strict":
            daily.loc[before & daily.close.isna().to_numpy(), "close"] = previous[before & daily.close.isna().to_numpy()]
        available = np.isfinite(daily.open.to_numpy()) & np.isfinite(daily.close.to_numpy())
        graph_prices = daily.adj_close.to_numpy(float) if "adj_close" in daily else previous
        if not available[train].all() or not np.isfinite(graph_prices[graph_prefix]).all() or raw.timestamp.min() > warmup:
            rejected[ticker] = {"reason": "incomplete_earliest_TRAIN_or_graph_context",
                "missing_train_prices": int((~available[train]).sum()),
                "missing_graph_prefix": int((~np.isfinite(graph_prices[graph_prefix])).sum()),
                "insufficient_h1_warmup":bool(raw.timestamp.min()>warmup)}
            continue
        if not available[dev].all():
            # Never inspect future data to silently shrink the trained universe.
            missing = daily.loc[dev & ~available, "date"].dt.strftime("%Y-%m-%d").tolist()
            raise ValueError(f"Frozen eligible ticker {ticker}: later missing regular open/close {missing[:8]}; no fill or future-based exclusion")
        daily["open_at"] = clock.open_at.to_numpy()
        daily["close_at"] = clock.close_at.to_numpy()
        daily["split_event"] = daily.get("stock_splits",pd.Series(0,index=daily.index)).fillna(0).ne(0)
        if ticker in mapped["actions"] and config.price_source == "minute_strict":
            actions = pd.read_parquet(mapped["actions"][ticker])
            events = pd.to_datetime(actions.loc[actions.action_type.eq("split"), "effective_date"], utc=True).dt.normalize()
            daily["split_event"] = daily.date.isin(events)
            daily["label_price_unknown"] = daily.split_event
        # No dividend/split factors guessed from current adjusted-close snapshots.
        # The common study is explicitly price-only/unqualified. Split-crossing
        # supervised targets are masked below; trading across an unqualified
        # material split is refused rather than reporting artificial alpha.
        if config.price_source == "minute_strict" and daily.loc[dev, "split_event"].any():
            for j in np.flatnonzero(daily.split_event.to_numpy() & dev):
                ratio = daily.open.iloc[j] / daily.close.iloc[j-1]
                if abs(np.log(ratio)) > .4:
                    raise ValueError(f"{ticker}: material split discontinuity requires qualified price adjustment before financial trading")
        if config.price_source == "historical_daily":
            daily["adj_open_target"] = daily.open * daily.adj_close / daily.close
        else:
            daily["adj_close"] = daily.close
            daily["adj_open_target"] = daily.open
        previous_close = daily.close.shift(1)
        daily["open_gap"] = (daily.open/previous_close-1).where(~daily.split_event)
        parts.append(daily)
        hourly[ticker] = raw.loc[raw.timestamp.ge(warmup)].copy()
        print(f"Prices {ticker}: accepted", flush=True)
    if len(parts) < 2:
        raise ValueError("Fewer than two tickers satisfy frozen TRAIN eligibility")
    metadata = pd.read_parquet(Path(root) / config.daily_metadata, columns=["date", "ticker", "sector", "industry"])
    metadata["date"] = pd.to_datetime(metadata.date, utc=True)
    metadata = metadata.loc[metadata.date.lt(utc(config.start))].sort_values("date").groupby("ticker").tail(1).set_index("ticker")
    combined = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    combined["sector"] = combined.ticker.map(metadata.sector).fillna("unknown")
    combined["industry"] = combined.ticker.map(metadata.industry).fillna("unknown")
    return combined, hourly, rejected, warmup
