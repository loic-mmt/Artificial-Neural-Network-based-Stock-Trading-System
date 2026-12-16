"""Causal, bounded sidecars for the one-year hourly pilot; no LSE/network calls.

Cross-section uses a vectorized adapter parity-tested against PFE's snapshot API.
Other numerical blocks call PFE directly. Source publication remains unqualified.
"""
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
import importlib.metadata
import json
import os
from pathlib import Path
import time

from scripts.pfe.ohlcv.download_us_hourly_pfe import ROOT, PFE_REVISION, initialize, atomic_json
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import (
    sha256, digest, atomic_parquet, profile, aggregate_profiles, take_window,
)

RAW = ROOT / "data/external/lse/us-hourly-20261014"
BASE = ROOT / "data/derived/pfe-us-hourly/one-year-20251014-20261014-causal-v1"
OPTIONS = ROOT / "data/derived/pfe-us-options/one-year-20251014-20261014-price-volume-v1"
EXTERNAL = ROOT / "data/external/pfe-context/one-year-20251014-20261014-v1"
OUTPUT = ROOT / "data/derived/pfe-us-hourly/additional-20251014-20261014-v1"
START, END = "2025-10-14T00:00:00Z", "2026-10-14T00:00:00Z"
TRANSFORM = ("returns.log", "returns.log_w20", "candles.range_relative",
             "volatility.atr_relative_w20", "volume.relative_w20",
             "volume.amihud_proxy", "trend.efficiency_w20", "volume.vwap_distance_w20")
CROSS = ("returns.open_close", "returns.log", "returns.log_w20",
         "candles.range_relative", "volatility.atr_relative_w20", "volume.relative_w20")
OPTION_TRANSFORM = ("options.hour_volume.volume_imbalance", "options.hour_volume.total_volume",
                    "options.hour_all.intrabar_return_volume_weighted",
                    "options.hour_all.range_relative_volume_weighted",
                    "options.hour_all.dte_volume_weighted",
                    "options.hour_all.moneyness_volume_weighted")
REFS = ("SPY", "QQQ", "XLB", "VOX", "XLE", "XLF", "XLI", "XLK", "XLP", "VNQ", "XLU", "XLV", "XLY")


def stamped(frame, ticker):
    import pandas as pd
    out = frame.copy()
    out.insert(0, "structural_bar_close", frame.index + pd.Timedelta("1h"))
    out.insert(0, "ticker", ticker)
    out.insert(0, "timestamp", frame.index)
    return out


def read_verified(directory, receipt, label="features", columns=None):
    import pandas as pd
    item = receipt[label]
    path = directory / item["path"]
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Changed registered artifact: {path}")
    return pd.read_parquet(path, columns=columns)


def cross_snapshot(frame, anchor_columns=None):
    """Same-time/same-window cohorts; no stale observations or zero imputation.

    This is the vectorized six-statistic PFE snapshot formula, not repeated
    build_feature_panel/as-of scans over 3M canonical observations.
    """
    import numpy as np
    import pandas as pd
    if frame.duplicated(["timestamp", "ticker"]).any():
        raise ValueError("Duplicate cross-section identities")
    out = frame[["timestamp", "ticker"]].copy()
    for metric in CROSS:
        values = frame[metric].where(np.isfinite(frame[metric]))
        keys = [frame.timestamp]
        if anchor_columns and metric in anchor_columns:
            anchor = frame[anchor_columns[metric]]
            values = values.where(anchor.notna())
            keys.append(anchor)
        group = values.groupby(keys, dropna=True, sort=False)
        count = group.transform("count").where(values.notna(), 0).fillna(0)
        usable = count.ge(2) & values.notna()
        mean, std = group.transform("mean"), group.transform("std", ddof=0)
        prefix = f"cross_section.{metric}.universe."
        for name, result in {
            "rank_pct": group.rank(method="average", pct=True),
            "zscore": (values - mean) / std.where(std > 0),
            "demeaned": values - mean, "mean": mean, "std": std,
        }.items():
            out[prefix + name] = result.where(usable)
        out[prefix + "count"] = count.astype(float)
        out[f"cross_section.mask.{metric}"] = usable.astype(float)
    return out


def targeted(frame, *, options=False):
    from pfe import transform_features
    columns = OPTION_TRANSFORM if options else TRANSFORM
    pairs = ((columns[0], columns[2]), (columns[1], columns[4])) if options else (
        ("returns.log", "volume.relative_w20"),
        ("returns.log_w20", "volatility.atr_relative_w20"))
    result = transform_features(frame.loc[:, list(columns)], lags=(1, 5), windows=(20,),
                                operations=("lag", "diff", "zscore"), interactions=pairs)
    return result.rename(columns=lambda name: "transform." + name)


def calendar_features(decisions, schedule):
    import pandas as pd
    from pfe import compute_calendar_features, compute_political_features
    calendar = compute_calendar_features(decisions, schedule=schedule)
    calendar = calendar[[c for c in calendar if "session" in c or ".mask." in c]]
    calendar = calendar.rename(columns=lambda c: c.replace("calendar.", "calendar_xnys.", 1))
    # Deterministic date-only election rules are identical within each NY date.
    local = decisions.tz_convert("America/New_York").normalize()
    unique = local.unique().sort_values().tz_convert("UTC")
    political = compute_political_features(unique)
    political = political[[c for c in political if not any(x in c for x in (
        ".president.", ".house.", ".senate.", ".mask.", "unified_government", "divided_government"))]]
    political = political.reindex(local.tz_convert("UTC"))
    political.index = decisions
    return pd.concat([calendar, political], axis=1).astype(float)


def canonical_daily(frame, instrument, column, schedule, source_id, asset_class="benchmark"):
    """Explicit exploratory timing proxy, never certified PIT daily observations.

    Observed_at is reconstructed XNYS close; available_at is next NY midnight.
    Actual provider daily-close convention and historical delivery are unknown.
    """
    import pandas as pd
    days = pd.to_datetime(frame.date, utc=True).dt.strftime("%Y-%m-%d")
    chosen = days.between("2025-04-01", "2026-10-13") & days.isin(schedule.index)
    rows, dates = frame.loc[chosen].reset_index(drop=True), days.loc[chosen].reset_index(drop=True)
    out = pd.DataFrame({"observation_date": dates, "value": rows[column]})
    out["observed_at"] = pd.to_datetime(dates.map(schedule.close_at), utc=True)
    out["available_at"] = (pd.DatetimeIndex(dates).tz_localize("America/New_York")
                            + pd.DateOffset(days=1)).tz_convert("UTC")
    out["published_at"] = pd.NaT
    for name, value in dict(entity_id=instrument, instrument_id=instrument, symbol=instrument,
        asset_class=asset_class, metric="close", unit="USD/share", currency="USD",
        source_id=source_id, revision_id="snapshot-20261015", schema_version="1",
        calendar="XNYS_reconstructed_daily_proxy", frequency="daily", price_adjustment="unknown",
        point_in_time=False, availability_basis="reconstructed").items():
        out[name] = value
    if out.observation_date.duplicated().any():
        raise ValueError("Duplicate daily economic periods")
    return out


def market_features(decisions, references, target):
    from pfe import compute_reference_features
    names = tuple(f"reference[{ref}].{metric}_w{window}" for ref in REFS
                  for window in (20, 60) for metric in ("relative_strength", "beta", "corr", "sample_count"))
    ages = tuple(f"reference[{ref}].age_seconds" for ref in REFS)
    result = compute_reference_features(decisions, references=references, target=target,
        reference_ids=REFS, windows=(20, 60), names=names + ages, max_age="4D")
    # Per-metric finite masks are redundant; NaNs and sample_count remain visible.
    return result.loc[:, list(names + ages)].rename(columns=lambda c: "market." + c).astype(float)


def external_features(decisions, external, schedule):
    import numpy as np
    import pandas as pd
    from pfe import compute_fred_features, compute_reference_features
    parts, provenance = [], {}
    report = external / "report.json"
    if not report.exists():
        return pd.DataFrame(index=decisions), {"status": "not_collected"}
    records = json.loads(report.read_text())["sources"]
    for source, receipt in records.items():
        provenance[source] = {k: v for k, v in receipt.items() if k in ("status", "reason", "sha256")}
        if receipt["status"] != "ready":
            continue
        observations = read_verified(external, {"features": receipt})
        if source == "CBOE_VIX":
            # Keep original receipt observations intact. Reconstructed availability
            # is deliberately separate and conservative (next NY midnight).
            dates = observations.observation_date
            valid = dates.isin(schedule.index) & dates.between("2025-04-01", "2026-10-13")
            adapted = observations.loc[valid].copy().reset_index(drop=True)
            dates = adapted.observation_date
            adapted["observed_at"] = pd.to_datetime(dates.map(schedule.close_at), utc=True)
            adapted["available_at"] = (pd.DatetimeIndex(dates).tz_localize("America/New_York")
                                        + pd.DateOffset(days=1)).tz_convert("UTC")
            adapted["availability_basis"] = "reconstructed"
            for name, value in dict(instrument_id="VIX", symbol="VIX", asset_class="volatility",
                currency=None, calendar="XNYS_reconstructed_daily_proxy", frequency="daily",
                price_adjustment="unknown").items():
                adapted[name] = value
            names = tuple("reference[VIX]." + n for n in ("level", "return", "zscore_w20", "age_seconds"))
            computed = compute_reference_features(decisions, references=adapted, windows=(20,),
                                                   names=names, max_age="4D")
            parts.append(computed[list(names)].rename(columns=lambda c: "context." + c))
        else:
            names = tuple(f"macro.{source}.{n}" for n in (
                "level", "change", "pct_change", "zscore_w12", "age_seconds", "observation_age_seconds", "is_revision"))
            age_limit = "7D" if source in ("DFF", "DGS2", "DGS10") else "65D"
            parts.append(compute_fred_features(decisions, observations=observations, names=names,
                                              windows=(12,), max_age=age_limit)[list(names)])
    result = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=decisions)
    result["context.mask.point_in_time"] = 0.0
    return result.replace([np.inf, -np.inf], np.nan).astype(float), provenance


def write_block(output, stage, ticker, features, recipe_hash, inputs):
    features = features.astype(float)
    block = output / stage
    feature_path, profile_path = block / "features" / f"{ticker}.parquet", block / "profiles" / f"{ticker}.parquet"
    atomic_parquet(stamped(features, ticker), feature_path)
    atomic_parquet(profile(features), profile_path)
    receipt = dict(ticker=ticker, recipe_sha256=recipe_hash, inputs=inputs,
                   rows=len(features), columns=features.columns.tolist(),
                   missing_cells=int(features.isna().sum().sum()))
    for label, path in (("features", feature_path), ("profile", profile_path)):
        receipt[label] = dict(path=path.relative_to(block).as_posix(), sha256=sha256(path), bytes=path.stat().st_size)
    atomic_json(block / "receipts" / f"{ticker}.json", receipt)
    return receipt


def existing(output, stage, ticker, recipe_hash, inputs):
    path = output / stage / "receipts" / f"{ticker}.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved["recipe_sha256"] != recipe_hash or saved["inputs"] != inputs:
        raise ValueError(f"Changed {stage} recipe/inputs for {ticker}; use a new destination")
    for label in ("features", "profile"):
        if sha256(output / stage / saved[label]["path"]) != saved[label]["sha256"]:
            raise ValueError(f"Changed {stage} registered artifact for {ticker}")
    return saved


def summarize(output, stage, receipts, expected):
    import pandas as pd
    block = output / stage
    if not receipts:
        return
    inventory = aggregate_profiles(block, receipts)
    atomic_parquet(inventory, block / "feature_inventory.parquet")
    columns = receipts[0]["columns"]
    if any(r["columns"] != columns for r in receipts):
        raise ValueError("Inconsistent additional feature catalogs")
    masks = [c for c in columns if ".mask." in c]
    report = dict(stage=stage, status="complete" if len(receipts) == expected else "partial",
        completed_tickers=len(receipts), expected_tickers=expected, rows=sum(r["rows"] for r in receipts),
        columns=len(columns), candidates=len(columns) - len(masks), presence_masks=len(masks),
        columns_by_family=pd.Series(columns).str.split(".").str[0].value_counts().to_dict(),
        feature_parquet_bytes=sum(r["features"]["bytes"] for r in receipts),
        dense_float64_bytes=sum(r["rows"] for r in receipts) * len(columns) * 8,
        all_missing=int(inventory.all_missing.sum()), constant_observed=int(inventory.constant_observed.sum()),
        point_in_time_qualified=False, selection="none; full-year exploratory inventory only")
    atomic_json(block / "report.json", report)
    atomic_json(block / "catalog.json", dict(columns=columns))
    return report


def local_stage(args, recipe_hash, items):
    import pandas as pd
    from pfe import exchange_schedule, compute_selected_features, compute_linear_features, feature_backend
    output = args.output_dir
    inputs = dict(raw_report=sha256(args.raw_dir / "report.json"), base_recipe=sha256(args.base_dir / "recipe.json"),
                  daily=sha256(ROOT / "data/processed/mt5_stocks_us_daily_clean.parquet"),
                  market=sha256(ROOT / "data/processed/us_market_context_daily.parquet"))
    completed = [existing(output, "local", item["ticker"], recipe_hash, inputs) for item in items]
    if all(completed):
        return summarize(output, "local", completed, len(items))
    selected = tuple(dict.fromkeys(CROSS + TRANSFORM))
    catalog = json.loads((args.base_dir / "catalog.json").read_text())["columns"]
    if set(selected) - set(catalog):
        raise ValueError(f"Unknown selected PFE features: {set(selected) - set(catalog)}")
    panels, targets = [], {}
    for item in items:
        ticker = item["ticker"]
        receipt = json.loads((args.base_dir / "receipts" / f"{ticker}.json").read_text())
        frame = read_verified(args.base_dir, receipt, columns=["timestamp", "ticker", *CROSS])
        raw = args.raw_dir / item["path"]
        if sha256(raw) != item["sha256"]:
            raise ValueError("Changed OHLCV input")
        dates = pd.read_parquet(raw, columns=["timestamp"]).timestamp
        clocks = pd.DataFrame({"timestamp": dates, "anchor1": dates.shift(1),
                               "anchor19": dates.shift(19), "anchor20": dates.shift(20)})
        frame = frame.merge(clocks, on="timestamp", how="left", validate="one_to_one")
        panels.append(frame)
        targets[ticker] = pd.DatetimeIndex(frame.timestamp)
    print("Additional: cross-section, exact snapshot/window cohorts", flush=True)
    cross = cross_snapshot(pd.concat(panels, ignore_index=True), {
        "returns.log": "anchor1", "returns.log_w20": "anchor20",
        "volatility.atr_relative_w20": "anchor20", "volume.relative_w20": "anchor19"})
    cross = {ticker: frame.drop(columns="ticker").set_index("timestamp") for ticker, frame in cross.groupby("ticker")}
    del panels
    decisions = pd.DatetimeIndex(sorted(set().union(*(set(index + pd.Timedelta("1h")) for index in targets.values()))))
    schedule = exchange_schedule("2025-01-01", "2026-12-31", "XNYS")
    calendar = calendar_features(decisions, schedule)
    daily = pd.read_parquet(ROOT / "data/processed/mt5_stocks_us_daily_clean.parquet", columns=["date", "ticker", "close"])
    daily = {ticker: frame for ticker, frame in daily.groupby("ticker")}
    context = pd.read_parquet(ROOT / "data/processed/us_market_context_daily.parquet")
    references = pd.concat([canonical_daily(context, ref, ref.lower() + "_close", schedule,
        "local_daily_context", "benchmark" if ref in ("SPY", "QQQ") else "sector_etf") for ref in REFS], ignore_index=True)
    receipts = []
    for i, (item, saved) in enumerate(zip(items, completed)):
        ticker = item["ticker"]
        if saved:
            receipts.append(saved)
            continue
        bars = pd.read_parquet(args.raw_dir / item["path"]).set_index("timestamp")[["open", "high", "low", "close", "volume"]]
        work, _, _ = take_window(bars, pd.Timestamp(START), pd.Timestamp(END), 1000)
        index = targets[ticker]
        with feature_backend("cpp"):
            predictors = compute_selected_features(work, selected, source_frequency="1h", gap_policy="allow")
            transformed = targeted(predictors).reindex(index)
            linear = []
            for model in ("ols", "ridge"):
                frame = compute_linear_features(work, horizons=(5,), train_window=250, min_train_size=250,
                    refit_every=20, model=model, alpha=1.0, standardize=True, source_frequency="1h", gap_policy="allow")
                linear.append(frame.rename(columns=lambda c: c.replace("linear.", f"linear.{model}.", 1)).reindex(index))
        now = index + pd.Timedelta("1h")
        market = market_features(now, references, canonical_daily(daily[ticker], ticker, "close", schedule, "local_mt5", "equity"))
        market.index = index
        dates = calendar.reindex(now).set_axis(index)
        features = pd.concat([cross[ticker].reindex(index), dates, *linear, transformed, market], axis=1)
        receipts.append(write_block(output, "local", ticker, features, recipe_hash, inputs))
        print(f"Additional local [{i + 1}/{len(items)}] {ticker}: {len(features)} x {len(features.columns)}", flush=True)
    return summarize(output, "local", receipts, len(items))


def context_stage(args, recipe_hash, items):
    import pandas as pd
    from pfe import exchange_schedule
    source_report = args.context_dir / "report.json"
    if not source_report.exists():
        return {"status": "not_collected"}
    inputs = dict(source_report=sha256(source_report), raw_report=sha256(args.raw_dir / "report.json"))
    saved = existing(args.output_dir, "context", "GLOBAL", recipe_hash, inputs)
    if saved:
        return summarize(args.output_dir, "context", [saved], 1)
    clocks = set()
    for item in items:
        dates = pd.read_parquet(args.raw_dir / item["path"], columns=["timestamp"]).timestamp
        clocks.update(dates.loc[dates.ge(START) & dates.lt(END)] + pd.Timedelta("1h"))
    decisions = pd.DatetimeIndex(sorted(clocks))
    schedule = exchange_schedule("2025-01-01", "2026-12-31", "XNYS")
    features, provenance = external_features(decisions, args.context_dir, schedule)
    features.index = features.index - pd.Timedelta("1h")
    receipt = write_block(args.output_dir, "context", "GLOBAL", features, recipe_hash, inputs)
    atomic_json(args.output_dir / "context" / "source_status.json", provenance)
    return summarize(args.output_dir, "context", [receipt], 1)


def options_stage(args, recipe_hash):
    import pandas as pd
    from pfe import feature_backend
    files = sorted((args.options_dir / "receipts").glob("*.json"))
    receipts = []
    for path in files:
        source = json.loads(path.read_text())
        ticker = source["ticker"]
        inputs = dict(receipt_sha256=sha256(path), source_sha256=source["features"]["sha256"])
        saved = existing(args.output_dir, "options", ticker, recipe_hash, inputs)
        if saved:
            receipts.append(saved)
            continue
        frame = read_verified(args.options_dir, source, columns=["timestamp", "options.mask.observed_hour", *OPTION_TRANSFORM])
        frame = frame.set_index("timestamp")
        observed = frame.loc[frame["options.mask.observed_hour"].eq(1)]
        with feature_backend("cpp"):
            features = targeted(observed, options=True)
        features["transform.options.previous_observation_age_hours"] = observed.index.to_series().diff().dt.total_seconds() / 3600
        features["transform.options.window20_span_hours"] = (observed.index.to_series() - observed.index.to_series().shift(19)).dt.total_seconds() / 3600
        features = features.reindex(frame.index)
        receipts.append(write_block(args.output_dir, "options", ticker, features, recipe_hash, inputs))
        print(f"Additional options: {ticker}: {len(features)} x {len(features.columns)}", flush=True)
    expected = len(json.loads((args.options_dir / "recipe.json").read_text())["inputs"])
    return summarize(args.output_dir, "options", receipts, expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "local", "context", "options"), default="all")
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--options-dir", type=Path, default=OPTIONS)
    parser.add_argument("--context-dir", type=Path, default=EXTERNAL)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--pfe-source", type=Path, default=ROOT / ".cache/PFE")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--watch-options", action="store_true")
    args = parser.parse_args(argv)
    if args.watch_options and args.stage != "options":
        parser.error("--watch-options requires --stage options")
    initialize(args.pfe_source)
    recipe = dict(version=1, pfe_revision=PFE_REVISION, script_sha256=sealed_sha256(__file__),
        start=START, end_exclusive=END, backend="cpp", warmup=1000,
        paths={k: str(getattr(args, k).resolve()) for k in ("raw_dir", "base_dir", "options_dir", "context_dir")},
        transforms=list(TRANSFORM), option_transforms=list(OPTION_TRANSFORM), cross=list(CROSS),
        references=list(REFS), sector_groups="disabled: no reliable historical classifications",
        packages={name: importlib.metadata.version(name) for name in (
            "numpy", "pandas", "pyarrow", "exchange-calendars", "tzdata")})
    path = args.output_dir / "recipe.json"
    if path.exists():
        if not args.resume or json.loads(path.read_text()) != recipe:
            raise ValueError("Additional recipe mismatch or --resume absent; use a new destination")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Refuse unregistered additional destination")
    else:
        atomic_json(path, recipe)
    recipe_hash = digest(recipe)
    # One writer per destination; stale crash locks need explicit inspection.
    lock = args.output_dir / ".writer.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        source = json.loads((args.raw_dir / "report.json").read_text())
        items = [item for item in source["results"] if item["status"] == "downloaded"]
        results = {}
        if args.stage in ("all", "local"):
            results["local"] = local_stage(args, recipe_hash, items)
        if args.stage in ("all", "context"):
            results["context"] = context_stage(args, recipe_hash, items)
        if args.stage in ("all", "options"):
            while True:
                results["options"] = options_stage(args, recipe_hash)
                if not args.watch_options or (results["options"] or {}).get("status") == "complete":
                    break
                if (args.output_dir / "STOP_OPTIONS_TRANSFORMS").exists():
                    break
                atomic_json(args.output_dir / "options" / "watcher.json", dict(pid=os.getpid(),
                    checked_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                    status="waiting_for_registered_options_receipts"))
                time.sleep(30)
        print(json.dumps(results, indent=2), flush=True)
        return results
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
