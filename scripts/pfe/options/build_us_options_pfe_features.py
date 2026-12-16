"""H1 traded-option price/volume context, not a historical chain or greeks."""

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

import hashlib
import io
from pathlib import Path

from scripts.pfe.ohlcv.build_us_hourly_pfe_features import atomic_parquet, profile, sha256

PRICE_NAMES = ("returns.open_close", "candles.range_relative")
VOLUME_NAMES = ("call_volume", "put_volume", "total_volume", "put_call_volume_ratio", "volume_imbalance")
SUMMARY_NAMES = ("traded_contract_count", "close_mean", "close_volume_weighted",
                 "intrabar_return_volume_weighted", "range_relative_volume_weighted",
                 "positive_price_volume_coverage", "dte_volume_weighted", "moneyness_volume_weighted")
FEATURE_NAMES = tuple("options.hour_volume." + name for name in VOLUME_NAMES) + tuple(
    "options.hour_" + side + "." + name for side in ("all", "call", "put") for name in SUMMARY_NAMES
) + ("options.mask.observed_hour", "options.mask.point_in_time")


def normalize_archive(table, underlying, start, end):
    import numpy as np
    import pandas as pd
    required = {"ts", "underlying", "expiry", "opt_type", "strike", "osi", "open", "high", "low", "close", "volume"}
    if not required.issubset(table.columns):
        raise ValueError("Unexpected H1 option archive schema")
    frame = table.copy()
    frame["ts"] = pd.to_datetime(frame.ts, utc=True).dt.as_unit("ns")
    frame["expiry"] = pd.to_datetime(frame.expiry, utc=True).dt.as_unit("ns")
    if frame[["ts", "expiry", "osi"]].isna().any().any():
        raise ValueError("Missing option timestamp, expiry or identity")
    if not frame.underlying.eq(underlying).all():
        raise ValueError("Option archive contains a different underlying")
    if not frame.ts.ge(start).all() or not frame.ts.lt(end).all():
        raise ValueError("Archive lies outside the frozen year")
    if not frame.ts.eq(frame.ts.dt.floor("h")).all():
        raise ValueError("Archive is not actually H1-aligned")
    frame["ticker"] = frame.osi.str.removeprefix("O:")
    if frame.ticker.isna().any() or frame.duplicated(["ticker", "ts"]).any():
        raise ValueError("Missing or duplicate option contract-hour")
    frame["contract_type"] = frame.opt_type.map({"C": "call", "P": "put"})
    if frame.contract_type.isna().any():
        raise ValueError("Unknown option type")
    columns = ["open", "high", "low", "close", "volume", "strike"]
    frame[columns] = frame[columns].astype("float64")
    if not np.isfinite(frame[columns].to_numpy()).all() or (frame[columns] < 0).any().any() or (frame.strike <= 0).any():
        raise ValueError("Invalid option price, volume or strike")
    if (frame.high < frame[["open", "low", "close"]].max(axis=1)).any() or (frame.low > frame[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid option OHLC geometry")
    if (frame.expiry < frame.ts.dt.normalize()).any():
        raise ValueError("Archive contains trades after expiration date")
    if ((frame.expiry - frame.ts.dt.normalize()).dt.days > 7300).any():
        raise ValueError("Unexpected option maturity beyond configured PFE bound")
    if (frame.groupby("ticker")[["expiry", "contract_type", "strike"]].nunique() > 1).any().any():
        raise ValueError("Conflicting contract identity")
    return frame.sort_values(["ticker", "ts"], ignore_index=True)


def build_features(frame, market):
    """PFE intrabar transforms per contract; exact-hour cross-sectional summaries.

    The volume-only PFE snapshot engine is applied to traded H1 rows, not
    daily counters. Renamed outputs and exact-hour masking prevent confusion
    with chain features or as-of persistence between unrelated option hours.
    """
    import numpy as np
    import pandas as pd
    from pfe import compute_features, compute_option_features
    if not market.index.is_unique or not market.index.is_monotonic_increasing:
        raise ValueError("Market keys must be sorted and unique")
    if frame.empty:
        result = pd.DataFrame(np.nan, index=market.index, columns=FEATURE_NAMES)
        result["options.mask.observed_hour"] = 0.
        result["options.mask.point_in_time"] = 0.
        return result
    frame = frame.copy()
    positive = frame[["open", "high", "low", "close"]].gt(0).all(axis=1)
    frame["intrabar_return"] = np.nan
    frame["range_relative"] = np.nan
    for _, group in frame.loc[positive].groupby("ticker", sort=False):
        values = group.set_index("ts")[["open", "high", "low", "close", "volume"]]
        transformed = compute_features(values, names=PRICE_NAMES, source_frequency="1h", gap_policy="allow")
        frame.loc[group.index, "intrabar_return"] = transformed[PRICE_NAMES[0]].to_numpy()
        frame.loc[group.index, "range_relative"] = transformed[PRICE_NAMES[1]].to_numpy()
    chain = frame[["underlying", "ticker", "contract_type", "strike", "expiry", "volume"]].copy()
    chain["snapshot_at"] = frame.ts + pd.Timedelta(hours=1)
    chain["available_at"] = chain.snapshot_at
    chain["point_in_time"] = False
    underlying = frame.underlying.iloc[0]
    volume = compute_option_features(market, chain=chain, underlying=underlying,
            names=tuple("options.activity." + n for n in VOLUME_NAMES), source_frequency="1h",
            min_dte=0, max_dte=7300)
    volume.columns = ["options.hour_volume." + n for n in VOLUME_NAMES]
    observed = market.index.isin(frame.ts.unique())
    result = volume.copy()
    result.loc[~observed, :] = np.nan

    def weighted(group, field):
        weight = group.volume.where(group[field].notna(), 0.)
        denominator = weight.groupby(group.ts).sum()
        numerator = (group[field].fillna(0.) * weight).groupby(group.ts).sum()
        return numerator / denominator.where(denominator > 0)

    for side in ("all", "call", "put"):
        group = frame if side == "all" else frame.loc[frame.contract_type == side]
        prefix = "options.hour_" + side + "."
        count = group.groupby("ts").size().reindex(market.index).fillna(0)
        result[prefix + "traded_contract_count"] = count.where(observed)
        result[prefix + "close_mean"] = group.groupby("ts").close.mean().reindex(market.index)
        for field in ("close", "intrabar_return", "range_relative"):
            result[prefix + field + "_volume_weighted"] = weighted(group, field).reindex(market.index)
        total = group.volume.groupby(group.ts).sum()
        good = group.volume.where(group.intrabar_return.notna(), 0.).groupby(group.ts).sum()
        result[prefix + "positive_price_volume_coverage"] = (good / total.where(total > 0)).reindex(market.index)
        group = group.copy()
        group["dte"] = (group.expiry - group.ts.dt.normalize()).dt.days.astype(float)
        group["moneyness"] = group.strike / group.ts.map(market.close)
        for field in ("dte", "moneyness"):
            result[prefix + field + "_volume_weighted"] = weighted(group, field).reindex(market.index)
    result["options.mask.observed_hour"] = observed.astype(float)
    result["options.mask.point_in_time"] = 0.
    if np.isinf(result.to_numpy()).any():
        raise ValueError("Infinite options feature")
    result.attrs.update(source_frequency="1h", available_at="bar_open_plus_1h_assumption",
                        provenance="historical_delivery_unqualified", scope="hourly_traded_contracts_not_chain")
    return result.astype("float64")


def save_features(raw_bytes, raw_hash, ticker, underlying, market_path, market_hash, output, recipe_hash, start, end):
    import pandas as pd
    import pyarrow.parquet as pq
    import time
    started = time.perf_counter()
    if hashlib.sha256(raw_bytes).hexdigest() != raw_hash or sha256(market_path) != market_hash:
        raise ValueError("Option/market input checksum mismatch")
    frame = normalize_archive(pq.read_table(io.BytesIO(raw_bytes)).to_pandas(), underlying, start, end)
    market = pd.read_parquet(market_path)
    if not market.ticker.eq(ticker).all():
        raise ValueError("Market ticker differs")
    market = market.set_index("timestamp")
    market = market.loc[(market.index >= start) & (market.index < end)]
    features = build_features(frame, market)
    stats = profile(features)
    result = features.copy()
    result.insert(0, "structural_bar_close", features.index + pd.Timedelta(hours=1))
    result.insert(0, "ticker", ticker)
    result.insert(0, "timestamp", features.index)
    output = Path(output)
    feature_path, profile_path = output / "features" / (ticker + ".parquet"), output / "profiles" / (ticker + ".parquet")
    atomic_parquet(result, feature_path)
    atomic_parquet(stats, profile_path)
    return {"ticker": ticker, "underlying": underlying, "recipe_sha256": recipe_hash,
            "archive_sha256": raw_hash, "market_sha256": market_hash,
            "archive_rows": len(frame), "contracts": int(frame.ticker.nunique()),
            "rows": len(features), "columns": features.columns.tolist(),
            "observed_hours": int(features["options.mask.observed_hour"].sum()),
            "zero_price_rows": int(frame[["open", "high", "low", "close"]].eq(0).any(axis=1).sum()),
            "seconds": time.perf_counter() - started,
            "features": {"path": str(feature_path.relative_to(output)).replace("\\", "/"),
                         "sha256": sha256(feature_path), "bytes": feature_path.stat().st_size},
            "profile": {"path": str(profile_path.relative_to(output)).replace("\\", "/"),
                        "sha256": sha256(profile_path), "bytes": profile_path.stat().st_size}}
