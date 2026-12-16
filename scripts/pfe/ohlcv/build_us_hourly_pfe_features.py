"""Bounded OHLCV-only PFE feature census; no training, labels or selection.

Run in the isolated PFE runtime. Per-ticker outputs and receipts are atomic;
resume verifies inputs, recipe, feature files and exploratory profiles.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

from scripts.pfe.ohlcv.download_us_hourly_pfe import PFE_REVISION, ROOT, atomic_json, initialize

GROUPS = ("price", "returns", "candles", "statistics", "volatility", "trend",
          "volume", "levels", "sequences", "technical", "patterns", "complexity",
          "structure", "calendar")
PACKAGES = ("numpy", "pandas", "pyarrow", "TA-Lib", "scipy", "PyWavelets", "numba", "tzdata")
WORKER = {}


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def bounds(end):
    import pandas as pd
    end = pd.Timestamp(end)
    if end.tz is None:
        raise ValueError("The collection end must be timezone-aware.")
    end = end.tz_convert("UTC")
    return end - pd.DateOffset(years=1), end


def take_window(frame, start, end, warmup):
    """Only target bars plus a bounded, strictly earlier initialization prefix."""
    if warmup < 0:
        raise ValueError("Warmup cannot be negative.")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Bars must be sorted and unique.")
    prefix = frame.loc[frame.index < start].tail(warmup)
    target = frame.loc[(frame.index >= start) & (frame.index < end)]
    import pandas as pd
    return pd.concat([prefix, target]), len(prefix), len(target)


def compute(frame, backend):
    import numpy as np
    import pandas as pd
    from pfe import compute_features, feature_backend
    with feature_backend(backend):
        result = compute_features(frame, windows=(5, 20, 60), groups=GROUPS,
                                  source_frequency="1h", gap_policy="allow")
    # PFE daily.shift() maps previous-session pivots to ALL rows of a local
    # date only once that date appears in its regular-session aggregation.
    # Before the first observed regular bar, full-batch results can therefore
    # depend on whether a later regular bar exists. Conservatively withhold
    # these columns until that first regular observation, using only the past.
    local = frame.index.tz_convert("America/New_York")
    seconds = local.hour * 3600 + local.minute * 60 + local.second
    regular = (seconds >= 9.5 * 3600) & (seconds + 3600 <= 16 * 3600) & (local.dayofweek < 5)
    ready = pd.Series(regular, index=frame.index).groupby(local.normalize()).cummax()
    affected = result.columns.str.startswith(("session.previous_", "session.classic_",
                    "session.woodie_", "session.fibonacci_", "session.camarilla_"))
    result.loc[~ready, affected] = np.nan
    # Explicit documented alias, not a data-driven feature selection.
    return result.drop(columns=["returns.open_gap"]).astype("float64")


def profile(features):
    import numpy as np
    import pandas as pd
    values = features.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Infinite feature value escaped PFE normalization.")
    count = features.count()
    mean = features.mean()
    return pd.DataFrame({"name": features.columns,
                         "count": count.to_numpy(),
                         "mean": mean.to_numpy(),
                         "m2": features.var(ddof=0).to_numpy() * count.to_numpy(),
                         "min": features.min().to_numpy(),
                         "max": features.max().to_numpy(),
                         "zero_count": features.eq(0).sum().to_numpy()})


def atomic_parquet(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-", suffix=".parquet")
    os.close(descriptor)
    try:
        frame.to_parquet(temporary, engine="pyarrow", index=False, compression="zstd",
                         compression_level=3, row_group_size=8192)
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        Path(temporary).unlink(missing_ok=True)


def start_worker(source, config):
    initialize(source)
    WORKER.update(config)


def build_ticker(item):
    import pandas as pd
    from pfe import feature_catalog
    started = time.perf_counter()
    config = WORKER
    source = Path(config["input"]) / item["path"]
    if sha256(source) != item["sha256"]:
        raise ValueError(f"Source checksum changed: {item['ticker']}")
    frame = pd.read_parquet(source)
    if set(frame.ticker) != {item["ticker"]} or len(frame) != item["rows"]:
        raise ValueError("Source ticker/count mismatch.")
    frame = frame.set_index("timestamp")[["open", "high", "low", "close", "volume"]]
    start, end = pd.Timestamp(config["start"]), pd.Timestamp(config["end_exclusive"])
    work, prefix_count, target_count = take_window(frame, start, end, config["warmup"])
    if not target_count:
        raise ValueError(f"No target-year bars: {item['ticker']}")
    features = compute(work, config["backend"])
    features = features.loc[(features.index >= start) & (features.index < end)]
    columns = features.columns.tolist()
    description = feature_catalog(features)
    destination = Path(config["output"])
    catalog = {"columns": columns, "pfe_catalog": description.to_dict(orient="records")}
    # Identical catalogs are checked before the final census is published.
    catalog_hash = digest(catalog)
    catalog_path = destination / "catalogs" / (catalog_hash + ".json")
    if not catalog_path.exists():
        atomic_json(catalog_path, catalog)
    stats = profile(features)
    output = features.copy()
    output.insert(0, "structural_bar_close", features.index + pd.Timedelta(hours=1))
    output.insert(0, "ticker", item["ticker"])
    output.insert(0, "timestamp", features.index)
    # Explicit cell missingness is preserved by Arrow nulls, not zero imputation.
    feature_path = destination / "features" / (item["ticker"] + ".parquet")
    profile_path = destination / "profiles" / (item["ticker"] + ".parquet")
    atomic_parquet(output, feature_path)
    atomic_parquet(stats, profile_path)
    receipt = {"ticker": item["ticker"], "recipe_sha256": config["recipe_sha256"],
               "source_sha256": item["sha256"], "source_rows": item["rows"],
               "rows": len(features), "columns": len(columns), "warmup_rows": prefix_count,
               "initialization_start": work.index[0].isoformat(),
               "first_bar_open": features.index[0].isoformat(),
               "last_bar_open": features.index[-1].isoformat(),
               "gap_rows": int((features.index.to_series().diff() > pd.Timedelta(hours=1)).sum()),
               "missing_cells": int(features.isna().sum().sum()),
               "dense_feature_bytes": features.size * 8,
               "catalog_sha256": catalog_hash, "seconds": time.perf_counter() - started}
    for label, path in (("features", feature_path), ("profile", profile_path)):
        receipt[label] = {"path": str(path.relative_to(destination)).replace("\\", "/"),
                          "sha256": sha256(path), "bytes": path.stat().st_size}
    atomic_json(destination / "receipts" / (item["ticker"] + ".json"), receipt)
    return receipt


def verify_receipt(destination, receipt, recipe_hash, item):
    if (receipt["recipe_sha256"] != recipe_hash
            or receipt["source_sha256"] != item["sha256"]
            or receipt["ticker"] != item["ticker"]):
        raise ValueError("Resume receipt does not match recipe/input.")
    for label in ("features", "profile"):
        path = Path(destination) / receipt[label]["path"]
        if not path.is_file() or sha256(path) != receipt[label]["sha256"]:
            raise ValueError(f"Resume artifact missing/changed: {path}")
    catalog_path = Path(destination) / "catalogs" / (receipt["catalog_sha256"] + ".json")
    if digest(json.loads(catalog_path.read_text(encoding="utf-8"))) != receipt["catalog_sha256"]:
        raise ValueError("Resume catalog changed.")
    return receipt


def aggregate_profiles(destination, receipts):
    """Merge per-ticker moments without loading the wide panel in RAM."""
    import numpy as np
    import pandas as pd
    first = pd.read_parquet(Path(destination) / receipts[0]["profile"]["path"]).set_index("name")
    result = first.copy()
    result["tickers_observed"] = (first["count"] > 0).astype(int)
    result["tickers_constant"] = ((first["count"] > 0) & (first["min"] == first["max"])).astype(int)
    for receipt in receipts[1:]:
        other = pd.read_parquet(Path(destination) / receipt["profile"]["path"]).set_index("name")
        if not result.index.equals(other.index):
            raise ValueError("Per-ticker feature schema differs.")
        n, m = result["count"], other["count"]
        total = n + m
        delta = other["mean"].fillna(0) - result["mean"].fillna(0)
        result["m2"] = (result["m2"].fillna(0) + other["m2"].fillna(0)
                        + delta**2 * n * m / total.replace(0, np.nan))
        result["mean"] = ((result["mean"].fillna(0) * n + other["mean"].fillna(0) * m)
                          / total.replace(0, np.nan))
        result["count"] = total
        result["min"] = np.fmin(result["min"], other["min"])
        result["max"] = np.fmax(result["max"], other["max"])
        result["zero_count"] += other["zero_count"]
        result["tickers_observed"] += (m > 0).astype(int)
        result["tickers_constant"] += ((m > 0) & (other["min"] == other["max"])).astype(int)
    rows = sum(r["rows"] for r in receipts)
    result["missing_fraction"] = 1 - result["count"] / rows
    result["std"] = np.sqrt(result["m2"] / (result["count"] - 1).where(result["count"] > 1))
    result["family"] = result.index.str.split(".").str[0]
    result["is_presence_mask"] = result.index.str.contains(r"\.mask\.")
    result["all_missing"] = result["count"] == 0
    result["constant_observed"] = (result["count"] > 0) & (result["min"] == result["max"])
    result["scope"] = "exploratory_full_year_not_train_selection"
    return result.reset_index()


def summarize(destination, recipe, receipts):
    import pandas as pd
    receipts = sorted(receipts, key=lambda row: row["ticker"])
    if len({r["catalog_sha256"] for r in receipts}) != 1:
        raise ValueError("Feature catalog differs between tickers.")
    stats = aggregate_profiles(destination, receipts)
    atomic_parquet(stats, destination / "feature_inventory.parquet")
    stats.to_csv(destination / "feature_inventory.csv", index=False)
    columns, rows = receipts[0]["columns"], sum(r["rows"] for r in receipts)
    size = sum(r["features"]["bytes"] for r in receipts)
    full_rows = sum(r["source_rows"] for r in receipts)
    dense = rows * columns * 8
    estimate = sum(r["features"]["bytes"] * r["source_rows"] / r["rows"] for r in receipts)
    groups = stats.groupby("family").agg(columns=("name", "size"),
                all_missing=("all_missing", "sum"), constants=("constant_observed", "sum"))
    report = {"status": "complete", "recipe_sha256": digest(recipe),
              "start": recipe["start"], "end_exclusive": recipe["end_exclusive"],
              "tickers": len(receipts), "rows": rows, "columns": columns,
              "presence_masks": int(stats.is_presence_mask.sum()),
              "candidates_excluding_presence_masks": int((~stats.is_presence_mask).sum()),
              "feature_parquet_bytes": size, "dense_float64_bytes": dense,
              "dense_float32_bytes": dense // 2,
              "missing_fraction": float(stats.missing_fraction.mean()),
              "all_missing_columns": int(stats.all_missing.sum()),
              "constant_observed_columns": int(stats.constant_observed.sum()),
              "full_history_rows": full_rows,
              "full_history_estimated_parquet_bytes_pooled": size * full_rows / rows,
              "full_history_estimated_parquet_bytes_by_ticker": estimate,
              "full_history_dense_float64_bytes": full_rows * columns * 8,
              "full_history_dense_float32_bytes": full_rows * columns * 4,
              "one_year_covariance_float64_bytes": columns * columns * 8,
              "one_year_context60_materialized_float32_bytes": rows * 60 * columns * 4,
              "estimate_caveat": "observed rows only; compression/nonstationarity and missing history unqualified; not a RAM peak",
              "no_selection_or_labels": True,
              "groups": groups.reset_index().to_dict(orient="records"), "results": receipts}
    atomic_json(destination / "report.json", report)
    catalog = json.loads((destination / "catalogs" / (receipts[0]["catalog_sha256"] + ".json")).read_text())
    atomic_json(destination / "catalog.json", catalog)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/external/lse/us-hourly-20261014")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/derived/pfe-us-hourly/one-year-20251014-20261014-causal-v1")
    parser.add_argument("--pfe-source", type=Path, default=ROOT / ".cache/PFE")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--tickers", help="Optional comma-separated pilot subset; use a separate destination")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 4 or args.warmup < 0:
        parser.error("Use 1-4 workers and a nonnegative warmup.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    initialize(args.pfe_source)
    from pfe.features.backend import native
    source_report = json.loads((args.input_dir / "report.json").read_text(encoding="utf-8"))
    if source_report["failed_tickers"]:
        raise ValueError("Source collection has unresolved failures.")
    if source_report["recipe"]["pfe_revision"] != PFE_REVISION:
        raise ValueError("Source PFE revision mismatch.")
    items = [r for r in source_report["results"] if r["status"] == "downloaded"]
    if args.tickers:
        wanted = set(args.tickers.split(","))
        items = [r for r in items if r["ticker"] in wanted]
        if {r["ticker"] for r in items} != wanted:
            raise ValueError("Unknown/unavailable pilot ticker.")
    start, end = bounds(source_report["recipe"]["end_exclusive"])
    if args.backend == "cpp" and native is None:
        raise ValueError("PFE C++ is unavailable; build it or explicitly choose --backend python.")
    recipe = {"version": 2, "builder_sha256": sealed_sha256(__file__), "pfe_revision": PFE_REVISION,
              "backend": args.backend,
              "native_sha256": sha256(native.__file__) if args.backend == "cpp" else None,
              "python": platform.python_version(),
              "packages": {p: importlib.metadata.version(p) for p in PACKAGES},
              "start": start.isoformat(), "end_exclusive": end.isoformat(),
              "groups": list(GROUPS), "windows_observed_bars": [5, 20, 60],
              "frequency": "1h", "gap_policy": "allow", "warmup": args.warmup,
              "initialization": "bounded_prefix_not_full_history_state",
              "session_timezone": "America/New_York", "session_start": "09:30",
              "session_end": "16:00", "opening_range": "15min",
              "session_pivots_availability": "withheld_until_first_observed_regular_bar_of_local_date",
              "structural_bar_close": "bar_open_plus_1h_not_certified_historical_availability",
              "dtype": "float64", "compression": "zstd_level3", "row_group_size": 8192,
              "excluded_aliases": ["returns.open_gap"],
              "inputs": [{k: r[k] for k in ("ticker", "path", "sha256", "rows")} for r in items]}
    destination = args.output_dir.resolve()
    recipe_path = destination / "recipe.json"
    if recipe_path.exists():
        if not args.resume or json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Existing destination: --resume and identical recipe required.")
    else:
        if destination.exists() and any(destination.iterdir()):
            raise ValueError("New destination must be empty.")
        atomic_json(recipe_path, recipe)
    config = dict(recipe, recipe_sha256=digest(recipe), input=str(args.input_dir.resolve()),
                  output=str(destination))
    completed, pending = [], []
    for item in items:
        if sha256(args.input_dir / item["path"]) != item["sha256"]:
            raise ValueError(f"Source checksum mismatch: {item['ticker']}")
        receipt_path = destination / "receipts" / (item["ticker"] + ".json")
        if receipt_path.exists():
            completed.append(verify_receipt(destination, json.loads(receipt_path.read_text()),
                                             config["recipe_sha256"], item))
        else:
            pending.append(item)
    print(f"PFE {start.date()} -> {end.date()} exclusive: {len(items)} tickers; "
          f"{len(completed)} verified, {len(pending)} pending; {args.backend}", flush=True)
    atomic_json(destination / "progress.json", {"completed": len(completed), "total": len(items)})
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker,
                             initargs=(str(args.pfe_source.resolve()), config)) as pool:
        futures = {pool.submit(build_ticker, item): item["ticker"] for item in pending}
        try:
            for future in as_completed(futures):
                receipt = future.result()
                completed.append(receipt)
                atomic_json(destination / "progress.json", {"completed": len(completed), "total": len(items)})
                print(f"[{len(completed)}/{len(items)}] {receipt['ticker']} "
                      f"rows={receipt['rows']} cols={receipt['columns']} "
                      f"MiB={receipt['features']['bytes']/2**20:.2f} s={receipt['seconds']:.1f}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    report = summarize(destination, recipe, completed)
    print(f"Complete: rows={report['rows']} columns={report['columns']} "
          f"Parquet GiB={report['feature_parquet_bytes']/2**30:.3f}; "
          f"full-history estimate GiB={report['full_history_estimated_parquet_bytes_by_ticker']/2**30:.2f}", flush=True)
    return report


if __name__ == "__main__":
    main()
