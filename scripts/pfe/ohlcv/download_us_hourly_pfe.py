"""Collect native LSE hourly US candles through pinned PFE, without features.

Use the isolated Python 3.12+ runtime. Raw PFE pages are immutable and reusable;
no credentials or provider error bodies are written to outputs.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

PFE_REVISION = "c300737e35f9fe7e4d2b5449e803f87270f1f8cf"
ROOT = _REPO_ROOT


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
        # OneDrive/antivirus readers can briefly deny replacement on Windows.
        for attempt in range(10):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        Path(name).unlink(missing_ok=True)


def initialize(source):
    if sys.version_info < (3, 12):
        raise ValueError("Use the isolated PFE Python 3.12+ runtime, not the training venv.")
    source = Path(source).resolve()
    if not (source / "src/pfe/data/lse_transport.py").is_file():
        raise ValueError("Missing PFE checkout; clone loic-mmt/PFE at the documented revision.")
    git = Path(r"C:\Program Files\Git\cmd\git.exe")
    executable = str(git) if git.is_file() else "git"
    revision = subprocess.check_output(
        [executable, "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PFE_REVISION:
        raise ValueError("PFE revision differs from the frozen collection recipe.")
    if subprocess.check_output(
        [executable, "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip():
        raise ValueError("PFE tracked sources must be unchanged.")
    sys.path.insert(0, str(source / "src"))


def window_bounds(start, end, days):
    import pandas as pd
    while start < end:
        stop = min(start + pd.Timedelta(days=days), end)
        yield start, stop
        start = stop


def bind_symbols(tickers, catalogue):
    stocks = {row["symbol"]: row for row in catalogue if row.get("dataset") == "stocks"}
    result = []
    for ticker in tickers:
        # Only punctuation aliases already listed as US stocks are considered.
        aliases = [ticker, ticker.replace("-", ".")]
        matches = [symbol for symbol in dict.fromkeys(aliases) if symbol in stocks]
        symbol = ticker if ticker in matches else matches[0] if len(matches) == 1 else None
        row = stocks.get(symbol, {})
        # The input selection declares US-listed tickers. Provider "country"
        # describes issuer domicile (ETN/MDT are Irish, LIN British), not venue.
        result.append({"ticker": ticker, "provider_symbol": symbol,
                       "catalogue": row, "binding_basis": "current_catalogue_not_historical_PIT"})
    return result


class RequestBudget:
    def __init__(self, calls_per_minute, max_requests, max_bytes):
        self.interval = 60 / calls_per_minute
        self.max_requests, self.max_bytes = max_requests, max_bytes
        self.requests = self.bytes = 0
        self.next_at = 0.0
        self.lock = threading.Lock()
        self.stopped = threading.Event()

    def request(self):
        with self.lock:
            if self.stopped.is_set():
                raise InterruptedError("Hourly collection interrupted.")
            if self.requests >= self.max_requests or self.bytes >= self.max_bytes:
                raise ValueError("Invocation request/byte budget exhausted; resume later.")
            wait = max(0.0, self.next_at - time.monotonic())
            self.next_at = max(self.next_at, time.monotonic()) + self.interval
            self.requests += 1
        if wait and self.stopped.wait(wait):
            raise InterruptedError("Hourly collection interrupted.")

    def account(self, size):
        with self.lock:
            self.bytes += size
            if self.bytes > self.max_bytes:
                raise ValueError("Invocation byte budget exceeded; raw pages remain reusable.")


def discovery(store, snapshot, key):
    from pfe.data.qualification import BoundedLSETransport
    collection = store.begin("lse", "us_hourly_discovery", {"snapshot": snapshot,
                             "pfe_revision": PFE_REVISION})
    manifest = store.recover(collection)
    present = {p["page_id"] for p in manifest["pages"]}
    transport = BoundedLSETransport(key, timeout=60) if key else None
    result = {}
    for name in ("usage", "meta", "catalog"):
        if name not in present:
            if transport is None:
                raise ValueError("LSE_API_KEY missing for uncached discovery.")
            response = transport.get("/" + name, max_bytes=32 * 1024 * 1024)
            store.write_page(collection, name, response.payload,
                             metadata={"received_at": datetime.now(timezone.utc).isoformat()})
        result[name] = json.loads(store.read_page(collection, name))
    return result


def normalize_rows(rows, start, end):
    import pandas as pd
    from pfe import normalize_bars
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    column = "timestamp" if "timestamp" in frame else "ts"
    frame[column] = pd.to_datetime(frame[column], utc=True, format="mixed", errors="raise")
    frame = frame.loc[(frame[column] >= start) & (frame[column] < end)]
    if frame.empty:
        return pd.DataFrame()
    # A boundary-inclusive response may repeat the same bar, never different values.
    fields = [column, "open", "high", "low", "close", "volume"]
    frame = frame[fields].drop_duplicates()
    return normalize_bars(frame, timestamp_column=column, source_timezone="UTC", frequency="1h")


def quarantine_nonpositive_prices(rows):
    """Keep original raw rows; isolate impossible prices before strict PFE validation."""
    import pandas as pd
    if not rows:
        return [], []
    values = pd.DataFrame(rows)[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="raise")
    rejected = (values <= 0).any(axis=1).to_numpy()
    return ([row for row, bad in zip(rows, rejected) if not bad],
            [row for row, bad in zip(rows, rejected) if bad])


def collect_symbol(binding, args, store, budget, start, end):
    import pandas as pd
    from pfe.data.lse_transport import LSEDataTransport
    from pfe.data.qualification import DiscoveryError
    ticker, symbol = binding["ticker"], binding["provider_symbol"]
    if symbol is None:
        return {"ticker": ticker, "status": "unavailable_in_current_stock_catalogue", "rows": 0}
    request = {"ticker": ticker, "provider_symbol": symbol, "dataset": "stocks", "timeframe": "1h",
               "start": start.isoformat(), "end_exclusive": end.isoformat(),
               "window_days": args.window_days, "page_limit": args.page_limit,
               "snapshot": args.snapshot, "pfe_revision": PFE_REVISION}
    collection = store.begin("lse", "us_hourly_candles", request)
    manifest = store.recover(collection)
    pages = {record["page_id"] for record in manifest["pages"]}
    target = args.output_dir / "processed" / f"{ticker}.parquet"
    if "completion" in pages:
        record = json.loads(store.read_page(collection, "completion"))
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("Registered processed Parquet missing or changed; restore it before resume.")
        return record
    transport = LSEDataTransport(args.api_key, timeout=60) if args.api_key else None
    parts, source_pages, quarantined = [], [], []
    for window, (begin, stop) in enumerate(window_bounds(start, end, args.window_days)):
        cursor, page = begin, 0
        while cursor < stop:
            page_id = f"window-{window:04d}-page-{page:04d}"
            if page_id in pages:
                saved = json.loads(store.read_page(collection, page_id))
            else:
                if transport is None:
                    raise ValueError("LSE_API_KEY missing for uncached hourly candles.")
                params = {"symbol": symbol, "dataset": "stocks", "timeframe": "1h",
                          # The provider accepts UTC ISO without a zone suffix,
                          # but rejects both Z and +00:00 on this endpoint.
                          "start": cursor.strftime("%Y-%m-%dT%H:%M:%S"),
                          "end": stop.strftime("%Y-%m-%dT%H:%M:%S"),
                          "order": "asc", "limit": args.page_limit}
                for attempt in range(3):
                    budget.request()
                    try:
                        response = transport.get("/candles", params, max_bytes=8 * 1024 * 1024)
                        break
                    except DiscoveryError as error:
                        if "HTTP 429" not in str(error) or attempt == 2:
                            raise
                        time.sleep(30)
                budget.account(response.byte_count)
                saved = {"request": params, "rows": response.payload,
                         "received_at": datetime.now(timezone.utc).isoformat(),
                         "response_bytes": response.byte_count}
                store.write_page(collection, page_id, saved, row_count=len(response.payload))
            if saved["request"]["start"] != cursor.strftime("%Y-%m-%dT%H:%M:%S") or saved["request"]["end"] != stop.strftime("%Y-%m-%dT%H:%M:%S"):
                raise ValueError("Stored cursor does not match the requested hourly window.")
            rows = saved["rows"]
            source_pages.append(page_id)
            if not rows:
                break
            valid, rejected = quarantine_nonpositive_prices(rows)
            if rejected:
                quarantine = {"reason": "nonpositive_OHLC_price", "source_page": page_id,
                              "rows": rejected}
                store.write_page(collection, "quarantine-" + page_id, quarantine,
                                 row_count=len(rejected))
                quarantined.extend(rejected)
            bars = normalize_rows(valid, cursor, stop)
            if not bars.empty:
                parts.append(bars)
            if len(rows) < args.page_limit:
                break
            timestamps = pd.to_datetime([x.get("timestamp", x.get("ts")) for x in rows], utc=True)
            next_cursor = timestamps.max() + pd.Timedelta(hours=1)
            if next_cursor <= cursor:
                raise ValueError("Provider pagination made no progress.")
            cursor, page = next_cursor, page + 1
    if not parts:
        record = {"ticker": ticker, "provider_symbol": symbol, "status": "no_hourly_rows",
                  "rows": 0, "collection_id": collection}
    else:
        combined = pd.concat(parts).reset_index()
        bars = normalize_rows(combined.to_dict("records"), start, end)
        table = bars.reset_index()
        table.insert(1, "ticker", ticker)
        buffer = io.BytesIO()
        table.to_parquet(buffer, index=False, compression="zstd")
        body = buffer.getvalue()
        # Processed bytes remain in immutable PFE storage for recovery, too.
        store.write_page(collection, "processed", body, row_count=len(table))
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".pending-")
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(body)
            if target.exists() and target.read_bytes() != body:
                raise ValueError("Refusing to overwrite a different hourly Parquet.")
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        local = bars.index.tz_convert("America/New_York")
        outside = (local.hour < 9) | (local.hour >= 16)
        record = {"ticker": ticker, "provider_symbol": symbol, "status": "downloaded",
                  "collection_id": collection, "rows": len(table),
                  "first_bar_open": bars.index.min().isoformat(),
                  "last_bar_open": bars.index.max().isoformat(), "path": f"processed/{ticker}.parquet",
                  "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                  "zero_volume_rows": int(bars.volume.eq(0).sum()),
                  "quarantined_nonpositive_price_rows": len(quarantined),
                  "outside_9_to_16_clock_rows": int(outside.sum()),
                  "price_adjustment": "unqualified", "volume_adjustment": "unqualified",
                  "session_scope": "provider_native_includes_extended_hours",
                  "historical_completeness": "unqualified", "publication_clock": "unqualified",
                  "available_at_basis": "receipt_recorded_in_raw_pages_not_retrodated",
                  "source_pages": len(source_pages)}
    store.write_page(collection, "completion", record, complete=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pfe-source", type=Path, default=ROOT / ".cache/PFE")
    parser.add_argument("--ticker-selection", type=Path, default=ROOT / "configs/benchmark/stocks_us_gnn_complete_2005.json")
    parser.add_argument("--tickers", nargs="+", help="Optional subset of the declared universe, for a pilot.")
    parser.add_argument("--start", default="2005-01-03")
    parser.add_argument("--end", default="2026-10-14", help="Exclusive UTC end; frozen, not today's changing date.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/external/lse/us-hourly-20261014")
    parser.add_argument("--snapshot", default="us-hourly-20261014")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--stage", choices=("discover", "download"), default="download")
    parser.add_argument("--window-days", type=int, default=365)
    parser.add_argument("--page-limit", type=int, default=5000)
    parser.add_argument("--calls-per-minute", type=int, default=160)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-requests", type=int, default=10000)
    parser.add_argument("--max-bytes", type=int, default=8 * 1024**3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    initialize(args.pfe_source)
    import pandas as pd
    from dotenv import dotenv_values
    from pfe.data.storage import RawStore
    start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
    if start >= end or not all(x > 0 for x in (args.window_days, args.page_limit, args.calls_per_minute, args.workers, args.max_requests, args.max_bytes)):
        raise ValueError("Positive bounds and start < end required.")
    tickers = json.loads(args.ticker_selection.read_text(encoding="utf-8"))["tickers"]
    if args.tickers:
        if len(set(args.tickers)) != len(args.tickers) or set(args.tickers) - set(tickers):
            raise ValueError("Pilot tickers must be a unique subset of the declared universe.")
        tickers = args.tickers
    if len(set(tickers)) != len(tickers) or any(not re.fullmatch(r"[A-Z0-9^][A-Z0-9._^-]{0,63}", t) for t in tickers):
        raise ValueError("Unique safe ticker names required.")
    args.output_dir = args.output_dir.resolve()
    recipe = {"tickers": tickers, "start": start.isoformat(), "end_exclusive": end.isoformat(),
              "timeframe": "1h", "dataset": "stocks", "window_days": args.window_days,
              "page_limit": args.page_limit, "snapshot": args.snapshot, "pfe_revision": PFE_REVISION}
    recipe_path = args.output_dir / "recipe.json"
    if recipe_path.exists():
        if not args.resume or json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Existing collection requires --resume and identical recipe.")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Refusing an unregistered nonempty output directory.")
    else:
        atomic_json(recipe_path, recipe)
    args.api_key = dotenv_values(args.env_file).get("LSE_API_KEY") or os.environ.get("LSE_API_KEY")
    store = RawStore(args.output_dir / "raw", max_page_bytes=32 * 1024 * 1024)
    evidence = discovery(store, args.snapshot, args.api_key)
    usage, meta = evidence["usage"], evidence["meta"]
    if "1h" not in meta.get("timeframes", []) or "candles" not in meta.get("access", {}).get("stocks", []):
        raise ValueError("Account metadata does not advertise stocks 1h candle access.")
    if args.page_limit > min(5000, usage.get("max_rows_per_request", 5000)):
        raise ValueError("Page limit exceeds account entitlement.")
    if usage.get("historical_data_months", -1) != -1:
        raise ValueError("Account historical depth is restricted; choose a newly audited supported range.")
    remaining = [usage.get(f"bytes_cap_{period}", 0) - usage.get(f"bytes_used_{period}", 0) for period in ("week", "month")]
    if min(remaining) < args.max_bytes:
        raise ValueError("Requested byte budget exceeds remaining provider quota.")
    bindings = bind_symbols(tickers, evidence["catalog"])
    atomic_json(args.output_dir / "inventory.json", {"bindings": bindings, "quota_at_discovery": usage,
                "pfe_revision": PFE_REVISION, "native_hourly_available": True,
                "features_computed": False})
    available = sum(x["provider_symbol"] is not None for x in bindings)
    print(f"LSE inventory: {available}/{len(tickers)} declared US-universe bindings; native 1h; no features", flush=True)
    if args.stage == "discover":
        return 0
    workers = min(args.workers, usage.get("vault_concurrency", 1))
    budget = RequestBudget(min(args.calls_per_minute, usage.get("calls_per_minute", 1)), args.max_requests, args.max_bytes)
    results = []
    executor = ThreadPoolExecutor(max_workers=workers)
    futures = {}
    try:
        futures = {executor.submit(collect_symbol, binding, args, store, budget, start, end): binding["ticker"] for binding in bindings}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                result = future.result()
            except Exception as error:
                # Provider bodies are never printed; PFE discovery errors are safe.
                from pfe.data.qualification import DiscoveryError
                reason = str(error) if isinstance(error, (DiscoveryError, ValueError)) else type(error).__name__
                if args.api_key and args.api_key in reason:
                    reason = "Collection failed (details redacted)."
                result = {"ticker": ticker, "status": "failed", "error": reason}
            results.append(result)
            report = {"recipe": recipe, "requested_tickers": len(tickers), "finished_tickers": len(results),
                      "downloaded_tickers": sum(x["status"] == "downloaded" for x in results),
                      "failed_tickers": sum(x["status"] == "failed" for x in results),
                      "rows": sum(x.get("rows", 0) for x in results), "new_requests": budget.requests,
                      "response_bytes": budget.bytes, "features_computed": False,
                      "results": sorted(results, key=lambda x: x["ticker"])}
            atomic_json(args.output_dir / "report.json", report)
            print(f"[{len(results)}/{len(tickers)}] {ticker}: {result['status']} rows={result.get('rows', 0)}", flush=True)
    except KeyboardInterrupt:
        budget.stopped.set()
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return 1 if report["failed_tickers"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted: raw pages retained; use the same command with --resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        # No traceback: exception contexts can carry provider URLs/headers.
        detail = f" ({Path(error.filename).name})" if isinstance(error, OSError) and error.filename else ""
        print(f"Hourly collection stopped: {type(error).__name__}{detail}", file=sys.stderr)
        raise SystemExit(1)
