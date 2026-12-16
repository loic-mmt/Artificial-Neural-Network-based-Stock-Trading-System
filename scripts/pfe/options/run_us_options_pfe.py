"""Resumable annual LSE option exports + PFE price/volume features.

One process, five exports per rolling hour at most, provider quota checked
before each POST. Never guesses expired/unknown job IDs or recreates jobs.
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
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import http.client
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

from scripts.pfe.ohlcv.download_us_hourly_pfe import ROOT, PFE_REVISION, atomic_json, initialize
from scripts.pfe.options.download_us_options_pfe import DESTINATION, export_metadata, transport_class
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import aggregate_profiles, atomic_parquet, digest, sha256
from scripts.pfe.options.build_us_options_pfe_features import save_features

ARCHIVE = DESTINATION / "annual-v1"
FEATURES = ROOT / "data/derived/pfe-us-options/one-year-20251014-20261014-price-volume-v1"
MARKET = ROOT / "data/external/lse/us-hourly-20261014"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def single_runner(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise ValueError("Another options collector already holds the lock") from None
    try:
        yield
    finally:
        handle.close()


def quota_delay(usage, attempts, now):
    cap = min(5, int(usage.get("exports_cap_hour", 0)))
    if cap < 1:
        raise ValueError("Account has no export allowance")
    recent = sorted(t for t in attempts if t > now - 3605)
    local = max(0., recent[-cap] + 3605 - now) if len(recent) >= cap else 0.
    provider = 60. if int(usage.get("exports_this_hour", cap)) >= cap else 0.
    return max(local, provider)


def export_payload(item, recipe):
    return {"dataset": "options", "symbol": item["underlying"], "timeframe": "1h",
            "start": recipe["start"].replace("+00:00", ""),
            "end": recipe["end_exclusive"].replace("+00:00", ""), "format": "parquet"}


def make_plan(args):
    source = json.loads((args.market_dir / "report.json").read_text(encoding="utf-8"))
    catalog_path = DESTINATION / "qualification/catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))["payload"]
    available = {r["symbol"] for r in catalog if r.get("dataset") == "options"}
    items, unavailable = [], []
    for row in source["results"]:
        if row["status"] != "downloaded":
            continue
        matches = [symbol for symbol in dict.fromkeys([row["ticker"], row["provider_symbol"]]) if symbol in available]
        if not matches:
            unavailable.append(row["ticker"])
            continue
        items.append({"ticker": row["ticker"], "underlying": matches[0],
                      "market_path": row["path"], "market_sha256": row["sha256"]})
    if args.tickers:
        wanted = set(args.tickers.split(","))
        items = [i for i in items if i["ticker"] in wanted]
        if {i["ticker"] for i in items} != wanted:
            raise ValueError("Requested ticker is unavailable")
    from pfe.features.backend import native
    from scripts.pfe.ohlcv.build_us_hourly_pfe_features import PACKAGES, bounds
    start, end = bounds(source["recipe"]["end_exclusive"])
    return {"version": 1, "start": start.isoformat(), "end_exclusive": end.isoformat(),
            "pfe_revision": PFE_REVISION, "packages": {p: importlib.metadata.version(p) for p in PACKAGES},
            "backend": "cpp" if native else "python", "native_sha256": sha256(native.__file__) if native else None,
            "sources": {name: sealed_sha256(script_path(name)) for name in
                        ("run_us_options_pfe.py", "build_us_options_pfe_features.py", "download_us_options_pfe.py",
                         "build_us_hourly_pfe_features.py", "download_us_hourly_pfe.py")},
            "catalog_sha256": sha256(catalog_path), "inputs": items, "unavailable": unavailable,
            "archive_timeframe": "1h", "max_file_bytes": args.max_file_mib * 1024**2,
            "total_download_budget_bytes": args.max_total_gib * 1024**3,
            "availability": "bar_open_plus_1h_assumption_not_certified_historical_delivery",
            "scope": "hourly_traded_contracts_not_chain_no_IV_greeks_OI",
            "no_filling_or_labels": True}


class Runner:
    def __init__(self, args, recipe, transport):
        from pfe.data.storage import RawStore
        self.args, self.recipe, self.transport = args, recipe, transport
        self.root, self.output = args.archive_dir.resolve(), args.output_dir.resolve()
        self.recipe_hash = digest(recipe)
        self.store = RawStore(self.root / "raw", max_page_bytes=recipe["max_file_bytes"])
        self.new_exports = 0
        self.ledger_path = self.root / "export_attempts.json"
        self.attempts = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else []
        self.receipts, self.jobs = {}, {}
        self.report = {"recipe_sha256": self.recipe_hash, "pid": os.getpid(), "started_at": utcnow(),
                       "total": len(recipe["inputs"]), "unavailable": recipe["unavailable"],
                       "features_dir": str(self.output), "historical_PIT": "unqualified"}
        for item in recipe["inputs"]:
            ticker = item["ticker"]
            job_path = self.root / "jobs" / (ticker + ".json")
            if job_path.exists():
                job = json.loads(job_path.read_text())
                if job["recipe_sha256"] != self.recipe_hash or job["request"] != export_payload(item, recipe):
                    raise ValueError("Stored export job differs from recipe")
                self.jobs[ticker] = job
            receipt_path = self.output / "receipts" / (ticker + ".json")
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt["recipe_sha256"] != self.recipe_hash or receipt["market_sha256"] != item["market_sha256"]:
                    raise ValueError("Feature receipt differs from frozen inputs")
                for key in ("features", "profile"):
                    if sha256(self.output / receipt[key]["path"]) != receipt[key]["sha256"]:
                        raise ValueError("Completed feature/profile checksum differs")
                job = self.jobs[ticker]
                raw = self.store.read_page(job["raw_collection"], "parquet")
                if hashlib.sha256(raw).hexdigest() != receipt["archive_sha256"]:
                    raise ValueError("Raw archive checksum differs")
                self.receipts[ticker] = receipt
            if sha256(args.market_dir / item["market_path"]) != item["market_sha256"]:
                raise ValueError("Source OHLCV checksum differs")

    def progress(self, status, **extra):
        if not status.startswith("waiting") and "next_check_at" not in extra:
            extra["next_check_at"] = None
        self.report.update(status=status, updated_at=utcnow(), completed=len(self.receipts),
                downloaded=sum("raw_collection" in j for j in self.jobs.values()), **extra)
        atomic_json(self.root / "progress.json", self.report)
        atomic_json(self.output / "progress.json", self.report)

    def stopped(self):
        return (self.root / "STOP").exists()

    def wait(self, seconds, phase):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.stopped():
                raise InterruptedError("Cooperative STOP requested")
            self.progress(phase, next_check_at=datetime.fromtimestamp(deadline, timezone.utc).isoformat())
            time.sleep(min(30., max(0., deadline - time.time())))

    def usage(self):
        from pfe.data.qualification import BoundedLSETransport
        base = BoundedLSETransport(self.transport._api_key, timeout=30)
        return self.safe_read(lambda: base.get("/usage", max_bytes=1048576).payload)

    def safe_read(self, operation):
        """Only GETs are retried. A creation POST is never repeated blindly."""
        from pfe.data.qualification import DiscoveryError
        for attempt in range(10):
            try:
                return operation()
            except (DiscoveryError, OSError, http.client.HTTPException) as error:
                message = str(error)
                if any("HTTP " + code in message for code in ("400", "401", "403", "404", "422")) or attempt == 9:
                    raise
                print("Transient read failure; retry in 60s", flush=True)
                self.wait(60., "waiting_network")

    def save_job(self, ticker, state):
        self.jobs[ticker] = state
        atomic_json(self.root / "jobs" / (ticker + ".json"), state)

    def create_job(self, item):
        ticker = item["ticker"]
        while True:
            if self.stopped():
                raise InterruptedError("Cooperative STOP requested")
            usage = self.usage()
            delay = quota_delay(usage, self.attempts, time.time())
            if not delay:
                break
            print(f"Quota wait: {ticker}, local/provider cap; next check in {min(delay, 60):.0f}s", flush=True)
            self.wait(min(delay, 60.), "waiting_quota")
        state = {"request": export_payload(item, self.recipe), "recipe_sha256": self.recipe_hash,
                 "created_at": utcnow(), "creation_in_flight": True}
        # Persist intent before POST: an uncertain response must never be retried
        # automatically as another billable export.
        self.save_job(ticker, state)
        self.attempts.append(time.time())
        atomic_json(self.ledger_path, self.attempts)
        self.progress("creating_export", ticker=ticker)
        response = export_metadata(self.transport, "/export", state["request"])
        job_id = response.get("job_id")
        import re
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            raise ValueError("Export created without a valid job id; manual reconciliation required")
        state.update(job_id=job_id, initial=response, creation_in_flight=False)
        self.save_job(ticker, state)
        self.new_exports += 1
        return state

    def obtain(self, item):
        ticker = item["ticker"]
        state = self.jobs.get(ticker)
        if state is None:
            state = self.create_job(item)
        if state.get("creation_in_flight") or not state.get("job_id"):
            raise ValueError("Uncertain prior export creation; do not recreate without reconciliation")
        if "raw_collection" in state:
            return self.store.read_page(state["raw_collection"], "parquet"), state["archive_sha256"]
        while True:
            if self.stopped():
                raise InterruptedError("Cooperative STOP requested")
            self.progress("waiting_export", ticker=ticker)
            info = self.safe_read(lambda: export_metadata(self.transport, "/export/" + state["job_id"]))
            state["last_status"] = info
            self.save_job(ticker, state)
            if info.get("status") == "ready":
                break
            if info.get("status") in ("failed", "expired"):
                raise ValueError(f"Stored export {info['status']} for {ticker}; no automatic recreation")
            self.wait(10., "waiting_export")
        for field in ("dataset", "symbol", "timeframe", "format"):
            if info.get(field) != state["request"][field]:
                raise ValueError("Export metadata differs from requested dataset/symbol/timeframe")
        size = info.get("bytes")
        cap = self.recipe["max_file_bytes"]
        if type(size) is not int or not 0 < size <= cap:
            raise ValueError("Export exceeds configured file budget")
        used = sum(j.get("download_bytes", 0) for j in self.jobs.values())
        if used + size > self.recipe["total_download_budget_bytes"]:
            raise ValueError("Total options download budget would be exceeded")
        usage = self.usage()
        for period in ("week", "month"):
            if usage.get("bytes_cap_" + period, 0) - usage.get("bytes_used_" + period, 0) < size + 1048576:
                raise ValueError("Provider byte quota insufficient; no download started")
        if shutil.disk_usage(self.root).free < size * 4 + 1024**3:
            raise ValueError("Insufficient disk headroom for archive/features")
        raw = self.safe_read(lambda: self.download(state, size))
        archive_hash = hashlib.sha256(raw).hexdigest()
        if not isinstance(info.get("sha256"), str) or archive_hash != info["sha256"]:
            raise ValueError("Download differs from provider SHA-256")
        import pyarrow.parquet as pq
        if pq.ParquetFile(io.BytesIO(raw)).metadata.num_rows != info["rows"]:
            raise ValueError("Download row count differs from export")
        collection = self.store.begin("lse", "us_options_annual_h1",
                {"request": state["request"], "recipe_sha256": self.recipe_hash})
        if "parquet" not in {p["page_id"] for p in self.store.recover(collection)["pages"]}:
            self.store.write_page(collection, "parquet", raw, complete=True,
                    metadata={"received_at": utcnow(), "job_id": state["job_id"], "sha256": archive_hash})
        state.update(raw_collection=collection, archive_sha256=archive_hash,
                     download_bytes=len(raw), archive_rows=info["rows"])
        self.save_job(ticker, state)
        # Only the runner's duplicate transfer is removed, after raw commit.
        (self.root / "transfers" / (state["job_id"] + ".part")).unlink(missing_ok=True)
        return raw, archive_hash

    def download(self, state, size):
        """Retry GETs safely; retain a full-sized partial after interrupted reads."""
        from pfe.data.qualification import VAULT_URL, DiscoveryError, _validate_lse_http_body
        path = self.root / "transfers" / (state["job_id"] + ".part")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size == size:
            return path.read_bytes()
        # An incomplete transfer is restarted; no fragile Range concatenation.
        request = urllib.request.Request(VAULT_URL + "/export/" + state["job_id"] + "/download",
                headers={"x-api-key": self.transport._api_key, "User-Agent": "pfe-options-annual/1"})
        self.progress("downloading", ticker=state["request"]["symbol"], expected_bytes=size)
        try:
            with self.transport._opener.open(request, timeout=60) as response, path.open("wb") as handle:
                _validate_lse_http_body(b"", status=response.status, headers=None)
                if response.headers.get("Content-Range") is not None:
                    raise ValueError("Unexpected partial archive response")
                length = response.headers.get("Content-Length")
                if length is not None and (not length.isdigit() or int(length) != size):
                    raise ValueError("HTTP archive size differs from registered export")
                received = 0
                while True:
                    chunk = response.read(min(1048576, size + 1 - received))
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > size:
                        raise ValueError("Archive response larger than registered export")
                    handle.write(chunk)
                if received != size:
                    raise OSError("Incomplete archive download; partial retained")
        except urllib.error.HTTPError as error:
            code = error.code
            error.close()
            raise DiscoveryError(f"LSE archive HTTP {code}") from None
        return path.read_bytes()

    def run(self):
        import pandas as pd
        start, end = pd.Timestamp(self.recipe["start"]), pd.Timestamp(self.recipe["end_exclusive"])
        self.progress("running")
        for item in self.recipe["inputs"]:
            ticker = item["ticker"]
            if ticker in self.receipts:
                continue
            if self.stopped():
                raise InterruptedError("Cooperative STOP requested")
            if (ticker not in self.jobs and self.args.max_new_exports is not None
                    and self.new_exports >= self.args.max_new_exports):
                self.progress("invocation_limit", ticker=ticker)
                return
            raw, raw_hash = self.obtain(item)
            self.progress("building_features", ticker=ticker)
            receipt = save_features(raw, raw_hash, ticker, item["underlying"],
                    self.args.market_dir / item["market_path"], item["market_sha256"],
                    self.output, self.recipe_hash, start, end)
            atomic_json(self.output / "receipts" / (ticker + ".json"), receipt)
            self.receipts[ticker] = receipt
            self.inventory()
            self.progress("running", ticker=ticker)
            print(f"[{len(self.receipts)}/{len(self.recipe['inputs'])}] {ticker}: "
                  f"archive_rows={receipt['archive_rows']} observed={receipt['observed_hours']}/{receipt['rows']} "
                  f"columns={len(receipt['columns'])}", flush=True)
        self.progress("complete", ticker=None)

    def inventory(self):
        receipts = list(self.receipts.values())
        if not receipts:
            return
        if any(r["columns"] != receipts[0]["columns"] for r in receipts):
            raise ValueError("Inconsistent per-ticker feature columns")
        stats = aggregate_profiles(self.output, receipts)
        atomic_parquet(stats, self.output / "feature_inventory.parquet")
        stats.to_csv(self.output / "feature_inventory.csv", index=False)
        atomic_json(self.output / "catalog.json", {"columns": receipts[0]["columns"],
                   "scope": self.recipe["scope"], "availability": self.recipe["availability"]})
        atomic_json(self.output / "report.json", {"status": "complete" if len(receipts) == len(self.recipe["inputs"]) else "partial",
                "updated_at": utcnow(), "recipe_sha256": self.recipe_hash, "completed": len(receipts),
                "total": len(self.recipe["inputs"]), "rows": sum(r["rows"] for r in receipts),
                "columns": len(receipts[0]["columns"]), "candidates_excluding_masks": len(receipts[0]["columns"]) - 2,
                "feature_parquet_bytes": sum(r["features"]["bytes"] for r in receipts),
                "observed_hours": sum(r["observed_hours"] for r in receipts),
                "archive_bytes": sum(j.get("download_bytes", 0) for j in self.jobs.values()),
                "results": receipts})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=FEATURES)
    parser.add_argument("--market-dir", type=Path, default=MARKET)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tickers")
    parser.add_argument("--max-new-exports", type=int)
    parser.add_argument("--max-file-mib", type=int, default=512)
    parser.add_argument("--max-total-gib", type=int, default=12)
    args = parser.parse_args(argv)
    if args.max_file_mib < 1 or args.max_total_gib < 1 or args.max_new_exports is not None and args.max_new_exports < 0:
        parser.error("Budgets must be positive and max-new-exports nonnegative")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    initialize(ROOT / ".cache/PFE")
    recipe = make_plan(args)
    if args.dry_run:
        print(json.dumps({"tickers": len(recipe["inputs"]), "unavailable": recipe["unavailable"],
              "start": recipe["start"], "end_exclusive": recipe["end_exclusive"], "archive_dir": str(args.archive_dir),
              "features_dir": str(args.output_dir), "max_file_mib": args.max_file_mib,
              "max_total_gib": args.max_total_gib}, indent=2))
        return
    with single_runner(args.archive_dir / "runner.lock"):
        for directory in (args.archive_dir, args.output_dir):
            path = directory / "recipe.json"
            if path.exists():
                if not args.resume or json.loads(path.read_text()) != recipe:
                    raise ValueError("Resume requires an identical frozen recipe")
            else:
                if directory.exists() and any(p.name != "runner.lock" for p in directory.iterdir()):
                    raise ValueError("New output destination must be empty")
                atomic_json(path, recipe)
        from dotenv import dotenv_values
        key = os.environ.get("LSE_API_KEY") or dotenv_values(ROOT / ".env").get("LSE_API_KEY")
        runner = Runner(args, recipe, transport_class()(key, timeout=30))
        try:
            runner.run()
        except (KeyboardInterrupt, InterruptedError):
            runner.progress("stopped")
            raise
        except Exception as error:
            runner.progress("needs_attention", error_type=type(error).__name__, error=str(error))
            raise


if __name__ == "__main__":
    main()
