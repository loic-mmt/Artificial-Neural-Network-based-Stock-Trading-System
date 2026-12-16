"""Bounded LSE options qualification and historical acquisition for the H1 pilot."""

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
from datetime import datetime, timezone
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from scripts.pfe.ohlcv.download_us_hourly_pfe import ROOT, atomic_json, initialize

DESTINATION = ROOT / "data/external/lse/us-options-20251014-20261014"


def transport_class():
    # Import only after the isolated-runtime/source checks.
    from pfe.data.qualification import (BoundedLSETransport, DiscoveryError,
            DiscoveryLimitError, DiscoveryResponse, VAULT_URL,
            _validate_lse_http_body, sanitize_metadata)

    class OptionsTransport(BoundedLSETransport):
        PARAMETERS = {
            "/options/chain": {"underlying", "type", "expiry", "strike_min", "strike_max", "limit"},
            "/options/flow": {"underlying", "type", "expiry", "start", "end", "order", "limit"},
            "/options/candles": {"ticker", "underlying", "timeframe", "start", "end", "order", "limit"},
        }

        def get(self, endpoint, params, *, max_bytes):
            if endpoint not in self.PARAMETERS or set(params) - self.PARAMETERS[endpoint]:
                raise DiscoveryError("Unsupported LSE options endpoint/parameters")
            if type(params.get("limit")) is not int or not 1 <= params["limit"] <= 5000:
                raise DiscoveryError("An explicit options row limit 1..5000 is required")
            if type(max_bytes) is not int or max_bytes < 1:
                raise DiscoveryLimitError("No options response budget remains")
            if any(type(value) not in (str, int) for value in params.values()):
                raise DiscoveryError("Options parameters must be strings or integers")
            if any(self._api_key in value for value in params.values() if isinstance(value, str)):
                raise DiscoveryError("Credentials cannot occur in options query parameters")
            query = urllib.parse.urlencode(params)
            request = urllib.request.Request(VAULT_URL + endpoint + "?" + query,
                    headers={"x-api-key": self._api_key, "User-Agent": "pfe-lse-options/1"}, method="GET")
            try:
                with self._opener.open(request, timeout=self._timeout) as response:
                    data = response.read(max_bytes + 1)
                    status, headers = response.status, response.headers
            except urllib.error.HTTPError as error:
                error.close()
                raise DiscoveryError(f"LSE options HTTP {error.code}") from None
            except (OSError, ValueError, http.client.HTTPException):
                raise DiscoveryError("LSE options request failed") from None
            if len(data) > max_bytes:
                raise DiscoveryLimitError("LSE options response exceeds max_bytes")
            _validate_lse_http_body(data, status=status, headers=headers)
            try:
                rows = json.loads(data.decode("utf-8"))
            except (ValueError, UnicodeError):
                raise DiscoveryError("Invalid LSE options JSON") from None
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise DiscoveryError("LSE options must return a list of row objects")
            if len(rows) > params["limit"]:
                raise DiscoveryLimitError("LSE options response exceeds requested rows")
            return DiscoveryResponse(sanitize_metadata(rows, secrets=(self._api_key,)), len(data))

    return OptionsTransport


def probe(transport, destination, name, endpoint, params):
    path = destination / "qualification" / (name + ".json")
    if path.exists():
        captured = json.loads(path.read_text(encoding="utf-8"))
        if captured["endpoint"] != endpoint or captured["params"] != params:
            raise ValueError("Existing probe differs from request")
        if captured["status"] == "received" and hashlib.sha256(
                json.dumps(captured["payload"], sort_keys=True).encode()).hexdigest() != captured["payload_sha256"]:
            raise ValueError("Stored probe payload checksum differs")
    else:
        from pfe.data.qualification import DiscoveryError
        captured = {"endpoint": endpoint, "params": params,
                    "received_at": datetime.now(timezone.utc).isoformat()}
        try:
            response = transport.get(endpoint, params, max_bytes=8 * 1024**2)
            captured.update(status="received", payload=response.payload,
                            response_bytes=response.byte_count,
                            payload_sha256=hashlib.sha256(json.dumps(response.payload, sort_keys=True).encode()).hexdigest())
        except DiscoveryError as error:
            captured.update(status="error", error=str(error))
        atomic_json(path, captured)
    rows = captured.get("payload", [])
    print(name, "rows=" + str(len(rows)), captured.get("error", ""),
          json.dumps(rows[:2])[:2200], flush=True)
    return captured


def export_metadata(transport, path, body=None):
    """Allow one narrow archive job or reading its state; never log API bodies."""
    from pfe.data.qualification import (VAULT_URL, DiscoveryError,
            _validate_lse_http_body, sanitize_metadata)
    if (body is not None and path != "/export") or (body is None and not re.fullmatch(r"/export/[A-Za-z0-9_-]+", path)):
        raise ValueError("Unsupported export metadata path")
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(VAULT_URL + path, data=data, method="POST" if data else "GET",
            headers={"x-api-key": transport._api_key, "User-Agent": "pfe-options-qualification/1",
                     **({"Content-Type": "application/json"} if data else {})})
    try:
        with transport._opener.open(request, timeout=transport._timeout) as response:
            raw = response.read(1048577)
            status, headers = response.status, response.headers
    except urllib.error.HTTPError as error:
        code = error.code
        error.close()
        raise DiscoveryError(f"LSE export HTTP {code}") from None
    except (OSError, ValueError, http.client.HTTPException):
        raise DiscoveryError("LSE export request failed") from None
    if len(raw) > 1048576:
        raise DiscoveryError("LSE export metadata size cap exceeded")
    # Creation legitimately returns 201/202; GET responses still require 200.
    accepted_status = 200 if body is not None and status in (201, 202) else status
    _validate_lse_http_body(raw, status=accepted_status, headers=headers)
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise DiscoveryError("LSE export metadata must be an object")
    return sanitize_metadata(result, secrets=(transport._api_key,))


def archive_probe(transport, destination, timeframe):
    """One small historical AAPL export, registered before polling/download."""
    from pfe.data.qualification import VAULT_URL, _validate_lse_http_body
    from pfe.data.storage import RawStore
    import pyarrow.parquet as pq
    directory = destination / "qualification"
    ticket = directory / f"export-AAPL-20251014-{timeframe}.json"
    payload = {"dataset": "options", "symbol": "AAPL", "timeframe": timeframe,
               "start": "2025-10-14T13:30:00" if timeframe == "tick" else "2025-10-14T00:00:00",
               "end": "2025-10-14T13:31:00" if timeframe == "tick" else "2025-10-15T00:00:00",
               "format": "parquet"}
    if ticket.exists():
        state = json.loads(ticket.read_text(encoding="utf-8"))
        if state["request"] != payload:
            raise ValueError("Stored export request differs")
    else:
        response = export_metadata(transport, "/export", payload)
        state = {"request": payload, "created_at": datetime.now(timezone.utc).isoformat(),
                 "job_id": response["job_id"], "initial": response}
        atomic_json(ticket, state)
    job = state["job_id"]
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job):
        raise ValueError("Invalid export job id")
    for attempt in range(5):
        info = export_metadata(transport, "/export/" + job)
        state["last_status"] = info
        atomic_json(ticket, state)
        print("Archive pilot:", timeframe, info.get("status"), "rows:", info.get("rows"),
              "bytes:", info.get("bytes"), flush=True)
        if info.get("status") in ("ready", "failed", "expired"):
            break
        time.sleep(2)
    if info.get("status") != "ready":
        return state
    cap = 64 * 1024**2
    if not 0 < info.get("bytes", 0) <= cap:
        raise ValueError("Archive pilot exceeds its download budget")
    store = RawStore(directory / "raw")
    collection = store.begin("lse", "options_export_pilot", payload)
    pages = {p["page_id"] for p in store.recover(collection)["pages"]}
    if "parquet" in pages:
        raw = store.read_page(collection, "parquet")
    else:
        request = urllib.request.Request(VAULT_URL + "/export/" + job + "/download",
                headers={"x-api-key": transport._api_key, "User-Agent": "pfe-options-qualification/1"})
        try:
            with transport._opener.open(request, timeout=transport._timeout) as response:
                raw = response.read(cap + 1)
                status, headers = response.status, response.headers
        except urllib.error.HTTPError as error:
            code = error.code
            error.close()
            raise ValueError(f"LSE archive download HTTP {code}") from None
        _validate_lse_http_body(raw, status=status, headers=headers)
        if len(raw) > cap or len(raw) != info["bytes"]:
            raise ValueError("Archive download differs from registered size/budget")
        store.write_page(collection, "parquet", raw, complete=True,
                         metadata={"job_id": job, "received_at": datetime.now(timezone.utc).isoformat()})
    table = pq.read_table(io.BytesIO(raw))
    if table.num_rows != info["rows"]:
        raise ValueError("Archive pilot row count differs from job")
    state.update(download_sha256=hashlib.sha256(raw).hexdigest(), download_verified_rows=table.num_rows,
                 raw_collection=collection, columns=table.column_names)
    atomic_json(ticket, state)
    print("Archive columns:", table.column_names, flush=True)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("qualify", "archive-probe"), default="qualify")
    parser.add_argument("--probe-timeframe", choices=("1h", "tick"), default="1h")
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    args = parser.parse_args(argv)
    initialize(ROOT / ".cache/PFE")
    from dotenv import dotenv_values
    key = os.environ.get("LSE_API_KEY") or dotenv_values(ROOT / ".env").get("LSE_API_KEY")
    transport = transport_class()(key, timeout=30)
    if args.stage == "archive-probe":
        return archive_probe(transport, args.output_dir, args.probe_timeframe)
    common = {"start": "2025-10-14T00:00:00", "end": "2025-10-15T00:00:00",
              "order": "asc", "limit": 3}
    for ticker in ("AAPL", "EXC"):
        probe(transport, args.output_dir, "flow-old-" + ticker, "/options/flow",
              {**common, "underlying": ticker})
    probe(transport, args.output_dir, "flow-recent-AAPL", "/options/flow",
          {**common, "underlying": "AAPL", "start": "2026-10-13T00:00:00", "end": "2026-10-14T00:00:00"})
    probe(transport, args.output_dir, "candles-underlying-h1-AAPL", "/options/candles",
          {**common, "underlying": "AAPL", "timeframe": "1h"})
    probe(transport, args.output_dir, "chain-expired-AAPL", "/options/chain",
          {"underlying": "AAPL", "expiry": "2025-10-17", "limit": 3})


if __name__ == "__main__":
    main()
