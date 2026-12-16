"""Bounded, credential-safe PFE ALFRED/Cboe captures for the hourly pilot.

No LSE calls. SEC/UCDP are explicitly unavailable without identification/token.
Receipts describe source evidence, not certified historical publication times.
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
import json
import os
from pathlib import Path

from scripts.pfe.ohlcv.download_us_hourly_pfe import ROOT, PFE_REVISION, initialize, atomic_json
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import atomic_parquet, sha256, digest

DEFAULT = ROOT / "data/external/pfe-context/one-year-20251014-20261014-v1"
SERIES = ("CPIAUCSL", "UNRATE", "PAYEMS", "INDPRO", "DFF", "DGS2", "DGS10")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT)
    parser.add_argument("--pfe-source", type=Path, default=ROOT / ".cache/PFE")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    initialize(args.pfe_source)
    from dotenv import dotenv_values
    from pfe import collect_alfred_series, collect_cboe_vix
    from pfe.data.http import BoundedHTTPTransport, HTTPTransportError
    from pfe.data.storage import RawStore
    from pfe.data.eia import ContextLimits
    from pfe.data.fred import FREDError
    values = dotenv_values(ROOT / ".env")
    key = os.environ.get("FRED_API_KEY") or values.get("FRED_API_KEY")
    output = args.output_dir.resolve()
    recipe = dict(schema_version=1, pfe_revision=PFE_REVISION,
                  script_sha256=sealed_sha256(__file__), series=list(SERIES),
                  observation_start="2023-10-01", observation_end="2026-10-13",
                  realtime_start="2023-10-01", realtime_end="2026-10-13",
                  availability="next calendar day midnight America/New_York; PIT false",
                  max_bytes_per_series=4_194_304, max_requests_per_series=20,
                  snapshot_id="hourly-pilot-20261015-v1")
    recipe_path = output / "recipe.json"
    if recipe_path.exists():
        if not args.resume or json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Context recipe differs or --resume missing; use a new directory")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Refuse unregistered context destination")
    else:
        atomic_json(recipe_path, recipe)
    store = RawStore(output / "raw", max_page_bytes=4_194_304)
    transport = BoundedHTTPTransport(allowed_hosts=("api.stlouisfed.org", "cdn-api.cboe.com"),
                                     min_interval=0.3, timeout=30)
    records = {}
    for source in (*SERIES, "CBOE_VIX"):
        receipt_path = output / "receipts" / (source + ".json")
        if receipt_path.exists():
            saved = json.loads(receipt_path.read_text())
            if saved["status"] == "ready":
                path = output / saved["path"]
                if sha256(path) != saved["sha256"]:
                    raise ValueError(f"Context checksum mismatch: {source}")
                records[source] = saved
                continue
            if not args.retry_failed:
                records[source] = saved
                continue
        print(f"Context: {source}", flush=True)
        try:
            if source == "CBOE_VIX":
                result = collect_cboe_vix(transport, store, snapshot_id=recipe["snapshot_id"],
                    metrics=("CLOSE",), limits=ContextLimits(max_bytes=2_097_152))
                observations, summary = result.observations, result.metadata
                complete = result.complete
            elif not key:
                records[source] = dict(status="unavailable", reason="FRED_API_KEY absent")
                atomic_json(receipt_path, records[source])
                continue
            else:
                _, observations, summary = collect_alfred_series(transport, store,
                    series_id=source, start=recipe["observation_start"], end=recipe["observation_end"],
                    realtime_start=recipe["realtime_start"], realtime_end=recipe["realtime_end"],
                    snapshot_id=recipe["snapshot_id"], api_key=key, page_size=1000,
                    max_rows=20_000, max_bytes=recipe["max_bytes_per_series"],
                    max_requests=recipe["max_requests_per_series"])
                complete = summary["pagination_complete"]
            path = output / "observations" / (source + ".parquet")
            atomic_parquet(observations, path)
            atomic_json(output / "summaries" / (source + ".json"), summary)
            records[source] = dict(status="ready" if complete else "incomplete",
                rows=len(observations), path=path.relative_to(output).as_posix(),
                sha256=sha256(path), bytes=path.stat().st_size,
                timing="receipt only" if source == "CBOE_VIX" else recipe["availability"])
        except (HTTPTransportError, FREDError) as error:
            # PFE exceptions deliberately omit credentials, request URLs and bodies.
            records[source] = dict(status="failed", error_type=type(error).__name__, reason=str(error))
        atomic_json(receipt_path, records[source])
    # Do not invent a contact, a token or point-in-time political/conflict data.
    records["SEC"] = dict(status="unavailable", reason="SEC_USER_AGENT identifying a real contact absent")
    records["UCDP"] = dict(status="unavailable", reason="UCDP_API_TOKEN and dated release coverage absent")
    report = dict(recipe_sha256=digest(recipe), sources=records,
                  lse_requests=0, point_in_time_qualified=False)
    atomic_json(output / "report.json", report)
    print(json.dumps({k: v["status"] for k, v in records.items()}), flush=True)
    return report


if __name__ == "__main__":
    main()
