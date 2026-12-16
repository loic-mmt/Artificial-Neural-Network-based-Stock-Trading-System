"""Bounded public captures for missing PFE groups; no LSE export or paid service."""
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
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

from scripts.pfe.us_pfe_completion_common import (
    ROOT, CONFIG, RAW, config, now, locked, recipe, initialize, atomic_json,
    atomic_parquet, sha256, digest, captured,
)


def atomic_bytes(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def raw_capture(output, source, url, transport, *, max_bytes):
    """Immutable raw receipt, including successful fetches whose parser later fails."""
    meta_path = output / "raw_receipts" / (source + ".json")
    if meta_path.exists():
        receipt = json.loads(meta_path.read_text(encoding="utf-8"))
        path = output / receipt["path"]
        if receipt["url"] != url or sha256(path) != receipt["sha256"]:
            raise ValueError("Changed raw capture")
        return path.read_bytes(), receipt
    occupied=sum(p.stat().st_size for p in (output/"raw_files").glob("*.bin"))
    remaining=config()["limits"].get("max_raw_file_bytes",268435456)-occupied
    if remaining<=0: raise ValueError("Raw capture archive byte budget exhausted")
    response = transport.get(url, max_bytes=min(max_bytes,remaining))
    path = output / "raw_files" / (source + ".bin")
    atomic_bytes(path, response.body)
    receipt = dict(url=url, path=path.relative_to(output).as_posix(),
        sha256=sha256(path), bytes=len(response.body), received_at=response.received_at)
    atomic_json(meta_path, receipt)
    return response.body, receipt


def normalize_ucdp_csv(body, *, received_at, version, maximum_rows=250000):
    """Public Candidate CSV -> native PFE UCDP contract; never event-time availability."""
    import pandas as pd
    from pfe.data.conflicts import parse_ucdp, UCDPQuery
    table = pd.read_csv(io.BytesIO(body), low_memory=False, nrows=maximum_rows + 1)
    if len(table) > maximum_rows:
        raise ValueError("UCDP CSV exceeds row budget")
    required = {"id", "conflict_new_id", "country_id", "region", "type_of_violence",
                "date_start", "date_end", "best", "low", "high"}
    if not required.issubset(table):
        raise ValueError("UCDP CSV schema differs from verified GED contract")
    table["date_start"] = pd.to_datetime(table.date_start).dt.strftime("%Y-%m-%d")
    table["date_end"] = pd.to_datetime(table.date_end).dt.strftime("%Y-%m-%d")
    table = table.loc[table.date_end.between("2025-07-01", "2026-10-13")]
    # A few official rows have best outside the supplied low/high range.
    # Do not reorder or invent bounds; preserve best and flag the original pair.
    invalid=((table.low.notna() & table.high.notna() & table.low.gt(table.high))
        |(table.best.notna() & table.low.notna() & table.best.lt(table.low))
        |(table.best.notna() & table.high.notna() & table.best.gt(table.high)))
    original=table.loc[invalid,["id","best","low","high"]].copy()
    table.loc[invalid,["low","high"]]=float("nan")
    query = UCDPQuery("gedevents", version, "2025-07-01", "2026-10-13")
    frames = []
    for start in range(0, len(table), 2000):
        rows = json.loads(table.iloc[start:start+2000].to_json(orient="records"))
        payload = json.dumps(dict(Result=rows)).encode()
        # API and CSV share the selected GED columns, not an API pagination claim.
        frames.append(parse_ucdp(payload, query=query, received_at=received_at, max_rows=2000))
    result=pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(result):
        by_id=original.set_index("id")
        identifiers=result.value.map(lambda value:value["event_id"])
        result["quality.invalid_death_bounds"]=identifiers.isin(by_id.index)
        for field in ("low","high"):
            result["original_"+field]=identifiers.map(by_id[field])
    return result


def save_observations(output, source, observations, *, metadata=None, complete=True):
    path = output / "observations" / (source + ".parquet")
    atomic_parquet(observations, path)
    item = dict(status="ready" if complete else "partial", path=path.relative_to(output).as_posix(),
        rows=len(observations), sha256=sha256(path), bytes=path.stat().st_size,
        received_at=now(), point_in_time=False)
    if metadata:
        item.update(metadata)
    return item


def collect_one(source, output, settings, secrets, transport, store):
    import pandas as pd
    from pfe import collect_alfred_series, collect_international, collect_cot
    from pfe.data.international import InternationalLimits
    from pfe.data.captures import CaptureLimits
    snapshot = "pfe-completion-20261016-v1"
    if source.startswith("fred_"):
        if not secrets.get("FRED_API_KEY"):
            return dict(status="blocked", reason="FRED_API_KEY absent")
        series = source.removeprefix("fred_")
        _, observations, summary = collect_alfred_series(transport, store,
            series_id=series, start="2023-10-01", end="2026-10-13",
            realtime_start="2023-10-01", realtime_end="2026-10-13", snapshot_id=snapshot,
            api_key=secrets["FRED_API_KEY"], page_size=1000, max_rows=20000,
            max_bytes=settings["limits"]["fred_max_bytes_per_series"],
            max_requests=settings["limits"]["fred_max_requests_per_series"])
        return save_observations(output, source, observations,
            metadata=dict(timing="ALFRED next-vintage-day proxy; historical PIT false",
                          series=settings["fred_series"][series]), complete=summary["pagination_complete"])
    if source == "cot_es":
        result = collect_cot(settings["cot"], store, snapshot_id=snapshot,
            transport=transport, limits=CaptureLimits(max_rows=1000,
                max_response_bytes=2097152, max_archive_bytes=16777216))
        return save_observations(output, source, result.observations,
            metadata=dict(collection_id=result.collection_id, issues=list(result.issues),
                          timing="receipt only; economic Tuesday is NOT release time"), complete=result.complete)
    if source.startswith("tsmc_"):
        year = int(source.removeprefix("tsmc_"))
        result = collect_international("tsmc", dict(year=year, entity_id="external:tsmc"), store,
            snapshot_id=snapshot, transport=transport,
            limits=InternationalLimits(max_response_bytes=2097152, max_archive_bytes=8388608))
        return save_observations(output, source, result.observations,
            metadata=dict(issues=list(result.issues), timing="receipt only; no guessed monthly release date"),
            complete=result.complete)
    if source.startswith("ucdp_"):
        selected = next(s for s in settings["ucdp"] if "ucdp_" + s["version"].replace(".", "_") == source)
        body, receipt = raw_capture(output, source, selected["url"], transport,
                                   max_bytes=settings["limits"]["max_ucdp_response_bytes"])
        observations = normalize_ucdp_csv(body, received_at=receipt["received_at"],
            version=selected["version"], maximum_rows=settings["limits"]["max_ucdp_uncompressed_rows"])
        return save_observations(output, source, observations, metadata=dict(
            received_at=receipt["received_at"], coverage_end=selected["coverage_end"],
            timing="receipt only; occurrence dates do NOT date publication", provider_version=selected["version"],
            invalid_bounds_masked=int(observations.get("quality.invalid_death_bounds",pd.Series(dtype=bool)).sum()),
            quality="Invalid low/high -> unknown, best preserved; raw and original bounds retained"))
    if source.startswith("politics_"):
        identifier = source.removeprefix("politics_")
        body, receipt = raw_capture(output, source, settings["political_sources"][identifier], transport,
                                   max_bytes=2097152)
        return dict(status="ready", format="html", **receipt, point_in_time=False)
    if source == "gdelt_pilot_tail":
        result = collect_international("gdelt", dict(
            query='("S&P 500" OR "Federal Reserve")', entity_id="context:us_market_news",
            start="2026-10-07T00:00:00Z", end="2026-10-14T00:00:00Z", max_records=250), store,
            snapshot_id=snapshot, transport=transport,
            limits=InternationalLimits(max_response_bytes=2097152, max_archive_bytes=8388608))
        return save_observations(output, source, result.observations, complete=result.complete,
            metadata=dict(issues=list(result.issues), timing="receipt only; seven-day sample, not annual ticker coverage"))
    raise ValueError("Unknown completion capture")


def adopt_capture(output,source_directory):
    """Reuse verified initial captures after a parser correction, no repeated GET."""
    import shutil
    source_directory=Path(source_directory).resolve()
    if source_directory==output.resolve(): raise ValueError("Reuse source equals destination")
    old_recipe=json.loads((source_directory/"recipe.json").read_text(encoding="utf-8"))
    selected=[Path(p) for p in old_recipe["inputs"] if Path(p).name.startswith("us_pfe_completion_v")]
    if len(selected)!=1 or not selected[0].resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Missing/unsafe prior source configuration")
    if sha256(selected[0])!=old_recipe["inputs"][str(selected[0])]:
        raise ValueError("Prior source selection changed")
    old_settings=json.loads(selected[0].read_text(encoding="utf-8"))
    new_settings=config()
    if any(old_settings[k]!=new_settings[k] for k in
           ("start","end","fred_series","cot","tsmc_years","political_sources")):
        raise ValueError("Reuse source selection differs from the frozen configuration")
    if any(s not in new_settings["ucdp"] for s in old_settings["ucdp"]):
        raise ValueError("Prior UCDP selection is not a subset of the new selection")
    for folder in ("raw_receipts","receipts"):
        for meta in (source_directory/folder).glob("*.json"):
            item=json.loads(meta.read_text(encoding="utf-8"))
            if "path" not in item: continue
            relative=Path(item["path"])
            src=(source_directory/relative).resolve()
            if not src.is_relative_to(source_directory): raise ValueError("Capture path escapes source")
            if sha256(src)!=item["sha256"]: raise ValueError("Reuse source changed")
            target=output/relative
            if target.exists():
                if sha256(target)!=item["sha256"]: raise ValueError("Conflicting capture adoption")
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(src,target)
            destination=output/folder/meta.name
            if not destination.exists(): atomic_json(destination,item)


def collect(output=RAW, *, resume=False, retry_failed=False, only=None,reuse_from=None):
    from dotenv import dotenv_values
    from pfe.data.http import BoundedHTTPTransport
    from pfe.data.storage import RawStore
    output, settings = Path(output), config()
    env_values = dotenv_values(ROOT / ".env")
    secrets = {k: os.environ.get(k) or env_values.get(k) for k in
               ("FRED_API_KEY", "SEC_USER_AGENT", "UCDP_API_TOKEN")}
    sources = (["fred_" + s for s in settings["fred_series"]]
        + ["cot_es"] + [f"tsmc_{y}" for y in settings["tsmc_years"]]
        + ["ucdp_" + s["version"].replace(".", "_") for s in settings["ucdp"]]
        + ["politics_" + s for s in settings["political_sources"]] + ["gdelt_pilot_tail"])
    if only and not set(only).issubset(sources):
        raise ValueError("Unknown requested capture")
    transport = BoundedHTTPTransport(allowed_hosts=("api.stlouisfed.org", "publicreporting.cftc.gov",
        "investor.tsmc.com", "ucdp.uu.se", "history.house.gov", "www.senate.gov", "api.gdeltproject.org"),
        min_interval=settings["limits"]["min_interval_seconds"],
        timeout=settings["limits"]["http_timeout_seconds"])
    with locked(output):
        recipe_inputs=[CONFIG]
        if reuse_from: recipe_inputs.append(Path(reuse_from)/"recipe.json")
        r = recipe(output, recipe_inputs, resume=resume, code_paths=[__file__,
            ROOT / "scripts/pfe/us_pfe_completion_common.py"])
        if reuse_from: adopt_capture(output,Path(reuse_from))
        store = RawStore(output / "raw", max_page_bytes=8388608)
        records = {}
        for source in sources:
            receipt_path = output / "receipts" / (source + ".json")
            saved = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else None
            if saved and saved["status"] in ("ready", "partial"):
                path = output / saved["path"]
                if sha256(path) != saved["sha256"]:
                    raise ValueError("Changed registered capture: " + source)
                records[source] = saved
                continue
            if only and source not in only:
                if saved:
                    records[source] = saved
                continue
            if saved and not retry_failed:
                records[source] = saved
                continue
            print("PFE capture: " + source, flush=True)
            try:
                item = collect_one(source, output, settings, secrets, transport, store)
            except Exception as error:
                # Never print provider bodies, query URLs, or secret-containing exceptions.
                message = str(error)
                for secret in secrets.values():
                    if secret:
                        message = message.replace(secret, "[redacted]")
                import re
                message = re.sub(r"https?://\S+", "[URL omitted]", message)[:240]
                item = dict(status="failed", error_type=type(error).__name__,
                            reason=message or "Bounded source request/parser failed")
            records[source] = item
            atomic_json(receipt_path, item)
            print(f"  {source}: {item['status']}", flush=True)
        report = dict(recipe_sha256=digest(r), updated_at=now(), sources=records,
            sec_contact_present=bool(secrets["SEC_USER_AGENT"]), lse_requests=0,
            paid_requests=0, point_in_time=False)
        atomic_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RAW)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--sources", help="Optional comma-separated subset, same frozen recipe")
    parser.add_argument("--reuse-from",type=Path,help="Verified normalized/raw captures; preserve original receipts")
    args = parser.parse_args(argv)
    initialize(ROOT / ".cache/PFE")
    report = collect(args.output_dir, resume=args.resume, retry_failed=args.retry_failed,
                     only=args.sources.split(",") if args.sources else None,reuse_from=args.reuse_from)
    print(json.dumps({k: v["status"] for k, v in report["sources"].items()}))


if __name__ == "__main__":
    main()
