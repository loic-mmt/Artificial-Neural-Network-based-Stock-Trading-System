"""Register every AI candidate; collect one bounded balanced batch without retries."""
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
from collections import Counter
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from scripts.pfe.us_pfe_completion_common import ROOT, ECONOMIC, initialize, locked, recipe, digest, sha256, atomic_json, atomic_parquet
from scripts.pfe.download_us_pfe_completion import atomic_bytes
from trading_system.data.news_research_ingestion import verify_files, collection_plan

CONFIG = ROOT / "configs/data/archive/us_news_research_ingestion_v1.json"
MODULE = ROOT / "src/trading_system/data/news_research_ingestion.py"


def settings():
    return json.loads(CONFIG.read_bytes())


def register(args):
    import pandas as pd
    cfg = settings(); source = ROOT / cfg["input"]; base = ROOT / cfg["base"]; output = ROOT / cfg["registry"]
    verify_files(source); verify_files(base)
    with locked(output):
        rec = recipe(output, [CONFIG, source / "manifest.json", base / "manifest.json", ECONOMIC / "instruments.parquet"],
            resume=args.resume, code_paths=[__file__, MODULE])
        if (output / "manifest.json").exists():
            verify_files(output); return json.loads((output / "report.json").read_bytes())
        candidates = pd.read_parquet(source / "candidates.parquet")
        if candidates.candidate_id.duplicated().any() or candidates.verification_status.ne("unreviewed_ai_report").any():
            raise ValueError("Changed candidate identity/review status")
        candidates["database_status"] = "pending_primary_source_review"
        candidates["feature_eligible"] = False
        candidates["registered_at"] = rec["captured_at"]
        instruments = pd.read_parquet(ECONOMIC / "instruments.parquet")
        plan = collection_plan(candidates, instruments, per_issuer=cfg["documents_per_issuer"], priority_urls=cfg["priority_urls"])
        if len(plan) > cfg["limits"]["max_sources"]:
            raise ValueError("Balanced plan exceeds explicit request cap")
        pairs = [dict(candidate_id=r.candidate_id, url=u) for r in candidates.itertuples() for u in r.urls]
        routes = [dict(candidate_id=r.candidate_id, ticker=t, association_status="unreviewed_report_route")
                  for r in candidates.itertuples() for t in r.tickers]
        tables = dict(candidates=candidates, candidate_sources=pd.DataFrame(pairs), candidate_tickers=pd.DataFrame(routes),
            sources=pd.read_parquet(source / "sources.parquet"), occurrences=pd.read_parquet(source / "occurrences.parquet"),
            possible_variants=pd.read_parquet(source / "possible_variants.parquet"),
            ticker_inventory=pd.read_parquet(source / "ticker_inventory.parquet"))
        files = []
        for name, frame in tables.items():
            path = output / (name + ".parquet"); atomic_parquet(frame, path)
            files.append(dict(path=path.name, sha256=sha256(path), rows=len(frame)))
        atomic_json(output / "collection_plan.json", plan)
        report = dict(status="all_candidates_registered_not_admitted", candidates=len(candidates), source_urls=len(tables["sources"]),
            feature_eligible=0, planned_sources=len(plan), issuers_in_plan=len({i for r in plan for i in r["issuer_ids"]}),
            coverage_status="unknown", historical_pit_certified=False, recipe_sha256=digest(rec))
        atomic_json(output / "report.json", report)
        for name in ("collection_plan.json", "report.json"):
            files.append(dict(path=name, sha256=sha256(output / name)))
        atomic_json(output / "manifest.json", files)
        return report


def collect(args):
    from dotenv import dotenv_values
    from pfe.data.http import BoundedHTTPTransport, HTTPTransportError
    import pandas as pd
    cfg = settings(); registry = ROOT / cfg["registry"]; base = ROOT / cfg["base"]; raw = ROOT / cfg["raw"]
    verify_files(registry); verify_files(base)
    plan = json.loads((registry / "collection_plan.json").read_bytes()); limits = cfg["limits"]
    old_articles = pd.read_parquet(base / "articles.parquet").set_index("url")
    with locked(raw):
        recipe(raw, [CONFIG, registry / "manifest.json", base / "manifest.json"], resume=args.resume,
            code_paths=[__file__, MODULE])
        if (raw / "manifest.json").exists():
            verify_files(raw); return json.loads((raw / "report.json").read_bytes())
        budget_path = raw / "budget.json"
        budget = json.loads(budget_path.read_bytes()) if budget_path.exists() else dict(requests=0, reserved_bytes=0, successful_bytes=0)
        contact = os.environ.get("SEC_USER_AGENT") or dotenv_values(ROOT / ".env").get("SEC_USER_AGENT")
        transport = BoundedHTTPTransport(allowed_hosts=sorted({urlsplit(r["url"]).hostname for r in plan}),
            headers={"User-Agent": "pfe-source-news-research/1"}, timeout=limits["timeout_seconds"], min_interval=limits["min_interval_seconds"])
        records, files, failures = [], [], Counter()
        for number, item in enumerate(plan, 1):
            key = digest(item["url"]); path = raw / "receipts" / (key + ".json"); host = urlsplit(item["url"]).hostname
            if path.exists():
                saved = json.loads(path.read_bytes())
                if saved.get("path") and sha256(raw / saved["path"]) != saved["sha256"]:
                    raise ValueError("Changed raw source capture")
            elif item["url"] in old_articles.index:
                old = old_articles.loc[item["url"]]
                saved = dict(item, status="reused_archived_document", source_document_id=old.source_document_id,
                    reused_capture_kind=old.capture_kind, received_at=old.received_at)
                atomic_json(path, saved)
            elif failures[host] >= limits["host_failure_limit"]:
                saved = dict(item, status="pending_host_unavailable", reason="Host refused/failed earlier selected requests; no retry or bypass")
                atomic_json(path, saved)
            else:
                maximum = limits["max_response_bytes"]
                if budget["requests"] >= limits["max_sources"] or budget["reserved_bytes"] + maximum > limits["max_total_reserved_bytes"]:
                    raise ValueError("Persistent capture budget reached; resume cannot exceed it")
                budget["requests"] += 1; budget["reserved_bytes"] += maximum; atomic_json(budget_path, budget)
                try:
                    headers = {"User-Agent": contact} if host == "www.sec.gov" and contact else None
                    response = transport.get(item["url"], max_bytes=maximum, headers=headers)
                    if contact and contact.encode() in response.body:
                        raise ValueError("Source echoed private contact; not persisted")
                    if response.body.startswith(b"%PDF"):
                        raise ValueError("PDF requires a separate qualified import")
                    if response.content_type and not any(k in response.content_type.lower() for k in ("html", "text/plain")):
                        raise ValueError("Not an HTML/text primary document")
                    body_path = raw / "pages" / (key + ".html"); atomic_bytes(body_path, response.body)
                    saved = dict(item, status="captured", path=body_path.relative_to(raw).as_posix(), sha256=sha256(body_path),
                        bytes=len(response.body), received_at=response.received_at, content_type=response.content_type)
                    budget["successful_bytes"] += len(response.body)
                    budget["reserved_bytes"] += len(response.body) - maximum; atomic_json(budget_path, budget)
                except (HTTPTransportError, ValueError) as error:
                    status = str(error) if isinstance(error, HTTPTransportError) else type(error).__name__
                    saved = dict(item, status="unavailable", error_type=type(error).__name__, reason=status)
                atomic_json(path, saved)
            if saved["status"] == "unavailable": failures[host] += 1
            records.append(saved); files.append(dict(path=path.relative_to(raw).as_posix(), sha256=sha256(path)))
            if saved.get("path"): files.append(dict(path=saved["path"], sha256=saved["sha256"]))
            print(f'News sources {number}/{len(plan)} {saved["status"]}', flush=True)
            atomic_json(raw / "progress.json", dict(completed=number, total=len(plan), budget=budget))
        report = dict(status="balanced_batch_finished_not_complete_universe", records=records,
            outcomes=dict(Counter(r["status"] for r in records)), budget=budget, coverage_status="unknown")
        atomic_json(raw / "report.json", report)
        for name in ("report.json", "budget.json", "progress.json"):
            if (raw / name).exists(): files.append(dict(path=name, sha256=sha256(raw / name)))
        atomic_json(raw / "manifest.json", files)
        return {k: v for k, v in report.items() if k != "records"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("register", "collect", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); initialize(ROOT / ".cache/PFE")
    if args.stage in ("register", "all"): print(json.dumps(register(args), indent=2))
    if args.stage in ("collect", "all"): print(json.dumps(collect(args), indent=2))
