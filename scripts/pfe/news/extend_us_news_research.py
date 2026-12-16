"""Collect the remaining research URLs; freeze bounded review checkpoints.

Collection and source qualification do not approve AI claims. Explicit, source-
checked reviews are still required before publishing facts into the database.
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
from collections import Counter
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from scripts.pfe.us_pfe_completion_common import (
    ROOT, ECONOMIC, initialize, locked, recipe, digest, sha256, now, atomic_json, atomic_parquet,
)
from scripts.pfe.download_us_pfe_completion import atomic_bytes
from trading_system.data.news_research_ingestion import verify_files

CONFIG = ROOT / "configs/data/archive/us_news_research_extension_v2.json"
MODULE = ROOT / "src/trading_system/data/news_research_extension.py"


def settings():
    return json.loads(CONFIG.read_bytes())


def plan(args):
    import pandas as pd
    from trading_system.data.news_research_extension import remaining_plan

    cfg = settings()
    previous, parent = ROOT / cfg["previous_registry"], ROOT / cfg["parent_snapshot"]
    raw_old = ROOT / cfg["previous_raw"]
    for directory in (previous, parent, raw_old):
        verify_files(directory)
    output = ROOT / cfg["root"] / "registry"
    with locked(output):
        recipe(output, [CONFIG, previous / "manifest.json", parent / "manifest.json", raw_old / "manifest.json"],
               resume=args.resume, code_paths=[__file__, MODULE])
        if (output / "manifest.json").exists():
            verify_files(output)
            return json.loads((output / "report.json").read_bytes())
        sources = pd.read_parquet(previous / "sources.parquet")
        instruments = pd.read_parquet(ECONOMIC / "instruments.parquet")
        coverage = pd.read_parquet(parent / "ticker_coverage.parquet")
        candidates = pd.read_parquet(previous / "candidates.parquet")
        prior = json.loads((raw_old / "report.json").read_bytes())["records"]
        selected, excluded = remaining_plan(sources, candidates, instruments, coverage, prior)
        if len(selected) > cfg["limits"]["max_sources"]:
            raise ValueError("Remaining plan exceeds configured cap")
        files = []
        for item in json.loads((previous / "manifest.json").read_bytes()):
            if not item["path"].endswith(".parquet"):
                continue
            target = output / item["path"]
            atomic_bytes(target, (previous / item["path"]).read_bytes())
            files.append(dict(path=item["path"], sha256=sha256(target)))
        atomic_json(output / "collection_plan.json", selected)
        atomic_json(output / "excluded.json", excluded)
        failures = Counter(urlsplit(r["url"]).hostname for r in prior if r["status"] == "unavailable")
        atomic_json(output / "inherited_host_failures.json", dict(failures))
        report = dict(status="remaining_sources_planned_not_admitted", remaining_urls=len(selected) + len(excluded),
                      planned_html_urls=len(selected), excluded_urls=len(excluded), candidate_feature_eligible=0,
                      selection=cfg["policy"], created_at=now())
        atomic_json(output / "report.json", report)
        for name in ("collection_plan.json", "excluded.json", "inherited_host_failures.json", "report.json"):
            files.append(dict(path=name, sha256=sha256(output / name)))
        atomic_json(output / "manifest.json", files)
        return report


def collect(args):
    from dotenv import dotenv_values
    from pfe.data.http import BoundedHTTPTransport, HTTPTransportError
    cfg = settings()
    registry, raw = ROOT / cfg["root"] / "registry", ROOT / cfg["raw"]
    verify_files(registry)
    items = json.loads((registry / "collection_plan.json").read_bytes())
    limits = cfg["limits"]
    with locked(raw):
        rec = recipe(raw, [CONFIG, registry / "manifest.json"], resume=args.resume, code_paths=[__file__, MODULE])
        if (raw / "manifest.json").exists():
            verify_files(raw)
            result = json.loads((raw / "report.json").read_bytes())
            return {k: v for k, v in result.items() if k != "records"}
        ledger = raw / "budget.json"
        budget = json.loads(ledger.read_bytes()) if ledger.exists() else dict(requests=0, reserved_bytes=0, successful_bytes=0)
        failures = Counter(json.loads((registry / "inherited_host_failures.json").read_bytes()))
        contact = os.environ.get("SEC_USER_AGENT") or dotenv_values(ROOT / ".env").get("SEC_USER_AGENT")
        transport = BoundedHTTPTransport(allowed_hosts=sorted({urlsplit(r["url"]).hostname for r in items}),
            headers={"User-Agent": "pfe-primary-news-extension/2"}, timeout=limits["timeout_seconds"],
            min_interval=limits["min_interval_seconds"])
        records, files = [], []
        for number, item in enumerate(items, 1):
            if (raw / "STOP").exists():
                raise InterruptedError("News extension STOP requested; receipts retained")
            key, host = digest(item["url"]), urlsplit(item["url"]).hostname
            receipt = raw / "receipts" / (key + ".json")
            if receipt.exists():
                saved = json.loads(receipt.read_bytes())
                if saved.get("path") and sha256(raw / saved["path"]) != saved["sha256"]:
                    raise ValueError("Changed extension source capture")
            elif failures[host] >= limits["host_failure_limit"]:
                saved = dict(item, status="pending_host_unavailable", reason="Inherited/current host failures; no bypass or retry")
                atomic_json(receipt, saved)
            else:
                maximum = limits["max_response_bytes"]
                if budget["requests"] >= limits["max_sources"] or budget["reserved_bytes"] + maximum > limits["max_total_reserved_bytes"]:
                    raise ValueError("Persistent news-extension budget reached")
                budget["requests"] += 1
                budget["reserved_bytes"] += maximum
                atomic_json(ledger, budget)
                try:
                    headers = {"User-Agent": contact} if host == "www.sec.gov" and contact else None
                    response = transport.get(item["url"], max_bytes=maximum, headers=headers)
                    if contact and contact.encode() in response.body:
                        raise ValueError("Source echoed private contact; not persisted")
                    if response.body.startswith(b"%PDF") or (response.content_type and not any(
                            k in response.content_type.lower() for k in ("html", "text/plain"))):
                        raise ValueError("Not a qualified HTML/text source")
                    target = raw / "pages" / (key + ".html")
                    atomic_bytes(target, response.body)
                    saved = dict(item, status="captured", path=target.relative_to(raw).as_posix(), sha256=sha256(target),
                                 bytes=len(response.body), received_at=response.received_at, content_type=response.content_type)
                    budget["successful_bytes"] += len(response.body)
                    budget["reserved_bytes"] += len(response.body) - maximum
                    atomic_json(ledger, budget)
                except (HTTPTransportError, ValueError) as error:
                    saved = dict(item, status="unavailable", error_type=type(error).__name__,
                                 reason=str(error) if isinstance(error, HTTPTransportError) else type(error).__name__)
                atomic_json(receipt, saved)
            if saved["status"] == "unavailable":
                failures[host] += 1
            records.append(saved)
            files.append(dict(path=receipt.relative_to(raw).as_posix(), sha256=sha256(receipt)))
            if saved.get("path"):
                files.append(dict(path=saved["path"], sha256=saved["sha256"]))
            progress = dict(status="collecting", completed=number, total=len(items), updated_at=now(),
                            outcomes=dict(Counter(r["status"] for r in records)), budget=budget,
                            pid=os.getpid(), recipe_sha256=digest(rec), facts_auto_approved=0)
            atomic_json(raw / "progress.json", progress)
            print(f"News extension {number}/{len(items)} {saved['status']}", flush=True)
        report = dict(progress, status="collection_finished_not_complete_news_coverage", records=records)
        atomic_json(raw / "report.json", report)
        atomic_json(raw / "progress.json", {k: v for k, v in report.items() if k != "records"})
        for name in ("report.json", "progress.json", "budget.json"):
            files.append(dict(path=name, sha256=sha256(raw / name)))
        atomic_json(raw / "manifest.json", files)
        return {k: v for k, v in report.items() if k != "records"}


def inherit(cfg):
    """Small sealed compatibility baseline; never modify the active snapshot."""
    import pandas as pd
    parent = ROOT / cfg["parent_snapshot"]
    verify_files(parent)
    output = ROOT / cfg["root"] / "inherited"
    with locked(output):
        recipe(output, [CONFIG, parent / "manifest.json"], resume=True, code_paths=[__file__, MODULE])
        if (output / "manifest.json").exists():
            verify_files(output)
            return output
        names = ["articles.parquet", "source_documents.parquet", "facts.json", "aliases.parquet",
                 "article_entity_links.parquet", "fact_annotations.parquet"]
        files = []
        for name in names:
            atomic_bytes(output / name, (parent / name).read_bytes())
            files.append(dict(path=name, sha256=sha256(output / name)))
        events = pd.read_parquet(parent / "events.parquet")
        if events.groupby("fact_id").event_id.nunique().gt(1).any():
            raise ValueError("Conflicting inherited event identity")
        atomic_json(output / "event_ids.json", events.drop_duplicates("fact_id").set_index("fact_id").event_id.to_dict())
        atomic_json(output / "parent.json", dict(snapshot=cfg["parent_snapshot"], manifest_sha256=sha256(parent / "manifest.json")))
        for name in ("event_ids.json", "parent.json"):
            files.append(dict(path=name, sha256=sha256(output / name)))
        atomic_json(output / "manifest.json", files)
    return output


def checkpoint(args):
    """Freeze completed receipts, including prior captures; collector keeps running."""
    import pandas as pd
    cfg = settings()
    raw, old_raw = ROOT / cfg["raw"], ROOT / cfg["previous_raw"]
    registry = ROOT / cfg["root"] / "registry"
    verify_files(registry)
    parent = ROOT / cfg["parent_snapshot"]
    admitted = set(pd.read_parquet(parent / "articles.parquet").url)
    prior = json.loads((old_raw / "report.json").read_bytes())["records"]
    completed = [json.loads(p.read_bytes()) for p in sorted((raw / "receipts").glob("*.json"))]
    # Stable plan order, rather than timing/size or return-based selection.
    positions = {r["url"]: i for i, r in enumerate(json.loads((registry / "collection_plan.json").read_bytes()))}
    completed.sort(key=lambda r: positions[r["url"]])
    allowed, pending, captures = [], [], 0
    for row in completed:
        if row["status"] == "captured" and captures >= cfg["limits"]["checkpoint_new_captures"]:
            pending.append(row)
        else:
            allowed.append(row)
            captures += row["status"] == "captured"
    if not any(r["status"] == "captured" for r in allowed):
        raise ValueError("No new captured document available for a checkpoint")
    identity = digest(dict(records=allowed, driver_sha256=sealed_sha256(Path(__file__)), config_sha256=sha256(CONFIG)))[:16]
    output = ROOT / cfg["root"] / "checkpoints" / identity
    inherited = inherit(cfg)
    frozen = output / "raw"
    with locked(output):
        recipe(output, [CONFIG, registry / "manifest.json", inherited / "manifest.json"], resume=True, code_paths=[__file__, MODULE])
        if (output / "manifest.json").exists():
            verify_files(output)
            return json.loads((output / "report.json").read_bytes())
        frozen_files, records = [], []
        for source, rows in ((old_raw, prior), (raw, allowed)):
            for row in rows:
                row = dict(row)
                if row["url"] in admitted:
                    row.update(status="reused_archived_document", original_capture_status=row["status"])
                    row.pop("path", None)
                elif row.get("path"):
                    body = source / row["path"]
                    if sha256(body) != row["sha256"]:
                        raise ValueError("Changed capture before checkpoint")
                    target = frozen / row["path"]
                    atomic_bytes(target, body.read_bytes())
                    frozen_files.append(dict(path=row["path"], sha256=sha256(target)))
                records.append(row)
        for row in pending:
            records.append(dict(row, status="captured_deferred_checkpoint_capacity", original_capture_status="captured"))
        if sum(r["status"] == "captured" for r in records) > 320:
            raise ValueError("Checkpoint exceeds frozen preparation document cap")
        report = dict(status="frozen_partial_collection_checkpoint", records=records,
                      outcomes=dict(Counter(r["status"] for r in records)), budget=json.loads((raw / "budget.json").read_bytes()),
                      coverage_status="unknown", collected_records=len(completed), new_captures_in_checkpoint=sum(r["status"] == "captured" for r in allowed),
                      deferred_captures=len(pending), created_at=now())
        atomic_json(frozen / "report.json", report)
        frozen_files.append(dict(path="report.json", sha256=sha256(frozen / "report.json")))
        atomic_json(frozen / "manifest.json", frozen_files)
        runtime = dict(cfg, base=inherited.relative_to(ROOT).as_posix(), registry=registry.relative_to(ROOT).as_posix(),
                       raw=frozen.relative_to(ROOT).as_posix(), extension_driver_sha256=sealed_sha256(Path(__file__)))
        atomic_json(output / "config.json", runtime)
        atomic_json(output / "publication_reviews.json", dict(schema_version=1, sources={}))
        summary = {k: v for k, v in report.items() if k != "records"}
        summary["checkpoint"] = output.relative_to(ROOT).as_posix()
        atomic_json(output / "report.json", summary)
        atomic_json(output / "manifest.json", [dict(path=n, sha256=sha256(output / n)) for n in
                    ("config.json", "publication_reviews.json", "report.json", "raw/manifest.json")])
    return summary


def prepare(args):
    import scripts.pfe.news.prepare_us_news_research as preparation
    output = (ROOT / args.checkpoint).resolve()
    if not output.is_relative_to((ROOT / settings()["root"] / "checkpoints").resolve()):
        raise ValueError("Checkpoint outside versioned root")
    verify_files(output)
    preparation.CONFIG = output / "config.json"
    preparation.REVIEWS = output / "publication_reviews.json"
    preparation.OUTPUT = output / "prepared"
    return preparation.execute(args)


def publish(args):
    import scripts.pfe.news.build_us_news_research_database as publication
    output = (ROOT / args.checkpoint).resolve()
    if not output.is_relative_to((ROOT / settings()["root"] / "checkpoints").resolve()):
        raise ValueError("Checkpoint outside versioned root")
    verify_files(output)
    publication.CONFIG = output / "config.json"
    publication.REVIEWS = Path(args.reviews).resolve()
    publication.PREPARED = output / "prepared"
    publication.DATABASE = ROOT / settings()["database"]
    current = json.loads((publication.DATABASE / "database.json").read_bytes())
    expected_parent = (ROOT / settings()["parent_snapshot"]).resolve()
    active = (publication.DATABASE / current["snapshot"]).resolve()
    if active != expected_parent:
        cfg = json.loads(publication.CONFIG.read_bytes())
        files = [publication.CONFIG, publication.REVIEWS, publication.PREPARED / "manifest.json",
                 ROOT / cfg["registry"] / "manifest.json", ROOT / cfg["base"] / "manifest.json",
                 Path(publication.__file__), publication.MODULE]
        identity = digest(sealed_code(files, style="relative"))[:16]
        if active != publication.DATABASE / "snapshots" / identity:
            raise ValueError("Active news baseline changed; merge required before publication")
    args.check = args.check_only
    return publication.execute(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "collect", "checkpoint", "prepare", "publish"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--reviews")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.stage in ("prepare", "publish") and not args.checkpoint:
        parser.error("--checkpoint required")
    if args.stage == "publish" and not args.reviews:
        parser.error("--reviews required; no automatic approval")
    initialize(ROOT / ".cache/PFE")
    print(json.dumps(globals()[args.stage](args), indent=2))


if __name__ == "__main__":
    main()
