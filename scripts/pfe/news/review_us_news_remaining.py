"""Inventory every archived source and publish source-reviewed remaining batches."""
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
import copy
import json
from pathlib import Path
import re

from scripts.pfe.us_pfe_completion_common import ROOT, initialize, locked, recipe, digest, sha256, now, atomic_json, atomic_parquet
from scripts.pfe.download_us_pfe_completion import atomic_bytes
from trading_system.data.news_research_ingestion import verify_files
from trading_system.data.pfe_news import NewsHTML
from trading_system.data.pfe_news_admission import publication_metadata
from trading_system.data.pfe_news_database import exact_excerpt

CONFIG = ROOT / "configs/data/archive/us_news_research_review_v3.json"
DATE = re.compile(r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+202[56]|\b202[56]-\d\d-\d\d\b", re.I)


def settings():
    return json.loads(CONFIG.read_bytes())


def records(cfg):
    merged = {}
    for name in cfg["captures"]:
        root = ROOT / name
        verify_files(root)
        for record in json.loads((root / "report.json").read_bytes())["records"]:
            if record["url"] in merged:
                raise ValueError("Duplicate source URL across capture batches")
            merged[record["url"]] = dict(record, capture_root=name)
    return list(merged.values())


def inventory(args):
    import pandas as pd
    from pfe.data.documents import parse_document, DocumentLimits
    cfg = settings(); parent = ROOT / cfg["parent_snapshot"]
    verify_files(parent)
    target = ROOT / cfg["root"] / "inventory"
    inputs = [CONFIG, parent / "manifest.json", *[ROOT / p / "manifest.json" for p in cfg["captures"]]]
    with locked(target):
        recipe(target, inputs, resume=args.resume, code_paths=[__file__, ROOT / "src/trading_system/data/pfe_news_admission.py"])
        if (target / "manifest.json").exists():
            verify_files(target); return json.loads((target / "report.json").read_bytes())
        admitted = pd.read_parquet(parent / "articles.parquet").set_index("url")
        entries = records(cfg); limits = DocumentLimits(max_document_bytes=2097152, max_text_bytes=1048576)
        chunks = []
        for start in range(0, len(entries), 100):
            output = target / "chunks" / f"{start:05d}.parquet"
            receipt = output.with_suffix(".json")
            if receipt.exists():
                saved = json.loads(receipt.read_bytes())
                if sha256(output) != saved["sha256"]: raise ValueError("Changed inventory chunk")
                chunks.append(saved); continue
            if output.exists():
                raise ValueError("Unregistered inventory chunk; choose a new destination")
            batch = []
            for source in entries[start:start+100]:
                row = dict(source, checked_at=now(), feature_eligible=False)
                row.update(title=None, text=None, published_date=None, published_at=None,
                           publication_status="not_captured", date_contexts_json="[]")
                if source["url"] in admitted.index:
                    old = admitted.loc[source["url"]]
                    row.update(publication_status="already_admitted", title=old.title,
                               published_date=old.published_date, published_at=old.published_at)
                elif source["status"] == "captured":
                    path = ROOT / source["capture_root"] / source["path"]
                    if sha256(path) != source["sha256"]: raise ValueError("Changed raw source")
                    body = path.read_bytes()
                    try:
                        text, _ = parse_document(body, "text/html", limits=limits)
                        row["text"] = text
                        parser = NewsHTML(); parser.feed(body.decode("utf-8", errors="replace"))
                        row["title"] = (parser.metadata.get("og:title") or parser.metadata.get("twitter:title") or parser.titles or [""])[0]
                        normalized = " ".join(text.split())
                        row["date_contexts_json"] = json.dumps([normalized[max(0,m.start()-75):m.end()+110] for m in list(DATE.finditer(normalized))[:4]])
                        metadata = publication_metadata(body, text, source["url"])
                        row.update(title=metadata["title"], published_date=metadata["published_date"],
                                   published_at=metadata["published_at"], publication_status="publication_qualified_claim_pending")
                    except ValueError as error:
                        row.update(publication_status="publication_or_content_review_required", reason=str(error))
                batch.append(row)
            atomic_parquet(pd.DataFrame(batch), output)
            saved = dict(path=output.relative_to(target).as_posix(), sha256=sha256(output), rows=len(batch))
            atomic_json(receipt, saved); chunks.append(saved)
            atomic_json(target / "progress.json", dict(completed=min(start+100,len(entries)), total=len(entries), updated_at=now()))
            print(f"Source audit {min(start+100,len(entries))}/{len(entries)}", flush=True)
        frames = pd.concat([pd.read_parquet(target / r["path"]) for r in chunks], ignore_index=True)
        report = dict(status="all_capture_outcomes_inventoried_claims_not_approved", sources=len(frames),
                      captured=int(frames.status.eq("captured").sum()), states=frames.publication_status.value_counts().to_dict(),
                      reviewed_facts_created=0, historical_pit_certified=False)
        atomic_json(target / "report.json", report)
        atomic_json(target / "manifest.json", [*chunks, dict(path="report.json",sha256=sha256(target / "report.json"))])
        return report


def checkpoint(args):
    import pandas as pd
    import scripts.pfe.news.extend_us_news_research as extension
    from pfe.data.documents import parse_document, DocumentLimits
    cfg = settings(); rules_path = Path(args.reviews).resolve(); rules = json.loads(rules_path.read_bytes())
    source_inventory = ROOT / cfg["root"] / "inventory"; verify_files(source_inventory)
    all_records = records(cfg)
    prefixes = {p for r in rules["document_reviews"] for p in r["prefixes"]} | {r["prefix"] for r in rules["extra_facts"]}
    selected = {}
    for prefix in prefixes:
        matches = [r for r in all_records if r["source_id"].startswith("research:"+prefix)]
        if len(matches)!=1 or matches[0]["status"]!="captured": raise ValueError("Review source not uniquely captured: "+prefix)
        selected[matches[0]["url"]] = matches[0]
    if not 0 < len(selected) <= cfg["max_selected_documents"]: raise ValueError("Review batch exceeds document bound")
    parent = ROOT / cfg["parent_snapshot"]; verify_files(parent)
    old_urls = set(pd.read_parquet(parent / "articles.parquet").url)
    if old_urls & selected.keys(): raise ValueError("Already admitted article requires a separate amendment, not duplicate import")
    # Reuse the sealed inheritance implementation, pointed at this versioned config.
    extension.CONFIG = CONFIG
    inherited = extension.inherit(cfg)
    identity = digest(dict(config=sha256(CONFIG), reviews=sha256(rules_path), code=sealed_sha256(Path(__file__))))[:16]
    output = ROOT / cfg["root"] / "checkpoints" / identity
    raw = output / "raw"
    with locked(output):
        recipe(output,[CONFIG,rules_path,source_inventory/"manifest.json",inherited/"manifest.json"],resume=args.resume,code_paths=[__file__])
        if (output / "manifest.json").exists(): verify_files(output); return json.loads((output / "report.json").read_bytes())
        manifest, copies = [], []
        for row in all_records:
            row = dict(row)
            if row["url"] in old_urls:
                row.update(status="reused_archived_document",original_capture_status=row["status"]); row.pop("path",None)
            elif row["url"] in selected:
                source = ROOT / row["capture_root"] / row["path"]
                if sha256(source)!=row["sha256"]: raise ValueError("Changed reviewed source")
                atomic_bytes(raw / row["path"],source.read_bytes())
                manifest.append(dict(path=row["path"],sha256=sha256(raw/row["path"])))
            elif row["status"]=="captured":
                row.update(status="captured_pending_manual_review",original_capture_status="captured");row.pop("path",None)
            copies.append(row)
        report = dict(status="explicit_source_review_checkpoint",records=copies,outcomes=dict(Counter(r["status"] for r in copies)),
                      budget={"network_requests_in_this_stage":0},coverage_status="unknown")
        atomic_json(raw/"report.json",report);manifest.append(dict(path="report.json",sha256=sha256(raw/"report.json")))
        atomic_json(raw/"manifest.json",manifest)
        limits=DocumentLimits(max_document_bytes=2097152,max_text_bytes=1048576);publications={}
        for rule in rules.get("publication_reviews",[]):
            match=[r for r in selected.values() if r["source_id"].startswith("research:"+rule["prefix"])]
            if len(match)!=1:raise ValueError("Publication review outside selected batch")
            row=match[0];text,_=parse_document((raw/row["path"]).read_bytes(),"text/html",limits=limits)
            publications[row["url"]]=dict(published_date=rule["published_date"],publication_quote=exact_excerpt(text,rule["publication_quote"]))
        runtime=dict(cfg,base=inherited.relative_to(ROOT).as_posix(),raw=raw.relative_to(ROOT).as_posix(),review_driver_sha256=sealed_sha256(Path(__file__)))
        atomic_json(output/"config.json",runtime);atomic_json(output/"publication_reviews.json",dict(sources=publications))
        summary=dict(checkpoint=output.relative_to(ROOT).as_posix(),selected_documents=len(selected),new_network_requests=0)
        atomic_json(output/"report.json",summary)
        atomic_json(output/"manifest.json",[dict(path=n,sha256=sha256(output/n)) for n in ("config.json","publication_reviews.json","report.json","raw/manifest.json")])
        return summary


def prepare(args):
    import scripts.pfe.news.prepare_us_news_research as preparation
    output=checked_checkpoint(args.checkpoint)
    preparation.CONFIG=output/"config.json";preparation.REVIEWS=output/"publication_reviews.json";preparation.OUTPUT=output/"prepared"
    return preparation.execute(args)


def checked_checkpoint(name):
    output=(ROOT/name).resolve()
    if not output.is_relative_to((ROOT/settings()["root"]/"checkpoints").resolve()): raise ValueError("Checkpoint escape")
    verify_files(output);return output


def publish(args):
    import pandas as pd
    import scripts.pfe.news.extend_us_news_research as extension
    import scripts.pfe.news.build_us_news_research_database as publication
    from scripts.pfe.news.publish_us_news_extension import structured_reviews
    from pfe import DocumentStore, DocumentLimits
    args=copy.copy(args);cfg=settings();output=checked_checkpoint(args.checkpoint)
    review=json.loads(Path(args.reviews).read_bytes());review.update(review_driver_sha256=sealed_sha256(Path(__file__)),
        source_review_config_sha256=sha256(args.reviews),structured_adapter_sha256=sealed_sha256(ROOT/"scripts/pfe/news/publish_us_news_extension.py"))
    effective=output/"effective-reviews.json"
    if effective.exists():
        if json.loads(effective.read_bytes())!=review:raise ValueError("Changed effective review")
    else:atomic_json(effective,review)
    args.reviews=str(effective);extension.CONFIG=CONFIG
    original_inputs, original_reviews = publication.inputs, publication.reviewed_records
    def inputs():
        runtime=json.loads((output/"config.json").read_bytes());base=ROOT/runtime["base"];registry=ROOT/runtime["registry"]
        for directory in (base,registry,output/"prepared"):verify_files(directory)
        articles=pd.read_parquet(output/"prepared/articles.parquet")
        generic=articles.title.str.strip().str.lower().isin(["contact","document","home","news"])
        held=articles.loc[generic].copy();articles=articles.loc[~generic].copy()
        parent=pd.read_parquet(ROOT/cfg["parent_snapshot"]/"articles.parquet")
        allowed={str((ROOT/p).resolve()) for p in parent.document_store_root} | {str((output/"raw/documents").resolve())}
        stores, documents = {}, {}
        limits=DocumentLimits(max_document_bytes=2097152,max_text_bytes=1048576,max_total_bytes=1073741824,max_documents=512)
        for row in articles.itertuples():
            directory=(ROOT/row.document_store_root).resolve()
            if str(directory) not in allowed:raise ValueError("Unregistered inherited/checkpoint document store")
            if directory not in stores:stores[directory]=DocumentStore(directory,limits=limits)
            document=stores[directory].load(row.collection_id)
            if (document.source_document_id!=row.source_document_id or document.text!=row.text or
                    document.text_sha256!=row.text_sha256 or document.raw_sha256!=row.raw_sha256):raise ValueError("Changed document proof")
            documents[document.source_document_id]=document
        return runtime,base,registry,articles,held,documents
    publication.inputs=inputs;publication.reviewed_records=structured_reviews
    try:return extension.publish(args)
    finally:publication.inputs=original_inputs;publication.reviewed_records=original_reviews


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("inventory","checkpoint","prepare","publish"),required=True)
    parser.add_argument("--resume",action="store_true");parser.add_argument("--reviews");parser.add_argument("--checkpoint")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    if args.stage in ("checkpoint","publish") and not args.reviews:parser.error("--reviews required")
    if args.stage in ("prepare","publish") and not args.checkpoint:parser.error("--checkpoint required")
    initialize(ROOT/".cache/PFE");print(json.dumps(globals()[args.stage](args),indent=2))
