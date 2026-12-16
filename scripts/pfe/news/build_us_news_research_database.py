"""Publish a new merged snapshot; preserve candidate quarantine and exact PFE proofs."""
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
from pathlib import Path
import pandas as pd
from scripts.pfe.us_pfe_completion_common import ROOT, ECONOMIC, initialize, now, locked, recipe, digest, sha256, atomic_json, atomic_parquet
from trading_system.data.news_research_ingestion import verify_files
from trading_system.data.pfe_news_database import reviewed_records
from trading_system.data.pfe_news_extractions import validate_articles, monthly_coverage

CONFIG = ROOT / "configs/data/archive/us_news_research_ingestion_v1.json"
REVIEWS = ROOT / "configs/data/archive/us_news_research_reviews_v1.json"
DATABASE = ROOT / "data/derived/pfe-news/20251014-20261014-research-v1"
PREPARED = DATABASE / "prepared"
MODULE = ROOT / "src/trading_system/data/pfe_news_database.py"


def activate(output, *, completed_resume=False):
    pointer = dict(schema_version=1, snapshot=output.relative_to(DATABASE).as_posix(),
        manifest_sha256=sha256(output / "manifest.json"), activated_at=now(), coverage_status="unknown")
    path = DATABASE / "database.json"
    if path.exists():
        current = json.loads(path.read_bytes())
        if current["snapshot"] == pointer["snapshot"]:
            if current["manifest_sha256"] != pointer["manifest_sha256"]:
                raise ValueError("Changed active database manifest")
            return
        if completed_resume:
            raise ValueError("Another snapshot is active; resume will not silently replace it")
    atomic_json(path, pointer)


def inputs():
    from pfe import DocumentStore, DocumentLimits
    cfg = json.loads(CONFIG.read_bytes()); base = ROOT / cfg["base"]; registry = ROOT / cfg["registry"]
    for path in (base, registry, PREPARED): verify_files(path)
    articles = pd.read_parquet(PREPARED / "articles.parquet")
    # Generic/contact pages are held, not fed to FinBERT as original financial headlines.
    held = articles.loc[articles.title.str.strip().str.lower().isin(["contact", "document", "home", "news"])].copy()
    articles = articles.loc[~articles.article_id.isin(held.article_id)].copy()
    # The old ExxonMobil title override is already source-verified; it is not generic here.
    stores, documents = {}, {}
    limits = DocumentLimits(max_document_bytes=2097152, max_text_bytes=1048576, max_total_bytes=1073741824, max_documents=512)
    for row in articles.itertuples():
        directory = (ROOT / row.document_store_root).resolve()
        if not directory.is_relative_to(ROOT / "data/external/pfe-news"):
            raise ValueError("Document store outside registered news roots")
        if str(directory) not in stores: stores[str(directory)] = DocumentStore(directory, limits=limits)
        doc = stores[str(directory)].load(row.collection_id)
        if doc.source_document_id != row.source_document_id or doc.text_sha256 != row.text_sha256 or doc.text != row.text:
            raise ValueError("Document identity/text changed")
        documents[doc.source_document_id] = doc
    return cfg, base, registry, articles, held, documents


def execute(args):
    from pfe import Extractor, ExtractionLimits
    from pfe.extraction.schemas import ENVELOPES
    from pfe.extraction.validation import adjudicate_fact
    from pfe.data.graph import EntityRegistry, build_graph_history, statements_frame
    from pfe.data.events import build_event_history, events_asof
    cfg, base, registry, articles, held, documents = inputs()
    reviews = json.loads(REVIEWS.read_bytes())
    prepared, aliases = reviewed_records(articles, documents, reviews)
    if args.check: return dict(status="exact_reviews_validated", articles=len(articles), new_facts=len(prepared), tasks=dict(Counter(r["task"] for r in prepared)))
    files_in = [CONFIG, REVIEWS, PREPARED / "manifest.json", registry / "manifest.json", base / "manifest.json"]
    code = [Path(__file__), MODULE]
    fingerprint = digest(sealed_code([*files_in, *code], style="relative"))[:16]
    output = DATABASE / "snapshots" / fingerprint
    with locked(DATABASE):
        recipe(output, files_in, resume=args.resume, code_paths=code)
        if (output / "manifest.json").exists():
            verify_files(output); activate(output, completed_resume=True)
            return json.loads((output / "report.json").read_bytes())
        facts = json.loads((base / "facts.json").read_bytes())
        extractor = Extractor(output / "extraction_cache", limits=ExtractionLimits(max_requests=512, max_total_bytes=536870912))
        annotations, new_routes, extra = [], [], []
        for item in prepared:
            document = documents[item["source_document_id"]]
            response = extractor.import_response(document, item["task"], {ENVELOPES[item["task"]]: [item["record"]]}, author=reviews["reviewer"])
            if response.rejected or not response.complete or len(response.accepted) != 1:
                raise ValueError("PFE refused an explicitly reviewed response")
            fact = response.accepted[0]; path = output / "reviews" / (digest(fact["fact_id"]) + ".json")
            note = reviews["review_notes"] + " " + item["note"]
            if path.exists():
                reviewed = json.loads(path.read_bytes())
                if adjudicate_fact(fact, approved=True, reviewer=reviews["reviewer"], reviewed_at=reviewed["reviewed_at"], notes=note, document=document) != reviewed:
                    raise ValueError("Changed persisted source review")
            else:
                reviewed = adjudicate_fact(fact, approved=True, reviewer=reviews["reviewer"], reviewed_at=now(), notes=note, document=document)
                atomic_json(path, reviewed)
            extra.extend([fact, reviewed])
            annotations.append(dict(fact_id=fact["fact_id"], article_id=item["article_id"], independently_reviewed=False,
                review_scope="Only explicitly populated fields in exact source excerpt", reviewed_at=reviewed["reviewed_at"]))
            record = item["record"]
            entity_names = record.get("entities_involved") or [] if item["task"] == "D" else [record.get("source_company"), record.get("related_entity")] if item["task"] == "A" else [record.get("company")]
            for alias in entity_names:
                if alias not in aliases: raise ValueError("Reviewed alias absent from source registry")
                new_routes.append(dict(article_id=item["article_id"], entity_id=aliases[alias], available_at=reviewed["available_at"],
                    association_basis="Named assistant review of literal source company; NOT raw AI route", source_document_id=document.source_document_id))
        facts.extend(extra)
        existing_aliases = pd.read_parquet(base / "aliases.parquet")
        additions = pd.DataFrame([dict(alias=a, entity_id=e, node_type="company", available_at=now(), ingested_at=now(),
            availability_basis="unknown", point_in_time=False) for a, e in aliases.items()])
        entities = EntityRegistry(pd.concat([existing_aliases, additions], ignore_index=True))
        graph = build_graph_history(facts, entities); events = build_event_history(facts, entities,
            event_ids=json.loads((base / "event_ids.json").read_bytes()))
        if len(graph.issues) or len(events.issues): raise ValueError("Unresolved verified fact entity")
        if len(events_asof(events, "2026-10-13T23:59:59Z").events): raise ValueError("Historical knowledge leakage")
        routes = pd.concat([pd.read_parquet(base / "article_entity_links.parquet"), pd.DataFrame(new_routes)], ignore_index=True)
        routes = routes.sort_values("available_at").drop_duplicates(["article_id", "entity_id"], keep="first")
        # Article receipt is not company-attribution knowledge: retain the route's later review time.
        validate_articles(articles, routes)
        traded = pd.read_parquet(ECONOMIC / "instruments.parquet")
        traded = traded.loc[traded.hourly_available, ["ticker", "issuer_id"]]
        ticker_routes = routes.merge(traded, left_on="entity_id", right_on="issuer_id", how="inner")
        candidates = pd.read_parquet(registry / "candidates.parquet")
        candidate_sources = pd.read_parquet(registry / "candidate_sources.parquet")
        known_urls = set(articles.url)
        raw = ROOT / cfg["raw"]; capture = json.loads((raw / "report.json").read_bytes())
        captures = {r["url"]: r["status"] for r in capture["records"]}
        source_inventory = pd.read_parquet(registry / "sources.parquet")
        source_inventory["capture_status"] = source_inventory.url.map(captures).fillna("not_selected_in_initial_batch")
        source_inventory["publication_qualified"] = source_inventory.url.isin(known_urls)
        source_inventory["registered_at"] = candidates.registered_at.iloc[0]
        source_inventory["available_at"] = now()
        source_sets = candidate_sources.groupby("candidate_id").url.agg(list).to_dict()
        candidate_review = candidates[["candidate_id", "registered_at", "feature_eligible"]].copy()
        candidate_review["available_at"] = now()
        candidate_review["review_status"] = ["source_qualified_claim_pending" if any(u in known_urls for u in source_sets.get(c, [])) else
            "source_captured_claim_pending" if any(captures.get(u) == "captured" for u in source_sets.get(c, [])) else
            "pending_primary_source_review" for c in candidate_review.candidate_id]
        # No candidate is auto-approved merely because its source was captured or its quote occurred.
        qualification = pd.DataFrame(reviews["source_qualification_notes"])
        qualification["available_at"] = now()
        article_notes = articles.copy()
        for finding in reviews["source_qualification_notes"]:
            selected = article_notes.url.eq(finding["url"])
            article_notes.loc[selected, "publication_role_review_note"] = finding["retained_article_day_role"]
        coverage = traded.rename(columns={"issuer_id": "entity_id"}).copy()
        coverage["observed_articles"] = coverage.ticker.map(ticker_routes.groupby("ticker").article_id.nunique()).fillna(0).astype(int)
        coverage["coverage_status"] = "unknown"
        coverage["full_year_news_coverage"] = False
        flat_facts = pd.DataFrame([{**{k: v for k, v in f.items() if k != "record"}, "record_json": json.dumps(f["record"], ensure_ascii=False)} for f in facts])
        tables = dict(articles=article_notes, held_articles=held, source_documents=pd.read_parquet(PREPARED / "source_documents.parquet"),
            article_entity_links=routes, article_ticker_links=ticker_routes, facts=flat_facts,
            fact_annotations=pd.concat([pd.read_parquet(base / "fact_annotations.parquet"), pd.DataFrame(annotations)], ignore_index=True),
            aliases=entities.frame, events=events.events, event_entity_links=events.links, graph_nodes=graph.nodes, graph_edges=graph.edges,
            statements=statements_frame(facts, entities), candidates=candidates, candidate_sources=candidate_sources,
            candidate_tickers=pd.read_parquet(registry / "candidate_tickers.parquet"), candidate_review=candidate_review,
            source_inventory=source_inventory, document_inventory=pd.read_parquet(PREPARED / "source_inventory.parquet"),
            source_qualification_notes=qualification, ticker_coverage=coverage,
            monthly_ticker_coverage=monthly_coverage(articles, ticker_routes, traded.assign(hourly_available=True)),
            finbert_inputs=article_notes.loc[article_notes.finbert_input_eligible.fillna(False), ["article_id", "source_document_id", "url", "finbert_text", "published_date", "published_at", "publication_precision", "available_at"]])
        manifest = []
        for name, frame in tables.items():
            path = output / (name + ".parquet"); atomic_parquet(frame, path)
            manifest.append(dict(path=path.name, sha256=sha256(path), rows=len(frame)))
        atomic_json(output / "facts.json", facts)
        approved = [f for f in facts if f["review_status"] == "approved"]
        report = dict(status="published_with_explicit_candidate_quarantine", articles=len(articles), new_articles=len(articles) - 44,
            held_articles=len(held), accepted_facts=len(approved), new_facts=len(prepared),
            facts_by_task=dict(Counter(f["task"] for f in approved)), distinct_events=int(events_asof(events, now()).events.event_id.nunique()),
            candidates=len(candidates), candidates_feature_eligible=0, source_urls=len(source_inventory),
            source_capture_outcomes=capture["outcomes"], capture_budget=capture["budget"],
            traded_tickers_with_verified_article_routes=int(coverage.observed_articles.gt(0).sum()),
            exact_publication_times=int(articles.published_at.notna().sum()), day_only=int(articles.published_at.isna().sum()),
            candidate_review_states=candidate_review.review_status.value_counts().to_dict(),
            historical_pit_certified=False, independently_reviewed=False, full_year_news_coverage=False,
            finbert_scores_created=False, historical_features_created=False, snapshot=output.relative_to(DATABASE).as_posix())
        atomic_json(output / "report.json", report)
        for name in ("facts.json", "report.json"):
            manifest.append(dict(path=name, sha256=sha256(output / name)))
        for name in ("reviews", "extraction_cache"):
            for path in sorted((output / name).rglob("*")):
                if path.name in (".lock", ".writer.lock") or path.name.startswith(".tmp-"):
                    continue  # coordination/temporary files are not immutable evidence
                if path.is_file(): manifest.append(dict(path=path.relative_to(output).as_posix(), sha256=sha256(path)))
        atomic_json(output / "manifest.json", manifest)
        verify_files(output)
        activate(output)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--resume", action="store_true"); parser.add_argument("--check", action="store_true")
    args = parser.parse_args(); initialize(ROOT / ".cache/PFE"); print(json.dumps(execute(args), indent=2))
