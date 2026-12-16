"""Merge captured news and import assistant-reviewed PFE A/C/D responses offline."""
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
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import (
    ROOT, ECONOMIC, initialize, now, locked, recipe, digest, sha256, atomic_json, atomic_parquet,
)
from trading_system.data import economic_gnn as eg
from trading_system.data.pfe_news_extractions import extraction_record, validate_articles, monthly_coverage

CONFIG = ROOT / "configs/data/archive/us_pfe_news_extractions_v1.json"
OUTPUT = ROOT / "data/derived/pfe-news/20251014-20261014-reviewed-v2"
LOTS = (
    (ROOT / "data/derived/pfe-news/20251014-20261014-admitted-v2",
     ROOT / "data/external/pfe-news/20251014-20261014-curated-v1/documents", "raw_html"),
    (ROOT / "data/derived/pfe-news/20251014-20261014-web-excerpts-v1",
     ROOT / "data/external/pfe-news/web-excerpts-v1/documents", "web_inspected_headline_excerpt_NOT_full_article"),
)


def verify_manifest(root):
    records = json.loads((root / "manifest.json").read_bytes())
    for record in records:
        path = eg.registered_path(root, record["path"])
        if sha256(path) != record["sha256"]:
            raise ValueError("Changed registered news artifact: " + record["path"])


def load_inputs():
    import pandas as pd
    from pfe import DocumentStore

    frames, routes, documents, metadata = [], [], {}, []
    for root, store_root, kind in LOTS:
        verify_manifest(root)
        frame = pd.read_parquet(root / "articles.parquet")
        frame["capture_kind"] = kind
        frame["document_store_root"] = store_root.relative_to(ROOT).as_posix()
        frames.append(frame)
        routes.append(pd.read_parquet(root / "article_entity_links.parquet"))
        store = DocumentStore(store_root)
        for row in frame.itertuples():
            doc = store.load(row.collection_id)
            for key in ("source_document_id", "text_sha256", "raw_sha256", "source_id", "url", "received_at", "available_at"):
                if getattr(doc, key) != getattr(row, key):
                    raise ValueError("Source document provenance mismatch: " + key)
            if doc.text != row.text or doc.published_at != row.published_at:
                raise ValueError("Changed source text/publication clock")
            if row.source_id in documents:
                raise ValueError("Duplicate source ID")
            documents[row.source_id] = doc
        source = pd.read_parquet(root / "source_documents.parquet")
        source["document_store_root"] = store_root.relative_to(ROOT).as_posix()
        source["capture_kind"] = kind
        metadata.append(source)
    articles = pd.concat(frames, ignore_index=True)
    links = pd.concat(routes, ignore_index=True)
    validate_articles(articles, links)
    return articles, links, documents, pd.concat(metadata, ignore_index=True)


def prepare_items(config, articles, documents):
    items = list(config["items"])
    items += [dict(config["federal_reserve_event"], source_id=s, task="D")
              for s in articles.source_id if s.startswith("news_fomc")]
    rows = articles.set_index("source_id")
    prepared = []
    for item in items:
        if item["source_id"] not in rows.index:
            raise ValueError("Extraction references an unregistered source")
        try:
            record = extraction_record(documents[item["source_id"]], item, rows.loc[item["source_id"], "title"])
        except ValueError as error:
            raise ValueError(item["source_id"] + ": " + str(error)) from error
        prepared.append((item, record))
    return prepared


def entity_registry(prepared, at):
    from pfe.data.graph import EntityRegistry
    aliases = {}
    for item, _ in prepared:
        for alias, entity in item.get("aliases", {}).items():
            if alias in aliases and aliases[alias] != entity:
                raise ValueError("Conflicting reviewed company alias")
            aliases[alias] = entity
    return EntityRegistry([dict(alias=a, entity_id=e, node_type="company", available_at=at, ingested_at=at,
        point_in_time=False, availability_basis="receipt",
        attribution_note="current assistant source attribution, not certified historical identity")
        for a, e in aliases.items()])


def execute(args):
    import pandas as pd
    from pfe import Extractor, ExtractionLimits
    from pfe.extraction.schemas import ENVELOPES
    from pfe.extraction.validation import adjudicate_fact
    from pfe.data.graph import build_graph_history, statements_frame
    from pfe.data.events import build_event_history, events_asof

    config = json.loads(CONFIG.read_bytes())
    articles, associations, documents, source_documents = load_inputs()
    prepared = prepare_items(config, articles, documents)
    entity_registry(prepared, now())
    # Entire hand-curated response set is checked before sealing a destination.
    if args.check:
        return dict(status="validated_offline", articles=len(articles), responses=len(prepared), network_requests=0)
    with locked(OUTPUT):
        inputs = [CONFIG, ECONOMIC / "instruments.parquet"]
        inputs += [root / "manifest.json" for root, _, _ in LOTS]
        rec = recipe(OUTPUT, inputs, resume=args.resume, code_paths=[__file__,
            ROOT / "src/trading_system/data/pfe_news_extractions.py", ROOT / "src/trading_system/data/pfe_news.py"])
        if (OUTPUT / "manifest.json").exists():
            verify_manifest(OUTPUT)
            return json.loads((OUTPUT / "report.json").read_bytes())
        articles["original_title"] = articles.title
        articles["title_review_basis"] = "original captured title"
        for source_id, title in config.get("title_overrides", {}).items():
            if title not in documents[source_id].text:
                raise ValueError("Headline override absent from source body")
            selected = articles.source_id.eq(source_id)
            articles.loc[selected, "title"] = title
            articles.loc[selected, "finbert_text"] = title
            articles.loc[selected, "title_review_basis"] = "literal source body headline; original title preserved"
        extractor = Extractor(OUTPUT / "extraction_cache", limits=ExtractionLimits(
            max_requests=96, max_total_bytes=134217728))
        facts, rejected, runs, metadata, event_ids = [], [], [], [], {}
        registry = entity_registry(prepared, rec["captured_at"])
        for item, record in prepared:
            doc = documents[item["source_id"]]
            response = extractor.import_response(doc, item["task"], {ENVELOPES[item["task"]]: [record]},
                author=config["extractor"])
            rejected.extend(response.rejected)
            runs.extend(response.runs)
            for fact in response.accepted:
                # A persisted review is reused, rather than moving its first knowledge clock.
                path = OUTPUT / "reviews" / (digest(fact["fact_id"]) + ".json")
                if path.exists():
                    reviewed = json.loads(path.read_bytes())
                    checked = adjudicate_fact(fact, approved=True, reviewer=config["extractor"],
                        reviewed_at=reviewed["reviewed_at"], notes=reviewed["review_notes"], document=doc)
                    if reviewed != checked:
                        raise ValueError("Changed persisted review")
                else:
                    reviewed = adjudicate_fact(fact, approved=True, reviewer=config["extractor"],
                        reviewed_at=now(), notes=config["review_notes"] + " " + item.get("note", ""), document=doc)
                    atomic_json(path, reviewed)
                facts.extend([fact, reviewed])
                metadata.append(dict(fact_id=fact["fact_id"], article_id=articles.loc[
                    articles.source_id.eq(item["source_id"]), "article_id"].iloc[0],
                    subtype=item.get("subtype"), independently_reviewed=False,
                    extractor=config["extractor"], review_scope="assistant review of explicit populated fields only"))
                if item.get("event_key"):
                    event_ids[fact["fact_id"]] = "event:" + item["event_key"]
        if rejected or not all(run["complete"] for run in runs):
            atomic_json(OUTPUT / "extraction_rejections.json", rejected)
            raise ValueError("PFE rejected an extraction; no completed database published")
        graph = build_graph_history(facts, registry, require_review=True)
        events = build_event_history(facts, registry, require_review=True, event_ids=event_ids)
        statements = statements_frame(facts, registry, require_review=True)
        current = events_asof(events, now())
        historic = events_asof(events, "2026-10-13T23:59:59Z")
        if len(historic.events) or len(historic.links):
            raise ValueError("Newly collected evidence leaked into historical decisions")
        if len(graph.issues) or len(events.issues):
            raise ValueError("Unresolved fact entity; inspect the explicit alias inventory")
        # Retain all independent article proofs, even when one shared event is counted once.
        macro = events.events.merge(articles[["source_document_id", "article_id"]], on="source_document_id")
        macro = macro.merge(associations.loc[associations.entity_id.str.startswith("factor:"),
            ["article_id", "entity_id", "available_at"]].rename(columns={"available_at": "route_available_at"}), on="article_id")
        macro["available_at"] = [max(a, b) for a, b in zip(macro.available_at, macro.route_available_at)]
        instruments = pd.read_parquet(ECONOMIC / "instruments.parquet")
        traded = instruments.loc[instruments.hourly_available, ["ticker", "issuer_id"]].drop_duplicates()
        ticker_links = associations.merge(traded, left_on="entity_id", right_on="issuer_id", how="inner")
        coverage = traded.rename(columns={"issuer_id": "entity_id"}).copy()
        counts = ticker_links.groupby("ticker").article_id.nunique()
        coverage["observed_articles"] = coverage.ticker.map(counts).fillna(0).astype(int)
        coverage["coverage_status"] = "unknown"
        coverage["full_year_news_coverage"] = False
        fact_rows = [{**{k: v for k, v in fact.items() if k != "record"},
                      "record_json": json.dumps(fact["record"], ensure_ascii=False)} for fact in facts]
        tables = dict(articles=articles, article_entity_links=associations, article_ticker_links=ticker_links,
            source_documents=source_documents, ticker_coverage=coverage,
            monthly_ticker_coverage=monthly_coverage(articles, ticker_links, instruments),
            facts=pd.DataFrame(fact_rows), fact_annotations=pd.DataFrame(metadata), aliases=registry.frame,
            events=events.events, event_entity_links=events.links, event_issues=events.issues,
            macro_event_routes=macro, graph_nodes=graph.nodes, graph_edges=graph.edges,
            graph_issues=graph.issues, statements=statements,
            finbert_inputs=articles[["article_id", "source_document_id", "url", "finbert_text", "finbert_text_kind",
                "published_date", "published_at", "publication_precision", "received_at", "available_at", "capture_kind"]])
        files = []
        for name, table in tables.items():
            path = OUTPUT / (name + ".parquet")
            atomic_parquet(table, path)
            files.append(dict(path=path.name, sha256=sha256(path), rows=len(table)))
        atomic_json(OUTPUT / "facts.json", facts)
        atomic_json(OUTPUT / "extraction_runs.json", runs)
        atomic_json(OUTPUT / "event_ids.json", event_ids)
        approved = [f for f in facts if f["review_status"] == "approved"]
        report = dict(status="curated_partial_assistant_extraction", articles=len(articles),
            full_html_articles=int(articles.capture_kind.eq("raw_html").sum()),
            headline_excerpts=int(articles.capture_kind.ne("raw_html").sum()),
            traded_tickers=len(coverage), traded_tickers_with_articles=int(coverage.observed_articles.gt(0).sum()),
            exact_reported_timestamps=int(articles.published_at.notna().sum()),
            day_precision_only=int(articles.published_at.isna().sum()),
            accepted_facts=len(approved), facts_by_task=pd.Series([f["task"] for f in approved]).value_counts().to_dict(),
            distinct_events=len(current.events), macro_event_routes=int(macro.event_id.nunique()),
            macro_event_route_versions=len(macro),
            historical_events_before_collection=len(historic.events),
            independently_reviewed=False, historical_pit_certified=False, full_year_news_coverage=False,
            finbert_scores_created=False, historical_features_created=False, network_requests=0,
            first_publication_day=articles.published_date.min(), last_publication_day=articles.published_date.max(),
            recipes_from=[root.relative_to(ROOT).as_posix() for root, _, _ in LOTS], recipe_sha256=digest(rec))
        atomic_json(OUTPUT / "report.json", report)
        for name in ("facts.json", "extraction_runs.json", "event_ids.json", "report.json"):
            files.append(dict(path=name, sha256=sha256(OUTPUT / name)))
        for root in (OUTPUT / "reviews", OUTPUT / "extraction_cache"):
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    files.append(dict(path=path.relative_to(OUTPUT).as_posix(), sha256=sha256(path)))
        atomic_json(OUTPUT / "manifest.json", files)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate all citations without writing a destination")
    arguments = parser.parse_args()
    initialize(ROOT / ".cache/PFE")
    print(json.dumps(execute(arguments), indent=2))
