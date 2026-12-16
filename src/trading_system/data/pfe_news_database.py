"""Versioned news database: verified facts and quarantined AI candidates never mix."""
from __future__ import annotations
import json
from pathlib import Path
import re
import pandas as pd

from .news_research_ingestion import verify_files, digest_file


def exact_excerpt(text, quote):
    """Only whitespace equivalence is allowed; return original characters/offsets."""
    if quote in text:
        return quote
    match = re.search(r"\s+".join(re.escape(token) for token in quote.split()), text)
    if not match:
        raise ValueError("Reviewed quote absent from original source")
    return match[0]


def reviewed_records(articles, documents, config):
    from pfe.extraction.schemas import ENVELOPES, extraction_schema
    from pfe.extraction.validation import validate_fact
    prepared, aliases = [], {}

    def find(prefix):
        selected = articles.loc[articles.source_id.str.startswith("research:" + prefix)]
        if len(selected) != 1:
            raise ValueError("Reviewed source prefix is not unique/admitted: " + prefix)
        return selected.iloc[0]

    def append(row, task, quote, fields, note):
        document = documents[row.source_document_id]
        literal = exact_excerpt(document.text, quote)
        if not literal.strip() or len(literal.split()) > 25:
            raise ValueError("Review requires a short exact source excerpt")
        record = dict.fromkeys(extraction_schema(task)["properties"][ENVELOPES[task]]["items"]["properties"])
        record.update(fields, evidence_quote=literal, source_document_id=document.source_document_id)
        if task == "D": record["first_known_publication_time"] = document.published_at
        checked = validate_fact(task, record, document)
        prepared.append(dict(task=task, record=record, source_document_id=row.source_document_id,
            article_id=row.article_id, source_id=row.source_id, note=note, fact_id=checked["fact_id"]))

    for review in config["document_reviews"]:
        declared = {review["alias"]: review["entity_id"], **review.get("aliases", {})}
        for alias, entity in declared.items():
            if alias in aliases and aliases[alias] != entity:
                raise ValueError("Conflicting reviewed entity alias")
            aliases[alias] = entity
        for prefix in review["prefixes"]:
            row = find(prefix)
            tokens = list(re.finditer(r"\S+", row.title))
            quote = review.get("quote", row.title[:tokens[min(24, len(tokens) - 1)].end()])
            append(row, "D", quote, dict(event_type=review.get("event_type", "earnings"),
                event_status=review.get("event_status", "confirmed"), entities_involved=list(declared)),
                "Original source title reviewed; no magnitude, geography or mechanism inferred")
    for item in config["extra_facts"]:
        append(find(item["prefix"]), item["task"], item["quote"], item["fields"], item.get("note", "Populated fields reviewed in quoted source"))
    return prepared, aliases


def load_news_database(root, *, include_candidates=False, decision_at=None, verify_evidence=False):
    """Actual knowledge-clock view. Candidates require explicit opt-in, never facts."""
    root = Path(root).resolve()
    if (root / "database.json").exists():
        pointer = json.loads((root / "database.json").read_bytes())
        selected = (root / pointer["snapshot"]).resolve()
        if not selected.is_relative_to(root) or digest_file(selected / "manifest.json") != pointer["manifest_sha256"]:
            raise ValueError("Changed or escaping news database pointer")
        root = selected
    if verify_evidence: verify_files(root)
    registered = {r["path"]: r for r in json.loads((root / "manifest.json").read_bytes())}
    available = set(registered)
    names = ["articles", "article_entity_links", "article_ticker_links", "facts", "events", "event_entity_links",
        "statements", "graph_nodes", "graph_edges", "source_qualification_notes"]
    if include_candidates: names += ["candidates", "candidate_review", "candidate_sources", "source_inventory"]
    cutoff = pd.Timestamp(decision_at) if decision_at is not None else pd.Timestamp.now(tz="UTC")
    if cutoff.tz is None: raise ValueError("News decision requires an aware timestamp")
    result = {}
    for name in names:
        if name + ".parquet" not in available: continue
        relative = name + ".parquet"
        table = (root / relative).resolve()
        if not table.is_relative_to(root) or digest_file(table) != registered[relative]["sha256"]:
            raise ValueError("Changed registered news table")
        frame = pd.read_parquet(table)
        if "available_at" in frame:
            frame = frame.loc[pd.to_datetime(frame.available_at, utc=True, format="mixed") <= cutoff].copy()
        elif "registered_at" in frame:
            frame = frame.loc[pd.to_datetime(frame.registered_at, utc=True, format="mixed") <= cutoff].copy()
        if "review_status" in frame and name not in ("candidate_review", "candidates"):
            if "fact_id" in frame:
                keys = ["fact_id", "edge_id"] if name == "graph_edges" else ["fact_id"]
                frame = frame.sort_values("available_at").drop_duplicates(keys, keep="last")
            frame = frame.loc[frame.review_status.eq("approved")]
        if "active" in frame: frame = frame.loc[frame.active]
        result[name] = frame.reset_index(drop=True)
    if "articles" in result:
        ids = set(result["articles"].article_id)
        for name in ("article_entity_links", "article_ticker_links"):
            if name in result: result[name] = result[name].loc[result[name].article_id.isin(ids)].reset_index(drop=True)
    if "events" in result and "event_entity_links" in result:
        versions = set(result["events"].event_version_id)
        result["event_entity_links"] = result["event_entity_links"].loc[
            result["event_entity_links"].event_version_id.isin(versions)].reset_index(drop=True)
    if include_candidates and "candidates" in result:
        ids = set(result["candidates"].candidate_id)
        for name in ("candidate_review", "candidate_sources"):
            if name in result:
                result[name] = result[name].loc[result[name].candidate_id.isin(ids)].reset_index(drop=True)
    if include_candidates and "candidates" in result and result["candidates"].feature_eligible.any():
        raise ValueError("Unreviewed AI candidates cannot become feature-eligible rows")
    return result
