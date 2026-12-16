"""Publish explicit extension reviews, including source-backed structured fields."""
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
import copy
import json
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import ROOT, initialize, atomic_json, sha256, digest, locked
from trading_system.data.news_research_ingestion import verify_files
import scripts.pfe.news.extend_us_news_research as extension
import scripts.pfe.news.build_us_news_research_database as publication


def structured_reviews(articles, documents, config):
    from trading_system.data.pfe_news_database import reviewed_records
    from pfe.extraction.validation import validate_fact
    prepared, aliases = reviewed_records(articles, documents, config)
    for item in prepared:
        if item["task"] != "D":
            continue
        rule = next(r for r in config["document_reviews"] if any(
            item["source_id"].startswith("research:" + p) for p in r["prefixes"]))
        fields = rule.get("fields", {})
        if not fields:
            continue
        # No evidence, identity or temporal-control override is permitted.
        permitted = {"affected_products", "affected_countries", "affected_industries", "event_magnitude", "magnitude_unit"}
        if set(fields) - permitted:
            raise ValueError("Unsupported structured review field")
        item["record"].update(fields)
        item["fact_id"] = validate_fact("D", item["record"], documents[item["source_document_id"]])["fact_id"]
        item["note"] += "; explicitly reviewed source-backed products/magnitude; no duplicate minimal event created"
    return prepared, aliases


def execute(args):
    args = copy.copy(args)
    config = json.loads(Path(args.reviews).read_bytes())
    checkpoint = (ROOT / args.checkpoint).resolve()
    if not checkpoint.is_relative_to(ROOT / extension.settings()["root"] / "checkpoints"):
        raise ValueError("Checkpoint outside extension root")
    config["source_review_config_sha256"] = sha256(args.reviews)
    config["publication_adapter_sha256"] = sealed_sha256(Path(__file__))
    output = checkpoint / "reviewed-facts" / digest(config)[:16]
    with locked(output):
        effective = output / "reviews.json"
        if effective.exists():
            if json.loads(effective.read_bytes()) != config:
                raise ValueError("Changed effective fact review")
        else:
            atomic_json(effective, config)
    args.reviews = str(effective)
    factory = publication.inputs
    reviews_factory = publication.reviewed_records

    def filtered_inputs():
        import pandas as pd
        from pfe import DocumentStore, DocumentLimits
        cfg = json.loads(publication.CONFIG.read_bytes())
        base, registry = ROOT / cfg["base"], ROOT / cfg["registry"]
        for directory in (base, registry, publication.PREPARED):
            verify_files(directory)
        articles = pd.read_parquet(publication.PREPARED / "articles.parquet")
        generic = articles.title.str.strip().str.lower().isin(["contact", "document", "home", "news"])
        held = articles.loc[generic].copy()
        articles = articles.loc[~generic].copy()
        for rule in config.get("held_sources", []):
            selected = articles.source_id.str.startswith("research:" + rule["prefix"])
            if selected.sum() != 1:
                raise ValueError("Held source prefix is not unique")
            removed = articles.loc[selected].copy()
            removed["hold_reason"] = rule["reason"]
            held = pd.concat([held, removed], ignore_index=True)
            articles = articles.loc[~selected].copy()
        stores, documents = {}, {}
        limits = DocumentLimits(max_document_bytes=2097152, max_text_bytes=1048576,
                                max_total_bytes=1073741824, max_documents=512)
        exact_checkpoint_store = (checkpoint / "raw/documents").resolve()
        legacy_root = (ROOT / "data/external/pfe-news").resolve()
        for row in articles.itertuples():
            directory = (ROOT / row.document_store_root).resolve()
            if directory != exact_checkpoint_store and not directory.is_relative_to(legacy_root):
                raise ValueError("Document store outside sealed checkpoint and legacy news roots")
            if directory not in stores:
                stores[directory] = DocumentStore(directory, limits=limits)
            document = stores[directory].load(row.collection_id)
            if (document.source_document_id != row.source_document_id or document.text_sha256 != row.text_sha256
                    or document.raw_sha256 != row.raw_sha256 or document.text != row.text):
                raise ValueError("Changed checkpoint document proof")
            documents[document.source_document_id] = document
        return cfg, base, registry, articles, held, documents

    publication.inputs = filtered_inputs
    publication.reviewed_records = structured_reviews
    try:
        return extension.publish(args)
    finally:
        publication.inputs = factory
        publication.reviewed_records = reviews_factory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reviews", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    initialize(ROOT / ".cache/PFE")
    print(json.dumps(execute(args), indent=2))
