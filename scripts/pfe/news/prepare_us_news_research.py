"""Qualify captured documents and original text. Candidate claims remain unreviewed."""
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
from scripts.pfe.us_pfe_completion_common import ROOT, initialize, locked, recipe, digest, sha256, atomic_json, atomic_parquet
from trading_system.data.news_research_ingestion import verify_files
from trading_system.data.pfe_news_admission import publication_metadata

CONFIG = ROOT / "configs/data/archive/us_news_research_ingestion_v1.json"
REVIEWS = ROOT / "configs/data/archive/us_news_research_publications_v1.json"
OUTPUT = ROOT / "data/derived/pfe-news/20251014-20261014-research-v1/prepared"


def execute(args):
    import pandas as pd
    from pfe import DocumentStore, DocumentLimits, documents_frame
    from pfe.data.documents import parse_document
    cfg = json.loads(CONFIG.read_bytes()); raw = ROOT / cfg["raw"]; base = ROOT / cfg["base"]
    verify_files(raw); verify_files(base)
    with locked(OUTPUT):
        rec = recipe(OUTPUT, [CONFIG, REVIEWS, raw / "manifest.json", base / "manifest.json"], resume=args.resume,
            code_paths=[__file__, ROOT / "src/trading_system/data/pfe_news_admission.py"])
        if (OUTPUT / "manifest.json").exists():
            verify_files(OUTPUT); return json.loads((OUTPUT / "report.json").read_bytes())
        limits = DocumentLimits(max_document_bytes=2097152, max_text_bytes=1048576, max_total_bytes=1073741824, max_documents=320)
        store = DocumentStore(raw / "documents", limits=limits)
        reviews = json.loads(REVIEWS.read_bytes())["sources"]
        captures = json.loads((raw / "report.json").read_bytes())["records"]
        new, docs, states = [], [], []
        for row in captures:
            state = dict(source_id=row["source_id"], url=row["url"], capture_status=row["status"],
                candidate_ids=row["candidate_ids"], proposed_issuer_ids=row["issuer_ids"], association_status="unreviewed_AI_route")
            if row["status"] != "captured":
                state["document_status"] = row["status"]; states.append(state); continue
            try:
                path = (raw / row["path"]).resolve()
                if not path.is_relative_to(raw.resolve()) or sha256(path) != row["sha256"]:
                    raise ValueError("Changed source body")
                body = path.read_bytes(); text, _ = parse_document(body, "text/html", limits=limits)
                meta = publication_metadata(body, text, row["url"], reviews.get(row["url"]))
                doc = store.import_bytes(body, logical_id=row["url"], source_id=row["source_id"], media_type="text/html",
                    received_at=row["received_at"], published_at=meta["published_at"], url=row["url"],
                    rights="Public original source, local research; redistribution rights NOT qualified")
                docs.append(doc)
                eligible = meta["title"].strip().lower() not in ("document", "press release", "news", "home")
                new.append(dict(article_id="article:" + digest(row["url"]), url=row["url"], source_id=row["source_id"],
                    source_document_id=doc.source_document_id, collection_id=doc.collection_id, title=meta["title"],
                    original_title=meta["title"], text=doc.text, finbert_text=meta["title"] if eligible else None,
                    finbert_text_kind="original_headline_only", finbert_input_eligible=eligible,
                    text_sha256=doc.text_sha256, raw_sha256=doc.raw_sha256,
                    published_date=meta["published_date"], published_at=doc.published_at,
                    publication_precision=meta["publication_precision"], publication_basis=meta["publication_basis"],
                    publication_evidence_json=json.dumps(meta["publication_evidence"]),
                    modified_values_json=json.dumps(meta["modified_values"]),
                    publication_qualification_json=json.dumps(meta["qualification_notes"]),
                    received_at=doc.received_at, available_at=doc.available_at, historical_pit_certified=False,
                    coverage_status="unknown", selection_kind="balanced_research_sources_not_complete_news_feed",
                    capture_kind="raw_html", rights=doc.rights, document_store_root=(raw / "documents").relative_to(ROOT).as_posix()))
                state.update(document_status="publication_qualified_claims_pending", source_document_id=doc.source_document_id,
                    published_date=meta["published_date"], published_at=meta["published_at"], title=meta["title"])
            except ValueError as error:
                state.update(document_status="pending_publication_or_content_review", reason=str(error)[:220])
            states.append(state)
        old = pd.read_parquet(base / "articles.parquet")
        old["finbert_input_eligible"] = old.finbert_text.notna()
        articles = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
        if articles.url.duplicated().any() or articles.article_id.duplicated().any():
            raise ValueError("Duplicate article URL/version in snapshot")
        metadata = pd.concat([pd.read_parquet(base / "source_documents.parquet"), documents_frame(docs).assign(
            document_store_root=(raw / "documents").relative_to(ROOT).as_posix(), capture_kind="raw_html")], ignore_index=True)
        files = []
        for name, frame in dict(articles=articles, source_documents=metadata, source_inventory=pd.DataFrame(states)).items():
            path = OUTPUT / (name + ".parquet"); atomic_parquet(frame, path)
            files.append(dict(path=path.name, sha256=sha256(path), rows=len(frame)))
        report = dict(status="documents_qualified_facts_require_review", previous_articles=len(old), new_articles=len(new),
            articles=len(articles), sources=len(states), source_states=pd.DataFrame(states).document_status.value_counts().to_dict(),
            historical_pit_certified=False, coverage_status="unknown", recipe_sha256=digest(rec))
        atomic_json(OUTPUT / "report.json", report); files.append(dict(path="report.json", sha256=sha256(OUTPUT / "report.json")))
        atomic_json(OUTPUT / "manifest.json", files); return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); initialize(ROOT / ".cache/PFE"); print(json.dumps(execute(args), indent=2))
