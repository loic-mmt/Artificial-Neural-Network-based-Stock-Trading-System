"""Qualify explicitly reviewed headers, preserving original source wording."""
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

from scripts.pfe.us_pfe_completion_common import ROOT, initialize, atomic_json, sha256
from trading_system.data.pfe_news_database import exact_excerpt
from trading_system.data.pfe_news import extract_publication
from trading_system.data.news_review_headers import reviewed_numeric_day
import scripts.pfe.news.review_us_news_remaining as batch
import scripts.pfe.news.prepare_us_news_research as preparation


def execute(args):
    from pfe.data.documents import parse_document, DocumentLimits
    checkpoint = batch.checked_checkpoint(args.checkpoint)
    rules = json.loads(Path(args.reviews).read_bytes())
    rows = json.loads((checkpoint / "raw/report.json").read_bytes())["records"]
    titles = {}
    limits = DocumentLimits(max_document_bytes=2097152, max_text_bytes=1048576)
    for finding in rules.get("title_reviews", []):
        selected = [r for r in rows if r["source_id"].startswith("research:" + finding["prefix"]) and r["status"] == "captured"]
        if len(selected) != 1:
            raise ValueError("Reviewed heading source is not unique")
        row = selected[0]
        path = checkpoint / "raw" / row["path"]
        if sha256(path) != row["sha256"]:
            raise ValueError("Changed source heading evidence")
        text, _ = parse_document(path.read_bytes(), "text/html", limits=limits)
        titles[row["url"]] = exact_excerpt(text, finding["quote"])
    resolved = json.loads((checkpoint / "publication_reviews.json").read_bytes())
    for finding in rules.get("publication_reviews", []):
        if not finding.get("publication_format"):
            continue
        row = next(r for r in rows if r["source_id"].startswith("research:" + finding["prefix"]))
        resolved["sources"][row["url"]]["publication_format"] = finding["publication_format"]
    resolved.update(reviewed_titles=titles, source_reviews_sha256=sha256(args.reviews), adapter_sha256=sealed_sha256(Path(__file__)),
                    numeric_header_adapter_sha256=sha256(ROOT / "src/trading_system/data/news_review_headers.py"))
    target = checkpoint / "resolved-publications.json"
    if target.exists():
        if json.loads(target.read_bytes()) != resolved:
            raise ValueError("Changed resolved publication/header reviews")
    else:
        atomic_json(target, resolved)
    original = preparation.publication_metadata

    def qualified(body, text, url, review=None):
        try:
            meta = original(body, text, url, review)
        except ValueError as error:
            if not review or str(error) != "Reviewed publication day not supported by its header":
                raise
            day = reviewed_numeric_day(review, text)
            meta = extract_publication(body, text, source_url=url)
            if meta["publication_issues"] or meta["published_date"]:
                raise ValueError("Numeric fallback cannot replace existing/conflicting publication metadata")
            if not meta["title"] or meta["title"].strip().lower() in ("site maintenance", "access denied"):
                raise ValueError("Numeric fallback cannot admit a blocked page")
            meta.update(published_date=day, published_at=None, publication_precision="day",
                        publication_basis="Explicit assistant review of original US MM/DD/YYYY publication header; no clock inferred",
                        qualification_notes=["Numeric source format and literal header explicitly reviewed"])
        if review and review["published_date"] != meta["published_date"]:
            raise ValueError("Reviewed publication header conflicts with metadata")
        if url in titles:
            previous = meta["title"]
            meta["title"] = titles[url]
            meta["qualification_notes"].append("Original source body heading explicitly reviewed; metadata title was " + previous)
        return meta

    preparation.CONFIG = checkpoint / "config.json"
    preparation.REVIEWS = target
    preparation.OUTPUT = checkpoint / "prepared"
    preparation.publication_metadata = qualified
    try:
        return preparation.execute(args)
    finally:
        preparation.publication_metadata = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reviews", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); initialize(ROOT / ".cache/PFE")
    print(json.dumps(execute(args), indent=2))
