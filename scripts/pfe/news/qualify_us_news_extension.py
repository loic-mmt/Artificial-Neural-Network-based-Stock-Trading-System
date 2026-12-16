"""Apply explicitly reviewed visible publication headers to a frozen checkpoint."""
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

from scripts.pfe.us_pfe_completion_common import ROOT, initialize, atomic_json, sha256, locked
from trading_system.data.news_research_ingestion import verify_files
from trading_system.data.pfe_news_database import exact_excerpt


def execute(args):
    import scripts.pfe.news.prepare_us_news_research as preparation
    from pfe.data.documents import parse_document, DocumentLimits

    checkpoint = (ROOT / args.checkpoint).resolve()
    if not checkpoint.is_relative_to(ROOT / "data/derived/pfe-news/20251014-20261014-research-v2/checkpoints"):
        raise ValueError("Checkpoint outside extension root")
    verify_files(checkpoint)
    config_path = Path(args.publication_reviews).resolve()
    rules = json.loads(config_path.read_bytes())
    raw = checkpoint / "raw"
    records = json.loads((raw / "report.json").read_bytes())["records"]
    sources = {}
    limits = DocumentLimits(max_document_bytes=2097152, max_text_bytes=1048576)
    for rule in rules["sources"]:
        matches = [r for r in records if r["source_id"].startswith("research:" + rule["prefix"])]
        if len(matches) != 1 or matches[0]["status"] != "captured":
            raise ValueError("Reviewed publication source not uniquely captured: " + rule["prefix"])
        row = matches[0]
        path = raw / row["path"]
        if sha256(path) != row["sha256"]:
            raise ValueError("Changed source publication evidence")
        text, _ = parse_document(path.read_bytes(), "text/html", limits=limits)
        literal = exact_excerpt(text, rule["publication_quote"])
        sources[row["url"]] = dict(published_date=rule["published_date"], publication_quote=literal)
    output = checkpoint / "reviewed-publications"
    expected = dict(schema_version=1, sources=sources, reviewed_rules_sha256=sha256(config_path),
                    qualifier_sha256=sealed_sha256(Path(__file__)), reviewer=rules["reviewer"])
    with locked(output):
        path = output / "resolved.json"
        if path.exists():
            if json.loads(path.read_bytes()) != expected:
                raise ValueError("Changed resolved publication review; choose a new checkpoint")
        else:
            atomic_json(path, expected)
    preparation.CONFIG = checkpoint / "config.json"
    preparation.REVIEWS = path
    preparation.OUTPUT = checkpoint / "prepared"
    return preparation.execute(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--publication-reviews", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    initialize(ROOT / ".cache/PFE")
    print(json.dumps(execute(args), indent=2))
