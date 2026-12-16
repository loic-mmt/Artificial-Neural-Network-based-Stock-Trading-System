"""Versioned next batches: reuse sealed source inventories, never reapprove claims."""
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

from scripts.pfe.us_pfe_completion_common import ROOT, initialize, locked, recipe, sha256, atomic_json
from scripts.pfe.download_us_pfe_completion import atomic_bytes
from trading_system.data.news_research_ingestion import verify_files
import scripts.pfe.news.review_us_news_remaining as batch


def inherited_inventory(args):
    cfg = batch.settings()
    source = (ROOT / cfg["inventory_from"]).resolve()
    target = ROOT / cfg["root"] / "inventory"
    if not source.is_relative_to(ROOT / "data/derived/pfe-news"):
        raise ValueError("Inventory outside registered news roots")
    verify_files(source)
    with locked(target):
        recipe(target, [batch.CONFIG, source / "manifest.json"], resume=args.resume, code_paths=[__file__])
        if (target / "manifest.json").exists():
            verify_files(target)
            return json.loads((target / "report.json").read_bytes())
        files = []
        for item in json.loads((source / "manifest.json").read_bytes()):
            if item["path"] == "report.json":
                continue
            src, dst = (source / item["path"]).resolve(), (target / item["path"]).resolve()
            if not src.is_relative_to(source) or not dst.is_relative_to(target.resolve()):
                raise ValueError("Inventory entry path escape")
            atomic_bytes(dst, src.read_bytes())
            files.append(dict(item, sha256=sha256(dst)))
        report = dict(json.loads((source / "report.json").read_bytes()),
            reused_inventory=source.relative_to(ROOT).as_posix(),
            classification_scope="Inherited inventory classifications; current admission checked against configured parent separately",
            new_network_requests=0, reparsed_documents=0)
        atomic_json(target / "report.json", report)
        files.append(dict(path="report.json", sha256=sha256(target / "report.json")))
        atomic_json(target / "manifest.json", files)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("inventory", "checkpoint", "prepare", "publish"), required=True)
    parser.add_argument("--reviews")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.stage in ("checkpoint", "prepare", "publish") and not args.reviews:
        parser.error("--reviews required")
    if args.stage in ("prepare", "publish") and not args.checkpoint:
        parser.error("--checkpoint required")
    initialize(ROOT / ".cache/PFE")
    batch.CONFIG = Path(args.config).resolve()
    cfg = batch.settings()
    if cfg["orchestrator_sha256"] != sealed_sha256(Path(__file__)):
        raise ValueError("Changed versioned news batch orchestrator")
    if args.stage == "inventory":
        result = inherited_inventory(args)
    elif args.stage == "prepare":
        import scripts.pfe.news.prepare_us_news_review as prepare_us_news_review
        result = prepare_us_news_review.execute(args)
    else:
        result = getattr(batch, args.stage)(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
