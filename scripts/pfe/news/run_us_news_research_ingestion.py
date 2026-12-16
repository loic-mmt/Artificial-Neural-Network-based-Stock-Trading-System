"""Resume the fixed, bounded news-ingestion batch; never expand it implicitly."""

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
from scripts.pfe.us_pfe_completion_common import ROOT, initialize
import scripts.pfe.news.register_us_news_research as registration
import scripts.pfe.news.prepare_us_news_research as preparation
import scripts.pfe.news.build_us_news_research_database as publication


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "register", "collect", "prepare", "publish"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv); args.check = False
    initialize(ROOT / ".cache/PFE")
    for name, action in [("register", registration.register), ("collect", registration.collect),
                         ("prepare", preparation.execute), ("publish", publication.execute)]:
        if args.stage in ("all", name):
            result = action(args)
            print(json.dumps(dict(stage=name, **{k: v for k, v in result.items() if k != "records"}), indent=2))


if __name__ == "__main__": main()
