"""Typed consumer of immutable v1 captures; no HTTP or change to capture recipes.

The first preflight exposed mixed ISO second/microsecond representations in
pandas' default parser. Normalize a validation VIEW, not source metadata or clocks.
The consumer and its adapter have their own versioned recipe/output.
"""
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
import scripts.pfe.news.collect_us_pfe_news as source

OUTPUT=source.ROOT/'data/derived/pfe-news/20251014-20261014-admitted-v2'


def validate_typed(articles,associations):
    import pandas as pd
    typed=articles.copy()
    for name in ('received_at','available_at','published_at'):
        typed[name]=pd.to_datetime(typed[name],utc=True,format='mixed')
    return source.validate_news_rows_original(typed,associations)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);source.initialize(source.ROOT/'.cache/PFE')
    source.OUTPUT=OUTPUT
    source.validate_news_rows_original=source.validate_news_rows
    source.validate_news_rows=validate_typed
    old_recipe=source.recipe
    def consumer_recipe(directory,inputs,*,resume,code_paths):
        return old_recipe(directory,inputs,resume=resume,code_paths=[*code_paths,Path(__file__)])
    source.recipe=consumer_recipe
    result=source.build(args)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
