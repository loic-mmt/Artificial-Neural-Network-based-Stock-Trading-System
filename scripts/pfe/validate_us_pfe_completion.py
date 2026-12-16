"""Read-only sidecar/recipe audit with a separate final validation receipt."""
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
from scripts.pfe.us_pfe_completion_common import ROOT,OUTPUT,BASE,initialize,sha256,read_verified,now,atomic_json

BLOCKS=('local/macro','local/references','local/daily','public/market','public/politics',
    'graphs/publication_proxy','pagerank/publication_proxy','sec_sparse_v2/publication_proxy','intrabar/publication_proxy')


def validate_recipes(directory):
    recipe_path=Path(directory)/'recipe.json'
    if not recipe_path.exists():return
    saved=json.loads(recipe_path.read_text(encoding='utf-8'))
    for entries in (saved['inputs'],saved['code']):
        for name,expected in entries.items():
            if sealed_sha256(name)!=expected:raise ValueError('Changed pinned recipe dependency: '+name)


def validate_blocks(root,selected=BLOCKS):
    import numpy as np
    import pandas as pd
    reports={};keys={}
    for block in selected:
        directory=Path(root)/block
        receipts=sorted((directory/'receipts').glob('*.json'))
        if not receipts:reports[block]=dict(status='pending');continue
        count=0
        for path in receipts:
            saved=json.loads(path.read_text(encoding='utf-8'))
            frame=read_verified(directory,saved)
            if len(frame)!=saved['rows'] or frame.duplicated(['timestamp','ticker']).any():raise ValueError('Invalid feature keys')
            if not frame.structural_bar_close.eq(frame.timestamp+pd.Timedelta('1h')).all():raise ValueError('Invalid structural clock')
            if np.isinf(frame[saved['columns']].to_numpy(float)).any():raise ValueError('Infinite feature')
            if saved['ticker']!='GLOBAL':
                ticker=saved['ticker']
                if ticker not in keys:
                    original=json.loads((BASE/'receipts'/(ticker+'.json')).read_text())
                    keys[ticker]=read_verified(BASE,original,columns=['timestamp','ticker','structural_bar_close'])
                pd.testing.assert_frame_equal(frame[keys[ticker].columns],keys[ticker])
            for column in saved['columns']:
                if 'point_in_time' in column and not ('.mask.' in column or column.startswith('mask.')):
                    observed=frame[column].dropna()
                    if not observed.eq(0).all():raise ValueError('Unexpected historical PIT assertion')
            count+=len(frame)
        reports[block]=dict(status='validated_completed_receipts',tickers=len(receipts),rows=count,columns=len(saved['columns']))
    return reports


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    from scripts.pfe.graph.validate_us_economic_gnn import FROZEN
    for name,expected in FROZEN.items():
        if sealed_sha256(ROOT/name)!=expected:raise ValueError('Frozen collector changed: '+name)
    for name in ('local','public','graphs','pagerank','sec_sparse_v2','intrabar'):
        validate_recipes(Path(args.output_dir)/name)
    report=dict(validated_at=now(),frozen_scripts_verified=len(FROZEN),blocks=validate_blocks(args.output_dir),
        point_in_time=False,scope='Completed receipts only; active minute collection is NOT declared complete')
    atomic_json(Path(args.output_dir)/'validation.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
