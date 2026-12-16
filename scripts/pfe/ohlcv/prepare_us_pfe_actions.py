"""Offline row-level action normalization; missing currency/amount stays quarantined."""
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
from scripts.pfe.us_pfe_completion_common import ROOT,RAW,initialize,locked,recipe,digest,sha256,atomic_json,atomic_parquet
from scripts.pfe.ohlcv.run_us_pfe_actions import MAPS


def normalize_page(rows,kind,request,received):
    import pandas as pd
    from pfe.data.corporate_actions import adapt_lse_actions
    frames=[];bad=[]
    for row in rows:
        try:
            frames.append(adapt_lse_actions([row],action_type=kind,entity_id=request['entity_id'],
                instrument_id=request['instrument_id'],received_at=received,field_map=MAPS[kind],
                ratio_convention='new_per_old',dividend_basis='unknown',expected_symbol=request['symbol']))
        except (ValueError,TypeError) as error:
            bad.append(dict(kind=kind,source_row=row,reason=str(error),error_type=type(error).__name__))
    if not frames:
        frames=[adapt_lse_actions([],action_type=kind,entity_id=request['entity_id'],
            instrument_id=request['instrument_id'],received_at=received,field_map=MAPS[kind],
            ratio_convention='new_per_old',dividend_basis='unknown',expected_symbol=request['symbol'])]
    return pd.concat(frames,ignore_index=True),bad


def execute(args):
    import pandas as pd
    from pfe.data.storage import RawStore
    source=Path(args.raw_dir)/'actions_v2';output=Path(args.raw_dir)/'actions_prepared'
    if (source/'.writer.lock').exists():raise ValueError('Action capture still active')
    manifests=sorted((source/'raw').glob('*/manifest.json'))
    with locked(output):
        rec=recipe(output,[source/'report.json',*manifests],resume=args.resume,
            code_paths=[__file__,ROOT/'scripts/pfe/ohlcv/run_us_pfe_actions.py',ROOT/'scripts/pfe/us_pfe_completion_common.py'])
        store=RawStore(source/'raw',max_page_bytes=1048576);records={}
        for path in manifests:
            saved=store.manifest(path.parent.name);request=saved['request'];frames=[];bad=[]
            for kind in ('split','dividend'):
                page=json.loads(store.read_page(path.parent.name,kind))
                frame,rejected=normalize_page(page['response'],kind,request,page['received_at'])
                frames.append(frame);bad.extend(rejected)
            frame=pd.concat(frames,ignore_index=True)
            ticker=request['instrument_id'].split(':',1)[1]
            target=output/'normalized'/(ticker+'.parquet');atomic_parquet(frame,target)
            atomic_json(output/'quarantine'/(ticker+'.json'),bad)
            records[ticker]=dict(status='partial' if bad else 'ready',rows=len(frame),
                rejected_rows=len(bad),path=target.relative_to(output).as_posix(),sha256=sha256(target),
                collection_id=path.parent.name)
        result=dict(status='complete_with_unknown_fields' if len(records)==142 else 'partial',
            recipe_sha256=digest(rec),records=records,captured_tickers=len(records),
            normalized_rows=sum(r['rows'] for r in records.values()),
            quarantined_rows=sum(r['rejected_rows'] for r in records.values()),
            point_in_time=False,network_requests=0,historical_adjusted_returns_created=False,
            reason='No invented currency, share basis or historical publication; original pages preserved')
        atomic_json(output/'report.json',result);return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,default=RAW);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    result=execute(args);print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))


if __name__=='__main__':main()
