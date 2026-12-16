"""Completion-stage launcher and live inventory; never launches training."""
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
import subprocess
import sys
import time
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import ROOT,RAW,OUTPUT,now,atomic_json,atomic_parquet


def load(path):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def inventory():
    import pandas as pd
    blocks={}
    for name in ('local','public','graphs','pagerank','sec_sparse_v2','intrabar'):
        report=load(OUTPUT/name/('publication_proxy/report.json' if name=='intrabar' else 'report.json'))
        blocks[name]=report if report else dict(status='pending')
        blocks[name]={k:v for k,v in blocks[name].items() if k not in ('registered_files','state_counts','canonical_instruments')}
        if 'status' not in blocks[name] and 'blocks' in blocks[name]:
            statuses=[v.get('status') for v in blocks[name]['blocks'].values() if 'status' in v]
            blocks[name]['status']='complete' if statuses and all(s=='complete' for s in statuses) else 'partial'
        lock=load(OUTPUT/name/'.writer.lock')
        if lock:
            blocks[name]['active_writer']=lock
            if not report:
                blocks[name]['status']='running'
                receipts=list((OUTPUT/name/'publication_proxy/receipts').glob('*.json'))
                blocks[name]['completed_tickers']=len(receipts);blocks[name]['expected_tickers']=142
    sources={}
    for name in ('sec','sec_vintages','actions_v2','actions_prepared'):
        report=load(RAW/name/'report.json')
        sources[name]={k:v for k,v in (report or dict(status='pending')).items() if k!='records'}
        lock=load(RAW/name/'.writer.lock')
        if lock:sources[name]['active_writer']=lock
        progress=load(RAW/name/'progress.json')
        if progress:sources[name]['progress']=progress
        if name=='sec_vintages' and not report:
            sources[name]['prepared_issuers']=len(list((RAW/name/'receipts').glob('*.json')))
    minute=ROOT/'data/external/lse/us-minute-20251014-20261014-v1'
    sources['minute']=load(minute/'progress.json') or dict(status='pending')
    sources['minute']['active_writer']=load(minute/'.writer.lock')
    sources['minute']['worker']=load(minute/'worker_status.json')
    catalog=[]
    from scripts.pfe.validate_us_pfe_completion import BLOCKS
    for block in BLOCKS:
        path=OUTPUT/block/'feature_inventory.parquet'
        if path.exists():
            frame=pd.read_parquet(path).copy();frame['block']=block
            frame['point_in_time_certified']=False
            catalog.append(frame)
    catalog_info=dict(rows=0)
    if catalog:
        combined=pd.concat(catalog,ignore_index=True)
        atomic_parquet(combined,OUTPUT/'completion_feature_catalog.parquet')
        catalog_info=dict(path='completion_feature_catalog.parquet',rows=len(combined),
            distinct_column_names=int(combined.name.nunique()),
            all_missing_block_columns=int(combined.all_missing.sum()),
            note='Per-block columns include masks and aliases; NOT the original 2999-feature count')
    report=dict(observed_at=now(),year_start='2025-10-14',year_end_exclusive='2026-10-14',
        blocks=blocks,sources=sources,catalog=catalog_info,point_in_time=False,training_runs_launched=0,
        note='Live snapshot, not a claim all features or all downloads are complete; see docs/src/pfe/us-pfe-completion.md')
    atomic_json(OUTPUT/'completion_inventory.json',report)
    return report


def wait_writer(directory,wait):
    deadline=time.monotonic()+3600
    while (Path(directory)/'.writer.lock').exists():
        if not wait:raise ValueError(f'Writer active/stale in {directory}; inspect PID or use --wait')
        if time.monotonic()>deadline:raise TimeoutError('Writer wait exceeded 1 hour; no new worker started')
        time.sleep(5)


def launch(script,*args):
    subprocess.run([sys.executable,'-u',str(script_path(script)),*args],cwd=ROOT,check=True)


def execute(stage,args):
    suffix=['--resume'] if args.resume else []
    if stage=='inventory':return
    if stage in ('local','public'):
        report=OUTPUT/stage/'report.json'
        if args.resume and report.exists():
            # Child verifies recipes/receipts for local. Public is sealed: avoid
            # rewriting receipt-only "now" snapshots on every inventory/resume.
            if stage=='public':
                from scripts.pfe.validate_us_pfe_completion import validate_recipes,validate_blocks
                validate_recipes(OUTPUT/'public');validate_blocks(OUTPUT,selected=('public/market','public/politics'))
                print('Public outputs verified; no refresh or recalculation',flush=True);return
        launch('build_us_pfe_completion.py','--stage',stage,*suffix)
    elif stage=='collect':
        if args.resume and (RAW/'report.json').exists():
            from scripts.pfe.validate_us_pfe_completion import validate_recipes
            from scripts.pfe.us_pfe_completion_common import sha256
            validate_recipes(RAW)
            for name,row in load(RAW/'report.json')['sources'].items():
                if load(RAW/'receipts'/(name+'.json'))!=row:raise ValueError('Changed source capture receipt')
                if row.get('path') and sha256(RAW/row['path'])!=row['sha256']:raise ValueError('Changed public capture')
            print('Public captures verified; sealed report preserved, no refresh request',flush=True);return
        launch('download_us_pfe_completion.py','--reuse-from',
            str(ROOT/'data/external/pfe-completion/one-year-20251014-20261014-v1'),*suffix)
    elif stage=='graphs':
        wait_writer(OUTPUT/'graphs',args.wait)
        launch('build_us_pfe_graph_completion.py',*suffix)
        launch('build_us_pfe_pagerank.py',*suffix)
    elif stage=='sec':
        if args.resume and (OUTPUT/'sec_sparse_v2/report.json').exists():
            from scripts.pfe.validate_us_pfe_completion import validate_recipes,validate_blocks
            validate_recipes(OUTPUT/'sec_sparse_v2')
            validate_blocks(OUTPUT,selected=('sec_sparse_v2/publication_proxy',))
            print('SEC outputs verified; no network request or numerical recomputation',flush=True);return
        wait_writer(RAW/'sec',args.wait)
        if not (RAW/'sec/report.json').exists():launch('run_us_pfe_sec_fundamentals.py','--stage','collect',*suffix)
        if not (RAW/'sec/report.json').exists():raise ValueError('SEC collection blocked; inspect sec/status.json')
        wait_writer(RAW/'sec_vintages',args.wait)
        launch('prepare_us_pfe_sec_vintages.py',*suffix)
        wait_writer(OUTPUT/'sec_sparse_v2',args.wait)
        launch('build_us_pfe_sec_sparse.py',*suffix)
    elif stage=='actions':
        if args.resume and (RAW/'actions_prepared/report.json').exists():
            from scripts.pfe.validate_us_pfe_completion import validate_recipes
            from scripts.pfe.us_pfe_completion_common import sha256
            validate_recipes(RAW/'actions_prepared')
            for row in load(RAW/'actions_prepared/report.json')['records'].values():
                if sha256(RAW/'actions_prepared'/row['path'])!=row['sha256']:raise ValueError('Changed prepared action')
            print('Corporate actions verified; no network request',flush=True);return
        wait_writer(RAW/'actions_v2',args.wait);launch('run_us_pfe_actions.py',*suffix)
        launch('prepare_us_pfe_actions.py',*suffix)
    elif stage=='intrabar':
        wait_writer(ROOT/'data/external/lse/us-minute-20251014-20261014-v1',args.wait)
        launch('run_us_pfe_minute_worker.py')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    stages=('inventory','local','collect','public','graphs','sec','actions','intrabar','all')
    parser.add_argument('--stage',choices=stages,default='inventory')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--wait',action='store_true',help='Wait at most 1h for existing stage writers; never remove locks')
    args=parser.parse_args(argv)
    chosen=stages[1:-1] if args.stage=='all' else (args.stage,)
    try:
        for stage in chosen:execute(stage,args)
    finally:report=inventory()
    print(json.dumps(dict(observed_at=report['observed_at'],
        blocks={k:{field:value for field,value in v.items() if field in
            ('status','completed_tickers','expected_tickers','columns','active_writer')} for k,v in report['blocks'].items()},
        sources={k:{field:value for field,value in v.items() if field in
            ('status','issuers','captured_tickers','normalized_rows','quarantined_rows','completed','expected','current','active_writer','worker')}
            for k,v in report['sources'].items()}),indent=2))


if __name__=='__main__':main()
