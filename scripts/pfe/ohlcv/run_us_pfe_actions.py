"""Bounded LSE corporate-action captures; no unqualified adjusted-return features."""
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
from dataclasses import replace
import json
import math
import os
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import (
    ROOT, BASE, RAW, ECONOMIC, initialize, now, locked, recipe, digest, sha256,
    atomic_json, atomic_parquet,
)
from scripts.pfe.ohlcv.run_us_minute_pfe import Budget, check_quota, HOURLY

MAPS={
    'split':dict(symbol='symbol',action_id='id',effective_date='effective_date',ratio='_pfe_ratio'),
    'dividend':dict(symbol='symbol',action_id='id',effective_date='effective_date',
        amount='dividend_amount',currency='currency',announcement_at='declaration_date'),
}
LIMITS=dict(calls_per_minute=30,max_requests=600,max_total_response_bytes=33554432,
    max_response_bytes=1048576,quota_reserve_bytes=536870912,page_limit=5000)


def mapped_splits(rows):
    result=[]
    for row in rows:
        old,new=row.get('split_from'),row.get('split_to')
        if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0 for x in (old,new)):
            raise ValueError('Unqualified LSE split numerator/denominator')
        result.append(dict(row,_pfe_ratio=new/old))
    return result


class MappedTransport:
    def __init__(self,transport,budget): self.transport=transport;self.budget=budget
    def get(self,endpoint,params,*,max_bytes):
        response=self.budget.get(self.transport,endpoint,params,cap=max_bytes)
        if endpoint=='/ref/stock_splits':
            response=replace(response,payload=mapped_splits(response.payload))
        return response


def execute(args):
    import pandas as pd
    from dotenv import dotenv_values
    from pfe.data.corporate_actions import collect_lse_actions
    from pfe.data.lse_transport import LSEDataTransport
    from pfe.data.qualification import BoundedLSETransport
    from pfe.data.storage import RawStore
    root=Path(args.raw_dir)/'actions_v2'
    key=os.environ.get('LSE_API_KEY') or dotenv_values(ROOT/'.env').get('LSE_API_KEY')
    if not key: raise ValueError('LSE_API_KEY absent')
    with locked(root):
        rec=recipe(root,[HOURLY/'inventory.json',ECONOMIC/'instruments.parquet',BASE/'report.json'],
            resume=args.resume,code_paths=[__file__,ROOT/'scripts/pfe/ohlcv/run_us_minute_pfe.py',
                ROOT/'scripts/pfe/us_pfe_completion_common.py'])
        budget=Budget(root,LIMITS)
        quota=budget.get(BoundedLSETransport(key,timeout=30),'/usage').payload
        check_quota(quota,LIMITS)
        transport=MappedTransport(LSEDataTransport(key,timeout=30),budget)
        store=RawStore(root/'raw',max_page_bytes=1048576)
        bindings=json.loads((HOURLY/'inventory.json').read_text())['bindings']
        identities=pd.read_parquet(ECONOMIC/'instruments.parquet').set_index('ticker')
        available={p.stem for p in (BASE/'receipts').glob('*.json')}
        records={}
        for b in bindings:
            ticker=b['ticker']
            if ticker not in available or b['provider_symbol'] is None: continue
            receipt=root/'receipts'/(ticker+'.json')
            if receipt.exists():
                saved=json.loads(receipt.read_text())
                if saved.get('path') and sha256(root/saved['path'])!=saved['sha256']:
                    raise ValueError('Changed corporate actions capture')
                records[ticker]=saved;continue
            try:
                collection,actions,summary=collect_lse_actions(transport,store,symbol=b['provider_symbol'],
                    entity_id=identities.loc[ticker,'issuer_id'],
                    instrument_id='instrument:'+ticker,
                    start='2025-10-14',end='2026-10-13',snapshot_id='hourly-pilot-20261016-v1',
                    field_maps=MAPS,ratio_convention='new_per_old',dividend_basis='unknown',
                    max_bytes=1048576,limit=5000)
                target=root/'normalized'/(ticker+'.parquet');atomic_parquet(actions,target)
                saved=dict(status='ready',path=target.relative_to(root).as_posix(),sha256=sha256(target),
                    rows=len(actions),summary=summary,collection_id=collection,bytes=target.stat().st_size)
            except Exception as error:
                saved=dict(status='failed',error_type=type(error).__name__,
                    reason='Bounded action collection/normalization rejected; raw pages retained')
            records[ticker]=saved;atomic_json(receipt,saved)
            atomic_json(root/'progress.json',dict(completed=len(records),expected=len(available),current=ticker,updated_at=now()))
            print(f'Corporate actions {len(records)}/{len(available)} {ticker}: {saved["status"]}',flush=True)
        report=dict(status='complete' if all(r['status']=='ready' for r in records.values()) and len(records)==142 else 'partial',
            recipe_sha256=digest(rec),updated_at=now(),records=records,expected=142,
            completed=sum(r['status']=='ready' for r in records.values()),
            rows=sum(r.get('rows',0) for r in records.values()),requests=budget.state['requests'],
            bytes=budget.state['bytes'],point_in_time=False,historical_features_created=False,
            reason='OHLCV adjustment and dividend share basis unknown; receipts after pilot, announcement dates lack time',
            split_mapping='split_to / split_from; new shares per old share',
            split_qualification='https://www.sec.gov/Archives/edgar/data/1065280/000106528025000450/nflx-20251114.htm',
            bulk_exports_created=0)
        atomic_json(root/'report.json',report)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,default=RAW)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    report=execute(args)
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))


if __name__=='__main__': main()
