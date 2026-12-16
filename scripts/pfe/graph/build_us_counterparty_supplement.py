"""Small additive price/feature capture for newly qualified listings, not a recalc."""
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
from scripts.pfe.graph.us_counterparty_common import *
from scripts.pfe.graph.download_us_counterparty_ohlcv import fetch_security,Budget,check_quota
from scripts.pfe.graph.build_us_counterparty_features import compute_counterparty,take_window

SUPPLEMENT=ROOT/'configs/data/active/us_counterparty_supplement_v1.json'


def execute(args):
    import os
    import pandas as pd
    from dotenv import dotenv_values
    from pfe.data.storage import RawStore
    from pfe.data.lse_transport import LSEDataTransport
    from pfe.data.qualification import BoundedLSETransport
    raw=RAW/'supplement';output=OUTPUT/'supplement';config=settings()
    limits=dict(config['limits'],max_requests=20,max_total_response_bytes=33554432)
    with locked(raw):
        rec=recipe(raw,[CONFIG,SUPPLEMENT,RAW/'discovery/pages/sec_exchange.json'],resume=args.resume,
            code_paths=[__file__,ROOT/'scripts/pfe/graph/download_us_counterparty_ohlcv.py',ROOT/'scripts/pfe/graph/us_counterparty_common.py'])
        if (raw/'report.json').exists():
            report=read_json(raw/'report.json')
            for item in report['records'].values():
                if item.get('path'):verify_entry(raw,item)
        else:
            key=os.environ.get('LSE_API_KEY') or dotenv_values(ROOT/'.env').get('LSE_API_KEY')
            if not key:raise ValueError('LSE_API_KEY absent')
            budget=Budget(raw,limits);discovery=BoundedLSETransport(key,timeout=60)
            usage=budget.get(discovery,'/usage',cap=1048576).payload;check_quota(usage,limits)
            transport=LSEDataTransport(key,timeout=60);store=RawStore(raw/'raw',max_page_bytes=16777216)
            records={}
            for item in read_json(SUPPLEMENT)['listings']:
                identifier=item['entity_id'].split(':',1)[1]
                entry=fetch_security(item,raw,config,transport,store,budget)
                records[identifier]=dict(entry,source='lse',source_root=str(raw),feature_root=str(output/'ohlcv'))
            report=dict(records=records,requests=budget.state['requests'],response_bytes=budget.state['bytes'],
                ready=sum(r['status']=='ready' for r in records.values()),point_in_time=False)
            atomic_json(raw/'report.json',report)
    with locked(output):
        rec=recipe(output,[CONFIG,SUPPLEMENT,raw/'report.json'],resume=args.resume,
            code_paths=[__file__,ROOT/'scripts/pfe/graph/build_us_counterparty_features.py',ROOT/'scripts/pfe/graph/us_counterparty_common.py'])
        if (output/'report.json').exists():
            previous=read_json(output/'report.json')
            for receipt in previous['feature_receipts']:
                for field in ('features','profile'):verify_entry(output/'ohlcv',receipt[field])
            return previous
        receipts=[];markets={r['entity_id']:r for r in read_json(SUPPLEMENT)['listings']}
        for identifier,item in report['records'].items():
            if item['status']!='ready':continue
            inputs=dict(recipe=digest(rec),ohlcv=item['sha256'])
            prior=existing(output,'ohlcv',identifier,digest(rec),inputs)
            if prior is None:
                bars=pd.read_parquet(verify_entry(raw,item)).set_index('timestamp')[['open','high','low','close','volume']]
                work,_,_=take_window(bars,pd.Timestamp(config['start']),pd.Timestamp(config['end_exclusive']),512)
                market=config['markets'][markets[item['entity_id']]['market']]
                estimate=dict(rows=item['target_rows'],columns=1844,dense_float64_bytes=item['target_rows']*1844*8)
                atomic_json(output/'feature_size_estimate.json',estimate)
                frame=compute_counterparty(work,market,venue_schedule(market))
                frame=frame.loc[(frame.index>=pd.Timestamp(config['start']))&(frame.index<pd.Timestamp(config['end_exclusive']))]
                prior=save_stage(output,'ohlcv',identifier,frame,digest(rec),inputs)
            receipts.append(prior)
        result=stage_report(output,'ohlcv',expected=len(markets),receipts=receipts)
        result.update(report,feature_receipts=receipts)
        atomic_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume',action='store_true')
    a=p.parse_args();initialize(ROOT/'.cache/PFE')
    r=execute(a);print(json.dumps({k:v for k,v in r.items() if k not in ('records','feature_receipts')},indent=2))
