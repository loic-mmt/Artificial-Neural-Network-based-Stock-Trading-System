"""Bounded native hourly reads for verified counterparties; no bulk, interpolation or parent substitution."""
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
import os
from pathlib import Path
import shutil
import time
from scripts.pfe.graph.us_counterparty_common import *
from scripts.pfe.ohlcv.run_us_minute_pfe import Budget,check_quota
from scripts.pfe.ohlcv.download_us_hourly_pfe import normalize_rows,quarantine_nonpositive_prices


def selected_bounds(item,config):
    import pandas as pd
    first=pd.Timestamp(config['warmup_start']);last=pd.Timestamp(config['end_exclusive'])
    if pd.notna(item.get('listing_from')):first=max(first,pd.Timestamp(item['listing_from']))
    if pd.notna(item.get('listing_until')):last=min(last,pd.Timestamp(item['listing_until']))
    if first>=last:raise ValueError('No admissible listing interval')
    return first,last


def fetch_security(item,root,config,transport,store,budget):
    import pandas as pd
    symbol=item['provider_symbol'];identifier=item['entity_id'].split(':',1)[1]
    receipt=root/'receipts'/(identifier+'.json')
    if receipt.exists():
        saved=read_json(receipt)
        if saved.get('path'):verify_entry(root,saved)
        return saved
    first,last=selected_bounds(item,config)
    request=dict(entity_id=item['entity_id'],symbol=symbol,dataset='stocks',timeframe='1h',
        start=first.isoformat(),end_exclusive=last.isoformat(),config_sha256=sha256(CONFIG))
    collection=store.begin('lse','verified_counterparty_hourly',request)
    manifest=io_retry(lambda:store.recover(collection));pages={p['page_id'] for p in manifest['pages']}
    cursor=first;page=0;parts=[];rejected_rows=0
    while cursor<last:
        if (root/'STOP').exists():raise InterruptedError('Counterparty STOP requested')
        page_id=f'page-{page:04d}'
        params=dict(symbol=symbol,dataset='stocks',timeframe='1h',order='asc',limit=config['limits']['page_limit'],
            start=cursor.strftime('%Y-%m-%dT%H:%M:%S'),end=last.strftime('%Y-%m-%dT%H:%M:%S'))
        if page_id in pages:
            saved=json.loads(store.read_page(collection,page_id))
            if saved['request']!=params:raise ValueError('Changed counterparty pagination')
        else:
            from pfe.data.qualification import DiscoveryError
            for attempt in range(3):
                try:response=budget.get(transport,'/candles',params);break
                except DiscoveryError as error:
                    if attempt==2 or not any(c in str(error) for c in ('HTTP 429','HTTP 500','HTTP 502','HTTP 503','HTTP 504')):raise
                    time.sleep(10*(attempt+1))
            saved=dict(request=params,rows=response.payload,received_at=now(),response_bytes=response.byte_count)
            io_retry(lambda:store.write_page(collection,page_id,saved,row_count=len(saved['rows'])))
        rows=saved['rows']
        if not rows:break
        allowed={symbol}
        if identifier=='fiserv':allowed.add('FI')
        if any(r.get('symbol',symbol) not in allowed for r in rows):raise ValueError('Provider returned another security identity')
        valid,rejected=quarantine_nonpositive_prices(rows);rejected_rows+=len(rejected)
        frame=normalize_rows(valid,cursor,last)
        if len(frame):parts.append(frame)
        clocks=pd.to_datetime([r.get('timestamp',r.get('ts')) for r in rows],utc=True)
        next_cursor=clocks.max()+pd.Timedelta('1h')
        if next_cursor<=cursor:raise ValueError('No progress in counterparty pagination')
        cursor=next_cursor;page+=1
    if not parts:
        result=dict(entity_id=item['entity_id'],symbol=symbol,status='no_hourly_rows',rows=0,collection_id=collection,
            reason='Verified security but no bars returned; not proof that issuer is private or that no trades occurred')
    else:
        table=pd.concat(parts).reset_index()
        bars=normalize_rows(table.to_dict('records'),first,last)
        target=bars.loc[(bars.index>=pd.Timestamp(config['start'])) & (bars.index<pd.Timestamp(config['end_exclusive']))]
        path=root/'processed'/(identifier+'.parquet')
        atomic_parquet(bars.reset_index(),path)
        result=dict(entity_id=item['entity_id'],symbol=symbol,status='ready' if len(target) else 'no_target_year_rows',
            path=path.relative_to(root).as_posix(),sha256=sha256(path),bytes=path.stat().st_size,
            rows=len(bars),target_rows=len(target),first_bar_open=bars.index.min().isoformat(),
            last_bar_open=bars.index.max().isoformat(),quarantined_price_rows=rejected_rows,
            collection_id=collection,currency=item['currency'],market=item['market'],
            received_at=now(),point_in_time=False,coverage='observed bars only; market completeness unqualified',
            price_adjustment='unknown',volume_adjustment='unknown',listing_interval_clipped=True)
    atomic_json(receipt,result);return result


def execute(args):
    import pandas as pd
    from dotenv import dotenv_values
    from pfe.data.storage import RawStore
    from pfe.data.lse_transport import LSEDataTransport
    from pfe.data.qualification import BoundedLSETransport
    config=settings();root=RAW/'hourly-v2';inventory=OUTPUT/'inventory/entities.parquet'
    if shutil.disk_usage(ROOT).free<config['limits']['minimum_free_disk_bytes']:raise ValueError('Disk safety margin below 16 GiB')
    key=os.environ.get('LSE_API_KEY') or dotenv_values(ROOT/'.env').get('LSE_API_KEY')
    if not key:raise ValueError('LSE_API_KEY absent')
    with locked(root):
        rec=recipe(root,[CONFIG,inventory],resume=args.resume,
            code_paths=[__file__,ROOT/'scripts/pfe/graph/us_counterparty_common.py',ROOT/'scripts/pfe/ohlcv/run_us_minute_pfe.py'])
        # Preserve the first qualification's charged bytes across the versioned destination.
        budget=Budget(RAW/'hourly',config['limits']);discovery=BoundedLSETransport(key,timeout=60)
        usage=budget.get(discovery,'/usage',cap=1048576).payload;check_quota(usage,config['limits'])
        atomic_json(root/'quota_at_start.json',dict(received_at=now(),usage=usage))
        transport=LSEDataTransport(key,timeout=60);store=RawStore(root/'raw',max_page_bytes=16777216)
        table=pd.read_parquet(inventory);table=table.loc[table.listing_status.eq('listed_verified')]
        records={}
        for item in table.to_dict('records'):
            identifier=item['entity_id'].split(':',1)[1]
            if len(records)%15==0:
                usage=budget.get(discovery,'/usage',cap=1048576).payload;check_quota(usage,config['limits'])
            result=fetch_security(item,root,config,transport,store,budget)
            records[identifier]=result
            atomic_json(root/'progress.json',dict(completed=len(records),expected=len(table),current=identifier,
                ready=sum(r['status']=='ready' for r in records.values()),updated_at=now(),
                requests=budget.state['requests'],response_bytes=budget.state['bytes']))
            print(f'Counterparty OHLCV {len(records)}/{len(table)} {item["provider_symbol"]}: {result["status"]} {result.get("target_rows",0)} rows',flush=True)
        report=dict(status='all_attempts_completed',records=records,recipe_sha256=digest(rec),
            ready=sum(r['status']=='ready' for r in records.values()),expected=len(table),
            no_prices=[k for k,r in records.items() if r['status']!='ready'],
            target_rows=sum(r.get('target_rows',0) for r in records.values()),
            requests=budget.state['requests'],response_bytes=budget.state['bytes'],bulk_exports_created=0,
            point_in_time=False)
        atomic_json(root/'report.json',report);return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    result=execute(args);print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))


if __name__=='__main__':main()
