"""Separate, bounded public hourly fallback; never replace an existing LSE series."""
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
from urllib.parse import urlencode,quote
from scripts.pfe.graph.us_counterparty_common import *
from scripts.pfe.graph.qualify_us_counterparties import capture
from scripts.pfe.graph.download_us_counterparty_ohlcv import selected_bounds


def normalize_public_chart(payload,item,first,last):
    import pandas as pd
    from pfe import normalize_bars
    result=payload.get('chart',{}).get('result') or []
    if not result:return pd.DataFrame(),dict(reason='Provider returned no chart')
    if len(result)!=1:raise ValueError('Ambiguous public chart')
    source=result[0];meta=source['meta']
    if meta.get('symbol')!=item['provider_symbol']:raise ValueError('Public chart security mismatch')
    if currency_code(meta.get('currency',''))!=currency_code(item['currency']):raise ValueError('Public chart currency mismatch')
    if meta.get('exchangeTimezoneName')!=item['timezone']:raise ValueError('Public chart timezone mismatch')
    if meta.get('dataGranularity') not in ('1h','60m'):raise ValueError('Public chart is not hourly')
    bars=pd.DataFrame(source['indicators']['quote'][0])
    bars.index=pd.to_datetime(source.get('timestamp',[]),unit='s',utc=True)
    fields=['open','high','low','close','volume'];before=len(bars)
    bars=bars.loc[(bars.index>=first)&(bars.index<last),fields].dropna()
    if not len(bars):return pd.DataFrame(),dict(reason='No valid bars in admissible interval')
    # Lunch offsets and truncated exchange closes do not form one fixed H1 grid.
    bars=normalize_bars(bars,frequency='1ns')
    if any(bars.index.to_series().diff().dropna()<pd.Timedelta('30min')):
        raise ValueError('Unexpected overlapping hourly labels')
    return bars,dict(source_symbol=meta['symbol'],source_currency=meta['currency'],
        source_timezone=meta['exchangeTimezoneName'],dropped_null_or_outside_rows=before-len(bars),
        interval='provider native 60m, truncated session bars possible; no resampling')


def execute(args):
    import pandas as pd
    from pfe.data.http import BoundedHTTPTransport
    root=RAW/'public-hourly';config=settings();source=RAW/'hourly-v2'
    if (source/'.writer.lock').exists():raise ValueError('Wait for LSE collection before public fallback')
    prices=read_json(source/'report.json')['records']
    original=pd.read_parquet(OUTPUT/'inventory/entities.parquet')
    # Newly discovered listing, independent source; never relabelled a private company.
    additional=original.loc[original.entity_id.eq('external:generate_biomedicines')].copy()
    additional['listing_status']='listed_verified';additional['provider_symbol']='GENB';additional['market']='US'
    additional['currency']='USD';additional['calendar']='XNYS';additional['timezone']='America/New_York'
    additional['representation']='ordinary_ipo';additional['listing_from']='2026-02-27T14:30:00Z'
    additional['cik']='0002100782';additional['listing_until']=None
    additional['proof_url']='https://investors.generatebiomedicines.com/investor-faq/'
    table=pd.concat([original.loc[~original.entity_id.eq('external:generate_biomedicines')],additional],ignore_index=True)
    # This inventory is final and separate: the first capture's pinned table is immutable.
    final=OUTPUT/'inventory_final';final.mkdir(parents=True,exist_ok=True)
    if not (final/'entities.parquet').exists():atomic_parquet(table,final/'entities.parquet')
    else:
        prior=pd.read_parquet(final/'entities.parquet')
        pd.testing.assert_frame_equal(table,prior)
    with locked(root):
        rec=recipe(root,[CONFIG,source/'report.json',final/'entities.parquet'],resume=args.resume,
            code_paths=[__file__,ROOT/'scripts/pfe/graph/us_counterparty_common.py'])
        if (root/'report.json').exists():
            previous=read_json(root/'report.json')
            for row in previous['records'].values():
                if row['status']=='ready':verify_entry(row['source_root'],row)
            if read_json(OUTPUT/'price_sources.json')!=previous:raise ValueError('Changed final price source index')
            return previous
        transport=BoundedHTTPTransport(allowed_hosts=('query1.finance.yahoo.com',),
            headers={'User-Agent':'pfe-research/1'},timeout=40,min_interval=2)
        combined={key:dict(row,source='lse',source_root=str(source)) for key,row in prices.items()}
        attempts=0;budget_bytes=0;failures={}
        for item in table.loc[table.listing_status.eq('listed_verified')].to_dict('records'):
            identifier=item['entity_id'].split(':',1)[1]
            if combined.get(identifier,{}).get('status')=='ready':continue
            first,last=selected_bounds(item,config)
            url='https://query1.finance.yahoo.com/v8/finance/chart/'+quote(item['provider_symbol'],safe='')+'?'+urlencode(
                dict(period1=int(first.timestamp()),period2=int(last.timestamp()),interval='60m',includePrePost='false'))
            if attempts>=100 or budget_bytes+4194304>134217728:raise ValueError('Public fallback request/byte cap reached')
            attempts+=1
            try:
                payload,receipt=capture(root,identifier,url,transport,4194304)
                budget_bytes+=receipt['bytes']
                bars,metadata=normalize_public_chart(payload,item,first,last)
                if not len(bars):raise ValueError('No public hourly observations')
                target=bars.loc[bars.index>=pd.Timestamp(config['start'])]
                if not len(target):raise ValueError('No public target-year observations')
                path=root/'processed'/(identifier+'.parquet');atomic_parquet(bars.reset_index(),path)
                combined[identifier]=dict(status='ready',entity_id=item['entity_id'],symbol=item['provider_symbol'],
                    source='public_yahoo_60m',source_root=str(root),path=path.relative_to(root).as_posix(),
                    sha256=sha256(path),rows=len(bars),target_rows=len(target),bytes=path.stat().st_size,
                    received_at=receipt['received_at'],first_bar_open=bars.index.min().isoformat(),last_bar_open=bars.index.max().isoformat(),
                    price_adjustment='unknown',volume_adjustment='unknown',point_in_time=False,**metadata)
                print('Public fallback',item['provider_symbol'],len(target),'rows',flush=True)
            except Exception as error:
                # No authentication/cookie retries or alternate host after refusal.
                failures[identifier]=dict(error_type=type(error).__name__,reason=str(error)[:180])
                combined.setdefault(identifier,dict(status='no_hourly_rows',entity_id=item['entity_id'],symbol=item['provider_symbol']))
                print('Public fallback unavailable',item['provider_symbol'],type(error).__name__,flush=True)
        result=dict(records=combined,public_attempts=attempts,public_response_bytes=budget_bytes,
            ready=sum(r['status']=='ready' for r in combined.values()),
            target_rows=sum(r.get('target_rows',0) for r in combined.values() if r['status']=='ready'),
            failures=failures,recipe_sha256=digest(rec),point_in_time=False,
            expected_listed=int(table.listing_status.eq('listed_verified').sum()))
        atomic_json(root/'report.json',result)
        atomic_json(OUTPUT/'price_sources.json',result)
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    r=execute(args);print(json.dumps({k:v for k,v in r.items() if k not in ('records','failures')},indent=2))


if __name__=='__main__':main()
