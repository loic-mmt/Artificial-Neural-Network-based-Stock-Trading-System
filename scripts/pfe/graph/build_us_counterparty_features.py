"""Observed-bar PFE kernels plus true venue calendars; no NY session imposed on foreign stocks."""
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
import shutil
from scripts.pfe.graph.us_counterparty_common import *
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import GROUPS,profile,take_window


def compute_counterparty(bars,market,schedule):
    """Exact core engine of pinned PFE, with irregular H1 lunch offsets accepted.

    compute_features enforces a fixed global clock grid. Native 60m feeds may
    restart at xx:30 after lunch. Its underlying observed-bar kernel does not
    depend on that grid; validate actual OHLCV via PFE and call that kernel.
    No synthetic dates, price resampling or fabricated one-minute bars.
    Session-price features are omitted, not computed with the wrong convention.
    """
    import numpy as np
    import pandas as pd
    from pfe import normalize_bars,feature_backend,compute_calendar_features
    from pfe.features.api import _calculate
    source=normalize_bars(bars,frequency='1ns')
    with feature_backend('cpp'):
        values=_calculate(source,(5,20,60),set(GROUPS)-{'calendar'},.01)
    # Match the public PFE API cleanup (e.g. a zero rolling variance).
    values=values.replace([np.inf,-np.inf],np.nan)
    values=values.drop(columns=['returns.open_gap'])
    decisions=source.index+pd.Timedelta('1h')
    calendar=compute_calendar_features(decisions,timezone=market['timezone'],schedule=schedule)
    calendar.index=source.index
    values=pd.concat([values,calendar.add_prefix('venue.')],axis=1)
    values['venue.mask.schedule']=float(schedule is not None)
    values['venue.mask.point_in_time']=0.
    values['venue.quote_unit_scale']=.01 if market['currency']=='GBp' else 1.
    values['venue.mask.adjustment_known']=0.
    if np.isinf(values.to_numpy(float)).any():raise ValueError('Infinite counterparty feature')
    return values.astype(float)


def execute(args):
    import pandas as pd
    from pfe.features.backend import native
    root=OUTPUT/'prices';config=settings();catalog=read_json(OUTPUT/'price_sources.json')
    inventory=pd.read_parquet(OUTPUT/'inventory_final/entities.parquet').set_index('entity_id')
    records={k:r for k,r in catalog['records'].items() if r['status']=='ready'}
    if native is None:raise ValueError('Frozen native PFE engine unavailable')
    # Before building: observed source rows, dense upper bound and measured base compression.
    rows=sum(r['target_rows'] for r in records.values());base_report=read_json(BASE/'report.json')
    base_receipts=[read_json(p) for p in (BASE/'receipts').glob('*.json')]
    base_rows=sum(r['rows'] for r in base_receipts);base_bytes=sum(r['features']['bytes'] for r in base_receipts)
    estimate=dict(target_rows=rows,planned_columns=1844,dense_float64_bytes=rows*1844*8,
        dense_float32_bytes=rows*1844*4,projected_parquet_bytes=round(base_bytes/base_rows*rows*1844/1949),
        reference='Measured original 1949-column pilot, not a guaranteed compression ratio')
    atomic_json(OUTPUT/'feature_size_estimate.json',estimate)
    if args.estimate_only:return estimate
    if shutil.disk_usage(ROOT).free<config['limits']['minimum_free_disk_bytes']+estimate['projected_parquet_bytes']:
        raise ValueError('Feature estimate plus disk safety margin not satisfied')
    with locked(root):
        rec=recipe(root,[CONFIG,OUTPUT/'price_sources.json',OUTPUT/'inventory_final/entities.parquet',native.__file__],
            resume=args.resume,code_paths=[__file__,ROOT/'scripts/pfe/graph/us_counterparty_common.py'])
        receipts=[];calendars={};counts={}
        for identifier,item in records.items():
            security=inventory.loc[item['entity_id']];market=config['markets'][security['market']]
            inputs=dict(recipe=digest(rec),ohlcv=item['sha256'])
            prior=existing(root,'ohlcv',identifier,digest(rec),inputs)
            if prior is None:
                path=verify_entry(item['source_root'],item)
                bars=pd.read_parquet(path).set_index('timestamp')[['open','high','low','close','volume']]
                work,prefix,n=take_window(bars,pd.Timestamp(config['start']),pd.Timestamp(config['end_exclusive']),config['warmup_observed_bars'])
                if security['market'] not in calendars:calendars[security['market']]=venue_schedule(market)
                values=compute_counterparty(work,market,calendars[security['market']])
                values=values.loc[(values.index>=pd.Timestamp(config['start'])) & (values.index<pd.Timestamp(config['end_exclusive']))]
                prior=save_stage(root,'ohlcv',identifier,values,digest(rec),inputs)
                counts[identifier]=dict(warmup_rows=prefix,target_rows=n,market=security['market'])
            receipts.append(prior)
            print(f'Counterparty features {len(receipts)}/{len(records)} {item["symbol"]}: {prior["rows"]} x {len(prior["columns"])}',flush=True)
            atomic_json(root/'progress.json',dict(completed=len(receipts),expected=len(records),current=identifier,updated_at=now()))
        report=stage_report(root,'ohlcv',expected=len(records),receipts=receipts)
        report.update(point_in_time=False,native_session_price_features_omitted=107,
            clock='actual source bar open + conservative 1h, not native 1ns validation quantum',
            kernel='Pinned PFE underlying observed-bar engine; public API parity tested on regular hourly grids',
            warmup=counts,estimate=estimate)
        atomic_json(root/'report.json',report);return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--estimate-only',action='store_true')
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    result=execute(args);print(json.dumps({k:v for k,v in result.items() if k!='warmup'},indent=2))


if __name__=='__main__':main()
