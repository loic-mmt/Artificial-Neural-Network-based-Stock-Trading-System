"""Numerical/provenance audit, including actual foreign clocks and masked graph snapshots."""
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
import json
import numpy as np
import pandas as pd
from scripts.pfe.graph.us_counterparty_common import *
from scripts.pfe.graph.validate_us_economic_gnn import FROZEN
from trading_system.data import economic_gnn as eg
from trading_system.data import economic_facts as ef
from trading_system.data.counterparty_graph import CounterpartyStore,align_prices,DEFAULT_COLUMNS


def execute():
    root=OUTPUT/'graph';target=OUTPUT/'audit'
    if any((directory/'.writer.lock').exists() for directory in (root,OUTPUT/'prices')):
        raise ValueError('Wait for the feature/graph writers')
    store=CounterpartyStore(root,allow_non_pit=True)
    for entry in read_json(root/'manifest.json'):eg.registered_path(root,entry['path'])
    measures=pd.read_parquet(eg.registered_path(root,'measurements.parquet'))
    sources=pd.read_parquet(eg.registered_path(root,'sources.parquet'))
    ef.validate_bundle(store.facts,measures,store.entities,sources)
    for name,expected in FROZEN.items():
        if sealed_sha256(ROOT/name)!=expected:raise ValueError('Changed frozen script: '+name)
    parent=pd.read_parquet(eg.registered_path(ECONOMIC,'facts.parquet')).set_index('fact_id')
    pd.testing.assert_frame_equal(parent,store.facts.set_index('fact_id').loc[parent.index,parent.columns],check_dtype=False)
    prices=read_json(OUTPUT/'price_sources.json');rows=[]
    prices['records'].update(read_json(OUTPUT/'supplement/report.json')['records'])
    prices['ready']=sum(r['status']=='ready' for r in prices['records'].values())
    inventory=pd.read_parquet(eg.registered_path(root,'counterparties.parquet')).set_index('entity_id')
    overrides=read_json(ROOT/'configs/data/active/us_counterparty_relations_v1.json')['price_entity_overrides']
    for identifier,item in prices['records'].items():
        if item['status']!='ready':continue
        source_path=verify_entry(item['source_root'],item)
        raw=pd.read_parquet(source_path)
        feature_root=Path(item.get('feature_root',OUTPUT/'prices/ohlcv'))
        receipt=read_json(feature_root/'receipts'/(identifier+'.json'))
        path=verify_entry(feature_root,receipt['features']);verify_entry(feature_root,receipt['profile'])
        frame=pd.read_parquet(path)
        cols=receipt['columns'];opened=pd.to_datetime(frame.timestamp,utc=True)
        if len(cols)!=1844 or np.isinf(frame[cols].to_numpy(float)).any():raise ValueError('Counterparty numeric schema')
        if frame.timestamp.duplicated().any() or frame.ticker.ne(identifier).any():raise ValueError('Counterparty keys')
        if not opened.is_monotonic_increasing or not frame.structural_bar_close.eq(opened+pd.Timedelta('1h')).all():raise ValueError('Counterparty bar clock')
        actual=raw.loc[raw.timestamp.ge(pd.Timestamp(settings()['start'])) & raw.timestamp.lt(pd.Timestamp(settings()['end_exclusive']))]
        if list(actual.timestamp)!=list(frame.timestamp):raise ValueError('Price/feature source index changed')
        identity=overrides.get(item['entity_id'],item['entity_id']);security=inventory.loc[identity]
        if pd.notna(security.listing_from) and opened.lt(pd.Timestamp(security.listing_from)).any():raise ValueError('Pre-IPO feature')
        if pd.notna(security.listing_until) and opened.ge(pd.Timestamp(security.listing_until)).any():raise ValueError('Post-delisting feature')
        rows.append(dict(entity_id=identity,symbol=item['symbol'],source=item['source'],currency=security.currency,
            market=security.market,rows=len(frame),feature_bytes=receipt['features']['bytes'],
            first_bar_open=opened.min(),last_bar_open=opened.max(),missing_cells=int(frame[cols].isna().sum().sum()),
            total_cells=len(frame)*len(cols),all_missing_columns=int(frame[cols].isna().all().sum()),
            venue_schedule_observed=bool(frame['venue.mask.schedule'].eq(1).all()),
            evidence_available_at=security.verified_at,historical_identity_certified=False))
        print(f'Counterparty audit {len(rows)}/{prices["ready"]}: {item["symbol"]}',flush=True)
    coverage=pd.DataFrame(rows);atomic_parquet(coverage,target/'price_coverage.parquet')
    # The native raw-to-feature prefix invariance is tested separately; also test
    # graph topology and node-price alignment on the real artifact cache.
    dates=['2025-10-14T20:00Z','2026-01-15T20:00Z','2026-04-15T20:00Z','2026-07-15T20:00Z','2026-10-13T20:00Z']
    snapshots=[]
    for date in dates:
        priced=store.snapshot(date);graph=priced.graph
        known=eg.asof(store.facts,date,policy='publication_proxy')
        truncated=eg.graph_inputs(known,store.entities,date,policy='publication_proxy',allow_non_pit=True)
        assert graph.node_ids==truncated.node_ids
        np.testing.assert_array_equal(graph.edge_index,truncated.edge_index)
        for identity in graph.node_ids:
            frame=store.node_frame(identity)
            if frame is None:continue
            security=store.securities.loc[identity]
            cut=frame.loc[frame.structural_bar_close.le(pd.Timestamp(date))]
            options=dict(listing_from=security.get('listing_from'),listing_until=security.get('listing_until'))
            for full,prefix in zip(align_prices(frame,[pd.Timestamp(date)],store.columns,**options),
                                   align_prices(cut,[pd.Timestamp(date)],store.columns,**options)):
                pd.testing.assert_frame_equal(full,prefix)
        snapshots.append(dict(decision_at=date,nodes=len(graph.node_ids),edges=graph.edge_index.shape[1],
            fresh_priced_nodes=int(priced.price_masks[:,1].sum()),missing_feature_cells=int((~priced.observed).sum())))
    strict=eg.graph_inputs(store.facts,store.entities,dates[-1],policy='strict')
    assert strict.edge_index.shape[1]==0
    assert 'external:ase' not in store.registry and 'external:ase_holding' in store.registry
    assert 'external:seven_eleven' not in store.registry and 'external:seven_i_holdings' in store.registry
    unpriced=inventory.loc[~inventory.index.isin(store.registry)].reset_index()
    atomic_parquet(unpriced,target/'unpriced_companies.parquet')
    report=dict(status='passed',validated_at=now(),companies=len(inventory),ready_counterparties=len(coverage),
        rows=int(coverage.rows.sum()),columns=1844,feature_bytes=int(coverage.feature_bytes.sum()),
        missing_cells=int(coverage.missing_cells.sum()),total_cells=int(coverage.total_cells.sum()),
        calendar_unknown=coverage.loc[~coverage.venue_schedule_observed,'symbol'].tolist(),
        unavailable_listed=[r['symbol'] for r in prices['records'].values() if r['status']!='ready'],
        unpriced_companies=len(unpriced),snapshots=snapshots,strict_historical_edges=0,
        frozen_scripts_unchanged=True,parent_facts_unchanged=True,source_grids_preserved=True,
        graph_and_price_prefix_invariance=True,point_in_time=False,full_adjustment_history_certified=False,
        no_training=True)
    atomic_json(target/'report.json',report);return report


if __name__=='__main__':
    initialize(ROOT/'.cache/PFE');print(json.dumps(execute(),indent=2))
