"""No foreign future closes, unlimited carry, pre-IPO or parent price imputation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())/'src'))
from trading_system.data.counterparty_graph import align_prices,CounterpartyStore,MASK_COLUMNS


def prices():
    opened=pd.to_datetime(['2026-06-26T06:00Z','2026-06-29T00:00Z','2026-06-29T01:00Z'])
    return pd.DataFrame(dict(timestamp=opened,structural_bar_close=opened+pd.Timedelta('1h'),
        value=[1.,2.,900.]))


def test_last_asian_close_not_future_hour():
    values,masks=align_prices(prices(),pd.to_datetime(['2026-06-29T01:00Z']),['value'])
    assert values.value.iloc[0]==2
    assert masks.price_age_hours.iloc[0]==0


def test_future_prefix_invariance():
    dates=pd.to_datetime(['2026-06-26T07:00Z','2026-06-29T01:00Z'])
    full=align_prices(prices(),dates,['value'])
    prefix=align_prices(prices().iloc[:2],dates,['value'])
    for a,b in zip(full,prefix):pd.testing.assert_frame_equal(a,b)


def test_stale_not_zero_and_weekend_bounded():
    dates=pd.to_datetime(['2026-06-29T00:00Z','2026-07-01T08:00Z'])
    values,masks=align_prices(prices().iloc[:1],dates,['value'])
    assert values.value.iloc[0]==1 and np.isnan(values.value.iloc[1])
    assert masks.price_observed.tolist()==[1,1]
    assert masks.price_fresh.tolist()==[1,0]


def test_listing_gates_not_carry_through_delisting():
    dates=pd.to_datetime(['2026-06-26T07:00Z','2026-06-29T01:00Z','2026-06-29T02:00Z'])
    values,masks=align_prices(prices(),dates,['value'],listing_from='2026-06-29T00:00Z',
        listing_until='2026-06-29T02:00Z')
    assert np.isnan(values.value.iloc[0]) and values.value.iloc[1]==2 and np.isnan(values.value.iloc[2])
    assert masks.price_observed.tolist()==[0,1,0]


def test_private_node_missing_not_parent_zero():
    values,masks=align_prices(None,pd.to_datetime(['2026-06-29T13:30Z']),['value'])
    assert values.isna().all().all() and masks.price_observed.iloc[0]==0
    assert np.isnan(masks.price_age_hours.iloc[0])


def test_no_implicit_nonpit_load(tmp_path):
    with pytest.raises(ValueError,match='allow_non_pit'):
        CounterpartyStore(tmp_path)


def test_reject_fabricated_bar_clock():
    data=prices();data['structural_bar_close']=data.timestamp
    with pytest.raises(ValueError,match='clock'):
        align_prices(data,pd.to_datetime(['2026-06-29T13:30Z']),['value'])


@pytest.mark.parametrize('limit',[0,-1,np.inf,np.nan])
def test_invalid_carry_limit(limit):
    with pytest.raises(ValueError):align_prices(None,pd.to_datetime(['2026-06-29T13:30Z']),['value'],max_age_hours=limit)


def test_future_ownership_does_not_create_parent_early():
    from trading_system.data.economic_gnn import graph_inputs
    from trading_system.data.economic_facts import FACT_COLUMNS
    row=dict.fromkeys(FACT_COLUMNS)
    row.update(fact_id='fact:new',series_id='series:new',subject='external:parent',predicate='owns',
        object='issuer:trade',scope='disclosed ownership',source_id='source:new',state='existing',
        available_at='2026-10-16T00:00Z',verified_at='2026-10-16T00:00Z',published_date='2026-06-29',
        review_status='verified',point_in_time=False,topology_eligible=True)
    facts=pd.DataFrame([row]);entities=pd.DataFrame(dict(entity_id=['issuer:trade','external:parent']))
    early=graph_inputs(facts,entities,'2026-06-28T13:30Z',policy='publication_proxy',allow_non_pit=True)
    late=graph_inputs(facts,entities,'2026-06-30T13:30Z',policy='publication_proxy',allow_non_pit=True)
    assert early.node_ids==('issuer:trade',)
    assert 'external:parent' in late.node_ids and late.edge_index.shape[1]==1


def test_real_store_does_not_copy_parent_into_private_child(tmp_path):
    import json
    from trading_system.data import economic_gnn as eg
    from trading_system.data.economic_facts import FACT_COLUMNS
    records=[]
    for subject,predicate,target in [('external:parent','owns','external:private'),
                                      ('issuer:trade','partner','external:private')]:
        row=dict.fromkeys(FACT_COLUMNS)
        row.update(fact_id=subject,series_id=subject,subject=subject,predicate=predicate,object=target,
            scope='test',source_id='source',state='existing',available_at='2026-10-16T00:00Z',
            verified_at='2026-10-16T00:00Z',published_date='2026-06-01',review_status='verified',
            point_in_time=False,topology_eligible=True)
        records.append(row)
    facts=pd.DataFrame(records)
    entities=pd.DataFrame(dict(entity_id=['issuer:trade','external:parent','external:private']))
    securities=pd.DataFrame(dict(entity_id=['external:parent'],provider_symbol=['PARENT'],currency=['JPY']))
    for name,frame in [('facts',facts),('entities',entities),('securities',securities)]:
        frame.to_parquet(tmp_path/(name+'.parquet'),index=False)
    data=prices();data.to_parquet(tmp_path/'price.parquet',index=False)
    registry={'external:parent':dict(root=str(tmp_path),path='price.parquet',
        sha256=eg.file_sha256(tmp_path/'price.parquet'),rows=len(data))}
    (tmp_path/'node_features.json').write_text(json.dumps(registry),encoding='utf-8')
    manifest=[dict(path=name,sha256=eg.file_sha256(tmp_path/name)) for name in
        ['facts.parquet','entities.parquet','securities.parquet','node_features.json']]
    (tmp_path/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    store=CounterpartyStore(tmp_path,columns=['value'],allow_non_pit=True)
    snapshot=store.snapshot('2026-06-29T01:00Z')
    parent=snapshot.graph.node_ids.index('external:parent')
    child=snapshot.graph.node_ids.index('external:private')
    assert snapshot.values[parent,0]==2 and np.isnan(snapshot.values[child,0])
    assert snapshot.price_masks[parent,1]==1 and snapshot.price_masks[child,1]==0
    assert snapshot.observed[parent,0] and not snapshot.observed[child,0]
    assert snapshot.node_metadata.iloc[parent].currency=='JPY'
    # On-disk tampering is refused by a fresh reader rather than silently used.
    data['value']=77.;data.to_parquet(tmp_path/'price.parquet',index=False)
    changed=CounterpartyStore(tmp_path,columns=['value'],allow_non_pit=True)
    with pytest.raises(ValueError,match='changed'):
        changed.snapshot('2026-06-29T01:00Z')
