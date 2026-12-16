"""Counterparties must keep issuer/security identities, timezones and real bar clocks."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info<(3,12) or not (ROOT/'.cache/PFE/src/pfe').exists():
    pytest.skip('Requires isolated PFE Python 3.12+',allow_module_level=True)
sys.path[:0]=[str(ROOT),str(ROOT/'.cache/PFE/src')]
from scripts.pfe.graph.us_counterparty_common import currency_code
from scripts.pfe.graph.inventory_us_counterparties import compile_inventory
from scripts.pfe.graph.download_us_counterparty_ohlcv import selected_bounds
from scripts.pfe.graph.complete_us_counterparty_prices import normalize_public_chart
from scripts.pfe.graph.build_us_counterparty_features import compute_counterparty,GROUPS


def bars(index):
    rng=np.random.default_rng(4);price=100+np.cumsum(rng.normal(0,.1,len(index)))
    return pd.DataFrame(dict(open=price,high=price+.2,low=price-.2,close=price+.05,volume=100.),index=index)


def test_pence_not_pounds():
    assert currency_code('GBp')==currency_code('GBX')
    assert currency_code('GBP')!=currency_code('GBp')


def test_listing_interval_no_preipo_or_after_delisting():
    config=dict(warmup_start='2025-07-01T00:00:00Z',end_exclusive='2026-10-14T00:00:00Z')
    a,b=selected_bounds(dict(listing_from='2026-06-29T13:30:00Z',listing_until='2026-07-22T13:30:00Z'),config)
    assert a==pd.Timestamp('2026-06-29T13:30:00Z') and b==pd.Timestamp('2026-07-22T13:30:00Z')


def test_kernel_matches_public_pfe_on_regular_hourly_grid():
    from pfe import compute_features,feature_backend
    source=bars(pd.date_range('2025-10-14',periods=180,freq='h',tz='UTC'))
    market=dict(timezone='America/New_York',currency='USD')
    actual=compute_counterparty(source,market,None)
    with feature_backend('cpp'):
        expected=compute_features(source,windows=(5,20,60),groups=set(GROUPS)-{'calendar'},source_frequency='1h',gap_policy='allow').drop(columns='returns.open_gap')
    pd.testing.assert_frame_equal(actual[list(expected)],expected,check_dtype=False)
    assert len(actual.columns)==1844


def test_lunch_offset_is_not_relabelled_or_resampled():
    index=pd.DatetimeIndex(['2025-10-14T00:00:00Z','2025-10-14T01:00:00Z','2025-10-14T02:00:00Z',
        '2025-10-14T03:30:00Z','2025-10-14T04:30:00Z','2025-10-14T05:30:00Z'])
    result=compute_counterparty(bars(index),dict(timezone='Asia/Tokyo',currency='JPY'),None)
    assert result.index.equals(index)
    assert not any(c.startswith('session.') for c in result)


def test_future_prices_do_not_change_counterparty_prefix():
    source=bars(pd.date_range('2025-10-14',periods=180,freq='h',tz='UTC'))
    market=dict(timezone='Asia/Seoul',currency='KRW')
    full=compute_counterparty(source,market,None)
    short=compute_counterparty(source.iloc[:80],market,None)
    pd.testing.assert_frame_equal(full.iloc[:80],short)


def chart(symbol='2330.TW',currency='TWD',timezone='Asia/Taipei'):
    clock=int(pd.Timestamp('2025-10-14T01:00:00Z').timestamp())
    return dict(chart=dict(result=[dict(meta=dict(symbol=symbol,currency=currency,exchangeTimezoneName=timezone,dataGranularity='1h'),
        timestamp=[clock],indicators=dict(quote=[dict(open=[100.],high=[102.],low=[99.],close=[101.],volume=[10.])]))]))


@pytest.mark.parametrize('change',[dict(symbol='TSM'),dict(currency='USD'),dict(timezone='America/New_York')])
def test_no_implicit_adr_fx_or_timezone_substitution(change):
    item=dict(provider_symbol='2330.TW',currency='TWD',timezone='Asia/Taipei')
    with pytest.raises(ValueError):normalize_public_chart(chart(**change),item,pd.Timestamp('2025-10-14T00:00:00Z'),pd.Timestamp('2025-10-15T00:00:00Z'))


def test_graph_inventory_retains_one_legal_id_and_separate_parent():
    import scripts.pfe.graph.build_us_counterparty_graph as builder
    original=pd.DataFrame(dict(entity_id=['external:ase','external:spacex'],
        label=['ase','spacex'],provider_symbol=['3711.TW',None],currency=['TWD',None],
        market=['TW',None],calendar=['XTAI',None],timezone=['Asia/Taipei',None],
        cik=[None,None],listing_status=['listed_verified','unresolved_no_security_invented']))
    config=dict(price_entity_overrides={'external:ase':'external:ase_holding'},representation_updates={})
    facts=pd.DataFrame(columns=['subject','predicate','object','topology_eligible'])
    facts['topology_eligible']=facts.topology_eligible.astype(bool)
    result=builder.company_inventory(original,config,facts,None).set_index('entity_id')
    assert result.index.is_unique and len(result)==3
    assert result.loc['external:ase','provider_symbol'] is None
    assert result.loc['external:ase_holding','provider_symbol']=='3711.TW'
    assert result.loc['external:spacex','provider_symbol']=='SPCX'
