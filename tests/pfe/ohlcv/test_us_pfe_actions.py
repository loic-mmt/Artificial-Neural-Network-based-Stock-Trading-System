import sys
from pathlib import Path
import pandas as pd
import pytest
ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3,12) or not (ROOT/".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+",allow_module_level=True)
sys.path[:0]=[str(ROOT),str(ROOT/'.cache/PFE/src')]
from scripts.pfe.ohlcv.run_us_pfe_actions import mapped_splits,MAPS
from pfe.data.corporate_actions import adapt_lse_actions


def test_split_direction_and_no_created_at_backdating():
    rows=mapped_splits([dict(id=1,symbol='NFLX',split_from=1,split_to=10,
        effective_date='2025-11-17',created_at='2026-04-13 18:19:17')])
    result=adapt_lse_actions(rows,action_type='split',entity_id='issuer:nflx',instrument_id='stock:nflx',
        received_at='2026-10-16T00:00:00Z',field_map=MAPS['split'],ratio_convention='new_per_old',expected_symbol='NFLX')
    assert result.ratio.iloc[0]==10 and result.published_at.isna().all()
    assert result.available_at.eq(pd.Timestamp('2026-10-16T00:00:00Z')).all()


@pytest.mark.parametrize('bad',[0,-1,None,True,float('nan')])
def test_unqualified_ratio_rejected(bad):
    with pytest.raises(ValueError): mapped_splits([dict(split_from=bad,split_to=10)])


def test_dividend_date_is_not_announcement_instant_or_qualified_share_basis():
    result=adapt_lse_actions([dict(id=2,symbol='AAPL',effective_date='2025-11-10',
        dividend_amount=.26,currency='USD',declaration_date='2025-10-30')],action_type='dividend',
        entity_id='issuer:aapl',instrument_id='stock:aapl',received_at='2026-10-16T00:00:00Z',
        field_map=MAPS['dividend'],expected_symbol='AAPL')
    assert result.announcement_at.isna().all() and result.dividend_basis.eq('unknown').all()
