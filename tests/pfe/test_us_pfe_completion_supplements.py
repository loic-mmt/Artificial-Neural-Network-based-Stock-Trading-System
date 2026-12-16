import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3,12) or not (ROOT/".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+",allow_module_level=True)
sys.path[:0]=[str(ROOT),str(ROOT/'.cache/PFE/src')]
from scripts.pfe.graph.build_us_pfe_pagerank import converged_rank
from scripts.pfe.ohlcv.run_us_pfe_minute_worker import retryable
from scripts.pfe.ohlcv.prepare_us_pfe_actions import normalize_page


def test_native_pagerank_converges_with_finite_budget():
    from pfe.data.graph import GraphHistory,EDGE_COLUMNS,ISSUE_COLUMNS
    nodes=pd.DataFrame(dict(entity_id=['a','b','c'],node_type=['company']*3))
    rows=[]
    for a,b in [('a','b'),('b','a'),('c','a')]:
        row=dict.fromkeys(EDGE_COLUMNS);row.update(source_entity_id=a,target_entity_id=b,relation_type='supplier');rows.append(row)
    result=converged_rank(GraphHistory(nodes,pd.DataFrame(rows),pd.DataFrame(columns=ISSUE_COLUMNS)))
    assert result.pagerank_converged.eq(1).all()
    assert np.isclose(result.pagerank.sum(),1)


def test_supervisor_only_retries_explicit_windows_locks():
    assert retryable('PermissionError: [WinError 5] access denied')
    assert retryable('PermissionError: [WinError 32] busy')
    assert not retryable('ValueError: quota exhausted')
    assert not retryable('HTTP 403')


def test_missing_currency_quarantined_without_dropping_valid_action():
    row=dict(id=1,symbol='AAPL',effective_date='2025-11-10',dividend_amount=.26,currency='USD')
    request=dict(entity_id='issuer:AAPL',instrument_id='instrument:AAPL',symbol='AAPL')
    result,bad=normalize_page([row,dict(row,id=2,currency=None)],'dividend',request,'2026-10-16T00:00:00Z')
    assert len(result)==1 and len(bad)==1
    assert bad[0]['source_row']['currency'] is None
