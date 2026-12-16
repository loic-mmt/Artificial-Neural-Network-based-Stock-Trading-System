"""Sparse SEC alignments must match native per-decision PFE, including expiry."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3,12) or not (ROOT/".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+",allow_module_level=True)
sys.path[:0]=[str(ROOT),str(ROOT/".cache/PFE/src")]
import scripts.pfe.context.build_us_pfe_sec_sparse as sparse
from scripts.pfe.context.run_us_pfe_sec_fundamentals import acceptance_proxy


def fact(role,value,available="2025-05-01T20:00:00Z",**changes):
    row=dict(entity_id="company:a",source_id="sec",observation_date="2025-03-31",
        metric=f"{role}:2025Q1",value=value,unit="USD",revision_id=role+available,schema_version="1",
        published_at=None,accepted_at=available,available_at="2026-10-16T12:00:00Z",
        ingested_at="2026-10-16T12:00:00Z",availability_basis="receipt",point_in_time=False,
        financial_metric=role,taxonomy="us-gaap",concept=role,period_start="2025-01-01",
        period_end="2025-03-31",period_kind="quarter",basis="us_gaap",eps_basis=None,
        entity_scope="entity",currency="USD",statement_type="reported_actual")
    return row|changes


def test_acceptance_proxy_never_changes_receipt_or_claims_publication():
    facts=pd.DataFrame([fact("revenue",100)])
    out=acceptance_proxy(facts)
    assert out.available_at.iloc[0]==pd.Timestamp("2025-05-02T20:00:00Z")
    assert out.receipt_available_at.iloc[0]=="2026-10-16T12:00:00Z"
    assert out.published_at.isna().all() and not out.point_in_time.any()
    assert facts.available_at.iloc[0]=="2026-10-16T12:00:00Z"


def test_missing_acceptance_cannot_fill_history():
    facts=pd.DataFrame([fact("revenue",100,accepted_at=None)])
    out=acceptance_proxy(facts)
    assert out.available_at.iloc[0]=="2026-10-16T12:00:00Z"
    assert out.availability_basis.iloc[0]=="receipt"


@pytest.mark.parametrize("age",["550D","2D"])
def test_sparse_matches_direct_native_across_birth_midnight_revision_and_expiry(age):
    from pfe import compute_fundamental_features
    first=fact("revenue",100)
    revision=fact("revenue",110,"2025-05-03T12:00:00Z")
    profit=fact("net_income",10)
    facts=acceptance_proxy(pd.DataFrame([first,revision,profit]))
    index=pd.DatetimeIndex(["2025-05-02T19:00:00Z","2025-05-02T20:00:00Z",
        "2025-05-03T00:00:00Z","2025-05-03T13:00:00Z","2025-05-04T12:00:00Z",
        "2025-05-06T12:00:00Z","2025-05-06T12:00:00.000000001Z"])
    states=sparse.sparse_states(facts,index,entity_id="company:a",period="quarter",max_age=age)
    actual=sparse.align_states(states,index)
    expected=compute_fundamental_features(index,facts=facts,entity_id="company:a",period_kind="quarter",
        basis="us_gaap",currency="USD",max_age=age)
    expected=expected[[c for c in expected if c.startswith(("fundamentals.","mask.fundamentals."))]]
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in actual.dtypes)
    pd.testing.assert_frame_equal(actual,expected,check_freq=False,check_dtype=False)


def test_future_filing_cannot_change_prefix_values():
    index=pd.DatetimeIndex(["2025-05-02T21:00:00Z","2025-05-03T00:00:00Z"])
    initial=acceptance_proxy(pd.DataFrame([fact("revenue",100)]))
    future=acceptance_proxy(pd.DataFrame([fact("revenue",999,"2026-01-01T00:00:00Z")]))
    before=sparse.align_states(sparse.sparse_states(initial,index,entity_id="company:a",period="quarter"),index)
    after=sparse.align_states(sparse.sparse_states(pd.concat([initial,future],ignore_index=True),index,
        entity_id="company:a",period="quarter"),index)
    pd.testing.assert_frame_equal(before,after)


def test_sparse_cache_reuse_no_native_recalculation(tmp_path,monkeypatch):
    facts=acceptance_proxy(pd.DataFrame([fact("revenue",100)]))
    index=pd.DatetimeIndex(["2025-05-02T21:00:00Z"])
    a=sparse.cached_states(tmp_path,"1",facts,index,"company:a","quarter","recipe","facts")
    monkeypatch.setattr(sparse,"sparse_states",lambda *a,**k:(_ for _ in ()).throw(AssertionError("recomputed")))
    b=sparse.cached_states(tmp_path,"1",facts,index,"company:a","quarter","recipe","facts")
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
