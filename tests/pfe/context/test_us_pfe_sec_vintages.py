"""Do not lose accepted SEC vintages, choose ambiguous values, or invent receipt times."""
import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3,12) or not (ROOT/".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+",allow_module_level=True)
sys.path[:0]=[str(ROOT),str(ROOT/'.cache/PFE/src')]
from scripts.pfe.context.prepare_us_pfe_sec_vintages import prepare_payload


def data(conflict=False):
    a='0000000001-25-000001';b='0000000001-25-000002'
    filings=pd.DataFrame(dict(accession=[a,b],published_at=[None,None],
        accepted_at=pd.to_datetime(['2025-01-01T12:00:00Z','2025-02-01T12:00:00Z'])))
    rows=[dict(end='2024-12-31',val=10,accn=a,filed='2025-01-01'),
        dict(end='2024-12-31',val=20,accn=b,filed='2025-02-01')]
    bad=[dict(rows[0],val=99),rows[0]]
    concepts={'Assets':{'units':{'USD':rows}},'Liabilities':{'units':{'USD':bad if conflict else rows}}}
    return dict(cik=1,facts={'us-gaap':concepts}),filings


def test_keeps_accepted_versions_and_real_receipt():
    payload,filings=data()
    facts,bad=prepare_payload(payload,filings,'2026-10-16T00:00:00Z')
    assert not bad and len(facts)==4
    assert facts.available_at.nunique()==2
    assert facts.receipt_available_at.eq(pd.Timestamp('2026-10-16T00:00:00Z')).all()
    assert facts.published_at.isna().all() and not facts.point_in_time.any()


def test_ambiguous_concept_quarantined_without_losing_good_concept():
    payload,filings=data(True)
    facts,bad=prepare_payload(payload,filings,'2026-10-16T00:00:00Z')
    assert set(facts.concept)=={'Assets'} and len(bad)==1
    assert bad[0]['concept']=='Liabilities'
    assert len(payload['facts']['us-gaap']['Liabilities']['units']['USD'])==2


def test_out_of_scope_invalid_old_fact_does_not_poison_selected_filings():
    payload,filings=data()
    payload['facts']['us-gaap']['Assets']['units']['USD'].append(
        dict(end='2000-12-31',val=True,accn='0000000001-01-000001'))
    facts,bad=prepare_payload(payload,filings,'2026-10-16T00:00:00Z')
    assert not bad and len(facts)==4
