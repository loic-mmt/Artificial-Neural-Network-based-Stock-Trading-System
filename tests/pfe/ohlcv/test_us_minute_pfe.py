"""Minute collectors must preserve quota, exact clocks and source consistency."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3,12) or not (ROOT/".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+",allow_module_level=True)
sys.path[:0]=[str(ROOT),str(ROOT/".cache/PFE/src")]
import scripts.pfe.ohlcv.run_us_minute_pfe as minute


@pytest.fixture
def plan(): return json.loads(minute.PLAN.read_text(encoding="utf-8"))


def bars(start="2025-10-14T13:00:00Z",count=120):
    index=pd.date_range(start,periods=count,freq="min")
    prices=100+np.arange(count)/100
    return pd.DataFrame(dict(open=prices,high=prices+.05,low=prices-.05,close=prices+.01,volume=10.),index=index)


def test_native_intrabar_has_expected_287_columns_and_matches_hourly(plan):
    from pfe import enrich_bars,feature_backend
    data=bars()
    with feature_backend("cpp"): hourly=enrich_bars(data,"1h",source_frequency="1min")
    keys=pd.DataFrame(dict(timestamp=hourly.index,ticker="A",structural_bar_close=hourly.index+pd.Timedelta("1h")))
    feature,native=minute.intrabar_features(data,keys,hourly,plan)
    assert len(native.columns)-6==287
    assert len(feature.columns)==300
    assert feature["intrabar.mask.h1_matches_ohlcv"].eq(1).all()
    assert feature["intrabar.mask.point_in_time"].eq(0).all()


def test_mismatching_hourly_path_and_session_features_masked(plan):
    from pfe import enrich_bars,feature_backend
    data=bars()
    with feature_backend("cpp"): hourly=enrich_bars(data,"1h",source_frequency="1min")
    keys=pd.DataFrame(dict(timestamp=hourly.index,ticker="A",structural_bar_close=hourly.index+pd.Timedelta("1h")))
    hourly.loc[hourly.index[0],"volume"]+=10
    feature,_=minute.intrabar_features(data,keys,hourly,plan)
    assert feature["intrabar.mask.h1_matches_ohlcv"].iloc[0]==0
    assert feature.filter(regex=r"^intrabar\.path\.").iloc[0].isna().all()
    assert feature.filter(regex=r"^minute_session\.").iloc[0].isna().all()
    assert feature["intrabar.quality.observed_bars"].iloc[0]==60


def test_session_open_and_opening_range_are_not_available_early():
    data=bars()
    values=minute.session_features(data)
    assert values.loc[:"2025-10-14T13:29:00Z"].isna().all().all()
    assert values.loc[:"2025-10-14T13:43:00Z"].filter(like="opening_range").isna().all().all()
    assert pd.notna(values.loc[pd.Timestamp("2025-10-14T13:44:00Z"),"session.opening_range_high"])


@pytest.mark.parametrize("length",[20,40,45,60,100])
def test_minute_session_future_invariance(length):
    data=bars()
    complete=minute.session_features(data).iloc[:length]
    prefix=minute.session_features(data.iloc[:length])
    pd.testing.assert_frame_equal(complete,prefix)


def test_missing_last_minute_does_not_forward_fill_session_values(plan):
    from pfe import enrich_bars,feature_backend
    data=bars().drop(pd.Timestamp("2025-10-14T13:59:00Z"))
    with feature_backend("cpp"): hourly=enrich_bars(data,"1h",source_frequency="1min")
    keys=pd.DataFrame(dict(timestamp=hourly.index,ticker="A",structural_bar_close=hourly.index+pd.Timedelta("1h")))
    values,_=minute.intrabar_features(data,keys,hourly,plan)
    assert values.filter(regex=r"^minute_session\.").iloc[0].isna().all()
    assert values["intrabar.quality.coverage"].iloc[0]<1


def test_minute_normalization_keeps_holes_and_rejects_wrong_symbol():
    start=pd.Timestamp("2025-10-14T13:00:00Z"); end=start+pd.Timedelta("1h")
    rows=[dict(ts=t.isoformat(),symbol="A",open=1.,high=1.1,low=.9,close=1.,volume=1.)
          for t in (start,start+pd.Timedelta("2min"))]
    out=minute.normalize_minute(rows,start,end,"A")
    assert len(out)==2 and out.index[1]-out.index[0]==pd.Timedelta("2min")
    with pytest.raises(ValueError,match="mixed symbols"):
        minute.normalize_minute(rows,start,end,"B")


def test_quota_margin_and_entitlements_checked(plan):
    usage=dict(calls_per_minute=200,max_rows_per_request=5000,historical_data_months=-1,
        bytes_cap_week=20*1024**3,bytes_used_week=0,bytes_cap_month=50*1024**3,bytes_used_month=0)
    minute.check_quota(usage,plan)
    usage["bytes_used_week"]=usage["bytes_cap_week"]-1000
    with pytest.raises(ValueError,match="reserved margin"): minute.check_quota(usage,plan)


def test_byte_budget_is_persistent_and_crash_conservative(tmp_path,plan,monkeypatch):
    monkeypatch.setattr(minute.time,"sleep",lambda _:None)
    class Failed:
        def get(self,*args,**kwargs): raise ValueError("failed before known receipt")
    budget=minute.Budget(tmp_path,plan)
    with pytest.raises(ValueError): budget.get(Failed(),"/candles",{},cap=1000)
    again=minute.Budget(tmp_path,plan)
    assert again.state["bytes"]==1000 and again.state["requests"]==1
    limited=dict(plan,max_total_response_bytes=1000)
    with pytest.raises(ValueError,match="budget exhausted"):
        minute.Budget(tmp_path,limited).get(Failed(),"/candles",{},cap=1000)


def test_collection_uses_utc_without_suffix_and_reuses_pages(tmp_path,plan):
    from pfe.data.storage import RawStore
    from pfe.data.qualification import DiscoveryResponse
    requested=[]
    data=bars(start="2025-10-14T13:00:00Z",count=60)
    rows=[dict(symbol="A",ts=t.isoformat(),**row.to_dict()) for t,row in data.iterrows()]
    class Transport:
        def get(self,endpoint,params,max_bytes):
            requested.append(params)
            return DiscoveryResponse(rows if len(requested)==1 else [],byte_count=1000)
    class Budget:
        def get(self,transport,endpoint,params): return transport.get(endpoint,params,max_bytes=100000)
    store=RawStore(tmp_path/"raw",max_page_bytes=16777216)
    first=minute.collect_ticker(tmp_path,dict(ticker="A",provider_symbol="A"),plan,Transport(),store,Budget())
    before=len(requested)
    again=minute.collect_ticker(tmp_path,dict(ticker="A",provider_symbol="A"),plan,Transport(),store,Budget())
    assert first==again and len(requested)==before
    assert requested[0]["dataset"]=="stocks" and requested[0]["timeframe"]=="1m"
    assert requested[0]["start"]=="2025-10-07T00:00:00"
    assert first["target_rows"]==60
