"""Completion sidecars retain causal clocks, immutable sources and honest holes."""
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
import scripts.pfe.us_pfe_completion_common as common
import scripts.pfe.build_us_pfe_completion as build
import scripts.pfe.download_us_pfe_completion as download


@pytest.fixture(scope="module")
def calendar():
    return build.schedule()


def sample_daily():
    return pd.DataFrame(dict(date=pd.to_datetime(["2025-10-13","2025-10-14"]),ticker="A",
        open=[100.,101.],high=[102.,103.],low=[99.,100.],close=[101.,102.],volume=[10.,11.]))


def test_daily_does_not_use_same_day_close_before_availability(calendar):
    data=sample_daily()
    decisions=pd.DatetimeIndex(["2025-10-14T03:59:59Z","2025-10-14T04:00:00Z"])
    out=build.daily_quality(data,decisions,calendar,"A")
    assert out["daily.mask.fresh"].tolist()==[0.,1.]
    assert out["daily.quality.feature_eligible"].iloc[0] is np.nan or pd.isna(out["daily.quality.feature_eligible"].iloc[0])
    assert out["daily.quality.feature_eligible"].iloc[1]==1
    assert out["daily.quality.session_complete"].isna().all()
    assert out["daily.mask.point_in_time"].eq(0).all()


def test_daily_future_row_does_not_modify_prefix(calendar):
    data=sample_daily()
    decisions=pd.DatetimeIndex(["2025-10-14T12:00:00Z"])
    pd.testing.assert_frame_equal(build.daily_quality(data,decisions,calendar,"A"),
        build.daily_quality(data.iloc[:1],decisions,calendar,"A"))


def test_daily_stale_quality_is_masked_but_age_visible(calendar):
    out=build.daily_quality(sample_daily(),pd.DatetimeIndex(["2025-10-30T12:00:00Z"]),calendar,"A")
    assert out["daily.mask.fresh"].iloc[0]==0
    assert pd.isna(out["daily.quality.price_complete"].iloc[0])
    assert out["daily.quality.age_seconds"].iloc[0]>4*86400


@pytest.mark.parametrize("field,value",[("high",1.),("volume",-1.),("close",np.inf)])
def test_daily_invalid_known_data_rejected(calendar,field,value):
    data=sample_daily()
    data.loc[0,field]=value
    with pytest.raises(ValueError):
        build.daily_quality(data,pd.DatetimeIndex(["2025-10-14T12:00:00Z"]),calendar,"A")


def test_recipe_changed_input_refused_and_receipt_clock_preserved(tmp_path):
    source=tmp_path/"input.json"
    source.write_text("{}",encoding="utf-8")
    output=tmp_path/"out"
    original=common.recipe(output,[source],resume=False,code_paths=[source])
    assert common.recipe(output,[source],resume=True,code_paths=[source])==original
    source.write_text('{"changed":true}',encoding="utf-8")
    with pytest.raises(ValueError,match="Changed completion recipe"):
        common.recipe(output,[source],resume=True,code_paths=[source])


def test_single_writer_lock_and_cleanup(tmp_path):
    with common.locked(tmp_path):
        with pytest.raises(ValueError,match="writer lock"):
            with common.locked(tmp_path): pass
    assert not (tmp_path/".writer.lock").exists()


def test_saved_block_resume_and_report_counts(tmp_path):
    index=pd.DatetimeIndex(["2025-10-14T08:00:00Z"])
    values=pd.DataFrame({"sample.value":[np.nan],"sample.mask.observed":[0.]},index=index)
    first=common.save_stage(tmp_path,"local","A",values,"recipe",{"key":"hash"})
    path=tmp_path/"local"/first["features"]["path"]
    before=path.stat().st_mtime_ns
    assert common.save_stage(tmp_path,"local","A",values,"recipe",{"key":"hash"})==first
    assert path.stat().st_mtime_ns==before
    panel=pd.read_parquet(path)
    assert panel.structural_bar_close.iloc[0]==index[0]+pd.Timedelta("1h")
    report=common.stage_report(tmp_path,"local",expected=1,receipts=[first])
    assert report["all_missing"]==1 and report["columns"]==2


def test_raw_capture_reuses_original_receipt_without_network(tmp_path):
    from pfe.data.http import HTTPResponse
    class Transport:
        count=0
        def get(self,*args,**kwargs):
            self.count+=1
            return HTTPResponse(b"official evidence","2026-10-16T10:00:00Z")
    transport=Transport()
    a=download.raw_capture(tmp_path,"source","https://example.org/official",transport,max_bytes=1024)
    b=download.raw_capture(tmp_path,"source","https://example.org/official",transport,max_bytes=1024)
    assert a==b and transport.count==1
    with pytest.raises(ValueError,match="Changed raw capture"):
        download.raw_capture(tmp_path,"source","https://example.org/other",transport,max_bytes=1024)


def test_ucdp_csv_keeps_receipt_not_occurrence_and_original_version():
    body=b'id,conflict_new_id,country_id,region,type_of_violence,date_start,date_end,best,low,high,country\n1,100,2,Europe,1,2025-10-14,2025-10-14,2,1,3,Example\n'
    out=download.normalize_ucdp_csv(body,received_at="2026-10-16T10:00:00Z",version="25.01.25.12")
    assert len(out)==1
    assert out.available_at.iloc[0]==pd.Timestamp("2026-10-16T10:00:00Z")
    assert out.observation_date.iloc[0]=="2025-10-14"
    assert out.provider_version.iloc[0]=="25.01.25.12"
    assert out.published_at.isna().all() and not out.point_in_time.any()


def test_ucdp_wrong_schema_and_over_budget_are_rejected():
    with pytest.raises(ValueError,match="schema"):
        download.normalize_ucdp_csv(b"foo\n1\n",received_at="2026-10-16T10:00:00Z",version="26.0.8")
    with pytest.raises(ValueError,match="row budget"):
        download.normalize_ucdp_csv(b"foo\n1\n2\n",received_at="2026-10-16T10:00:00Z",version="26.0.8",maximum_rows=1)


def test_ucdp_invalid_bounds_are_unknown_not_reordered_or_dropped():
    body=b'id,conflict_new_id,country_id,region,type_of_violence,date_start,date_end,best,low,high,country\n1,100,2,Europe,1,2025-10-14,2025-10-14,5,0,0,Example\n'
    out=download.normalize_ucdp_csv(body,received_at="2026-10-16T10:00:00Z",version="25.01.25.12")
    assert len(out)==1 and out.iloc[0].value["best"]==5
    assert out.iloc[0].value["low"] is None and out.iloc[0].value["high"] is None
    assert out["quality.invalid_death_bounds"].iloc[0]
    assert out.original_high.iloc[0]==0


def test_capture_error_never_echoes_secret(tmp_path,monkeypatch):
    import dotenv
    monkeypatch.setattr(dotenv,"dotenv_values",lambda path:{"FRED_API_KEY":"dummy-secret-key"})
    monkeypatch.delenv("FRED_API_KEY",raising=False)
    def fail(*args,**kwargs):
        raise ValueError("failed https://example.org/?api_key=dummy-secret-key dummy-secret-key")
    monkeypatch.setattr(download,"collect_one",fail)
    report=download.collect(tmp_path,resume=False,only=["cot_es"])
    text=json.dumps(report)
    assert "dummy-secret-key" not in text and "api_key=" not in text
    assert report["sources"]["cot_es"]["status"]=="failed"


def test_configuration_has_no_inferred_exposures_or_publication_calendar():
    conf=common.config()
    assert conf["cot"]["market_code"]=="13874A"
    assert "publication_times" not in conf["cot"]
    assert conf["fred_series"]["DEXUSEU"]["quote"]=="USD per EUR"
    assert conf["fred_series"]["DEXJPUS"]["quote"]=="JPY per USD"
    assert all("publication" not in item for item in conf["ucdp"])


def test_infinite_values_never_reach_features():
    with pytest.raises(ValueError,match="Infinite"):
        common.numeric(pd.DataFrame({"x":[np.inf]}))
