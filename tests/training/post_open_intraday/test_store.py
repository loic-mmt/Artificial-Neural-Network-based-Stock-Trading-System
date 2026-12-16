from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_system.artifacts.multimodal_study import atomic_write_json,sha256_file
from trading_system.data.post_open_intraday import features
from trading_system.data.post_open_intraday.dataset import FeatureStore
from trading_system.data.post_open_intraday.warmup import import_verified_warmup
from trading_system.experiments.post_open_intraday.artifacts import read_json


def test_absent_optional_ticker_sidecar_stays_unknown(tmp_path,monkeypatch):
    blocks=[SimpleNamespace(name=name,path=name,folder="features",global_block=global_)
            for name,global_ in (("local",False),("options",False),("macro",True))]
    monkeypatch.setattr(features,"BLOCKS",blocks)
    clock=pd.date_range("2025-10-14",periods=3,freq="h",tz="UTC")
    records=[]
    for block in blocks:
        folder=tmp_path/block.path/block.folder
        folder.mkdir(parents=True)
        name=block.name+".value"
        records.append({"name":name,"block":block.name,"global_block":block.global_block,"family":"test"})
        if block.name!="options":
            pd.DataFrame({"timestamp":clock,"structural_bar_close":clock+pd.Timedelta(hours=1),
                          name:[1.,2.,3.]}).to_parquet(folder/("global.parquet" if block.global_block else "A.parquet"))
    output=tmp_path/"ready"
    output.mkdir()
    config=SimpleNamespace(development_end="2026-07-14",start="2025-10-14")
    features.write_store(tmp_path,output,{"A":pd.DataFrame({"timestamp":clock})},records,
                         [[r["name"] for r in records]],{},config,clock[0],{})
    names=read_json(output/"store/columns.json")["node"]
    matrix=np.load(output/"store/A.npy")
    assert np.isnan(matrix[:,names.index("options.value")]).all()
    np.testing.assert_array_equal(matrix[:,names.index("local.value")],[1.,2.,3.])


def test_snapshot_store_reads_only_last_row_without_changing_values(tiny_study):
    _,prepared,study,_,_,_=tiny_study
    store=FeatureStore(prepared,study)
    selection=read_json(prepared/"fold-0/selection.json")
    frame=pd.read_parquet(prepared/"fold-0/train.parquet")
    row=frame.iloc[0]
    for condition in ("daily32","hourly1024"):
        if condition=="daily32":
            fetch=lambda **kwargs:store.daily(row.ticker,row.date,selection[condition],**kwargs)
        else:
            fetch=lambda **kwargs:store.hourly(row.ticker,store.start_at(row.date),row.open_at.value,
                                              selection[condition],**kwargs)
        whole=fetch()
        snapshot=fetch(last_only=True)
        assert len(snapshot)==1 and len(whole)>1
        np.testing.assert_array_equal(snapshot,whole[-1:])


def test_sparse_ticker_snapshot_uses_current_global_context_not_its_last_trade(tiny_study):
    _,prepared,study,_,_,_=tiny_study
    store=FeatureStore(prepared,study)
    row=pd.read_parquet(prepared/"fold-0/train.parquet").iloc[0]
    decision=row.open_at.value
    day_start=row.date.value
    keep=store.times["A"]<day_start
    store.times["A"]=store.times["A"][keep]
    store.nodes["A"]=store.nodes["A"][keep]
    names=["x","z","m"]
    start=store.start_at(row.date)
    historical=store.hourly("A",start,decision,names)
    snapshot=store.hourly("A",start,decision,names,last_only=True)
    liquid=store.hourly("B",start,decision,names,last_only=True)
    last_market=np.searchsorted(store.market_times,decision,side="right")-1
    assert store.times["A"][-1]<store.market_times[last_market]
    assert historical[-1,2]!=store.market[last_market,0]
    np.testing.assert_array_equal(snapshot[0,:2],historical[-1,:2])
    assert snapshot[0,2]==liquid[0,2]==store.market[last_market,0]
    # An unfinished/future market observation must never enter either input.
    store.market=np.array(store.market,copy=True)
    store.market[store.market_times>decision]=1e20
    np.testing.assert_array_equal(snapshot,store.hourly("A",start,decision,names,last_only=True))
    np.testing.assert_array_equal(historical,store.hourly("A",start,decision,names))


def test_snapshot_stale_global_is_unknown_without_erasing_known_node(tiny_study):
    _,prepared,study,_,_,_=tiny_study
    store=FeatureStore(prepared,study)
    row=pd.read_parquet(prepared/"fold-0/train.parquet").iloc[-1]
    decision=row.open_at.value
    keep=store.market_times<decision-pd.Timedelta(days=5).value
    store.market_times=store.market_times[keep]
    store.market=store.market[keep]
    snapshot=store.hourly(row.ticker,store.start_at(row.date),decision,["x","m"],last_only=True)
    assert np.isfinite(snapshot[0,0]) and np.isnan(snapshot[0,1])


@pytest.mark.parametrize("invalid",[None,"scores","names"])
def test_warmup_reuse_checks_source_receipts_and_preserves_provenance(tmp_path,invalid):
    root=next(p for p in Path(__file__).resolve().parents if (p/"pyproject.toml").exists())
    dependencies=("scripts/training/prepare_post_open_support.py",
                  "scripts/pfe/ohlcv/build_us_hourly_pfe_features.py",
                  "scripts/pfe/ohlcv/download_us_hourly_pfe.py")
    source=tmp_path/"old/prepared/warmup"
    source.mkdir(parents=True)
    raw=tmp_path/"raw.parquet"
    raw.write_bytes(b"raw test fixture")
    request={"stage":"warmup","output":str(source),"pfe_checkout":str(root/".cache/PFE"),
             "start":"2025-07-14","end":"2025-10-14","names":["feature"],
             "sources":{"A":{"path":str(raw),"sha256":sha256_file(raw)}}}
    old_request=source.parent/"support-warmup.json"
    atomic_write_json(old_request,request)
    atomic_write_json(source.parent/"preparation-recipe.json",{"code":{p:sha256_file(root/p) for p in dependencies}})
    atomic_write_json(source/"runtime.json",{"helper_sha256":sha256_file(root/dependencies[0])})
    prefix=source/"A.parquet"
    prefix.write_bytes(b"registered computed prefix")
    atomic_write_json(source/"A.json",{"sha256":sha256_file(prefix),"identity":{
        "source":request["sources"]["A"]["sha256"],"start":request["start"],"end":request["end"],
        "names":request["names"],"request_sha256":sha256_file(old_request)}})
    output=tmp_path/"new/prepared"
    output.mkdir(parents=True)
    new={**request,"output":str(output/"warmup")}
    if invalid:
        if invalid=="scores":
            prefix.write_bytes(b"changed")
        else:
            new["names"]=["different"]
        with pytest.raises(ValueError,match="Warmup reuse"):
            import_verified_warmup(root,output,new,source)
        assert not (output/"warmup").exists()
        return
    import_verified_warmup(root,output,new,source)
    copied=read_json(output/"warmup/A.json")
    assert copied["identity"]["request_sha256"]==sha256_file(output/"support-warmup.json")
    assert copied["reused_from"]["request_sha256"]==sha256_file(old_request)
    assert sha256_file(output/"warmup/A.parquet")==sha256_file(prefix)
    import_verified_warmup(root,output,new,source)
