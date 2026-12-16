from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from trading_system.experiments.post_open_intraday.config import StudyConfig,TrainConfig,tasks
from trading_system.experiments.post_open_intraday.artifacts import bind_recipe,read_json
from trading_system.data.post_open_intraday.sources import minute_daily,make_folds
from trading_system.data.post_open_intraday.features import asof_indices,partition_labels
from trading_system.data.post_open_intraday.dataset import FeatureStore,transform,fit_normalization
from trading_system.data.post_open_intraday.graphs import build_adjacencies,ETF


def test_grid_and_configuration_are_the_agreed_108():
    grid = tasks(StudyConfig())
    assert len(grid)==108
    assert sum(t["model"]=="fusion" for t in grid)==36
    assert len({tuple(t.values()) for t in grid})==108
    assert StudyConfig().features==1024 and TrainConfig().gru_layers==2
    with pytest.raises(ValueError):
        StudyConfig(features=1)
    with pytest.raises(ValueError):
        TrainConfig(epochs=0)


def test_recipe_tuple_roundtrip_and_changed_parameters_refused(tmp_path):
    recipe={"seeds":(1,7,19)}
    signature=bind_recipe(tmp_path,"recipe.json",recipe)
    assert bind_recipe(tmp_path,"recipe.json",recipe)==signature
    with pytest.raises(ValueError,match="changed"):
        bind_recipe(tmp_path,"recipe.json",{"seeds":(1,)})


def test_asof_never_reads_an_unfinished_hour_and_handles_arrow_time_units():
    source=pd.to_datetime(["2026-01-05T14:00Z","2026-01-05T15:00Z"]).as_unit("us")
    target=pd.to_datetime(["2026-01-05T13:30Z","2026-01-05T14:30Z","2026-01-05T15:00Z"])
    assert asof_indices(source,target).tolist()==[-1,0,1]
    assert asof_indices(source,pd.to_datetime(["2026-02-01T14:30Z"]),max_age="4D").tolist()==[-1]


def test_minute_open_does_not_depend_on_first_minute_hlc():
    day=pd.Timestamp("2026-01-05",tz="UTC")
    clock=pd.DataFrame({"date":[day],"open_at":[day+pd.Timedelta(hours=14,minutes=30)],
                        "close_at":[day+pd.Timedelta(hours=14,minutes=32)]})
    bars=pd.DataFrame({"timestamp":pd.date_range(clock.open_at.iloc[0],periods=2,freq="min").as_unit("us"),
        "open":[100.,101.],"high":[102.,103.],"low":[99.,100.],"close":[101.,102.],"volume":[1.,1.]})
    a=minute_daily(bars,clock,"A")
    bars.loc[0,["high","low","close"]]=[999.,1.,500.]
    b=minute_daily(bars,clock,"A")
    assert a.open.iloc[0]==b.open.iloc[0]==100.
    assert a.close.iloc[0]==b.close.iloc[0]==102.
    assert a.next_minute_open.iloc[0]==101.


def test_context_is_sessions_not_60_hours_and_gap_is_a_current_side_input(tiny_study):
    _,prepared,study,_,_,_=tiny_study
    from trading_system.experiments.post_open_intraday.run import partitions
    store=FeatureStore(prepared,study)
    part=partitions(prepared,store,"hourly1024",0)["train"]
    indices,batch=next(part.blocks("gru",2))
    assert batch["sequence"].shape[1]>study.context_sessions
    assert batch["sequence"].shape[2]==study.features-1
    before=batch["sequence"].copy()
    part.frame.loc[indices,"open_gap"]+=10
    _,changed=next(part.blocks("gru",2))
    np.testing.assert_array_equal(before,changed["sequence"])
    assert not np.array_equal(batch["open_gap"],changed["open_gap"])
    sample=transform(np.array([[np.nan,999.]]),{"mean":[0.,0.],"scale":[1.,1.]},12)
    np.testing.assert_equal(sample,[[0.,12.]])


def test_normalization_does_not_see_future_prices_or_side_inputs(tiny_study):
    _,prepared,study,_,frame,_=tiny_study
    store=FeatureStore(prepared,study)
    fold=read_json(prepared/"audit.json")["folds"][0]
    names=["x","z","m"]
    before=fit_normalization(store,names,frame,fold,"hourly1024")
    changed=frame.copy()
    changed.loc[changed.date.ge(pd.Timestamp(fold["train_end"])),"open_gap"]=1e20
    after=fit_normalization(store,names,changed,fold,"hourly1024")
    assert before==after


def test_labels_preserve_historical_contract_and_unknown_not_flat(tiny_study):
    _,prepared,study,_,frame,_=tiny_study
    fold=read_json(prepared/"audit.json")["folds"][0]
    result=partition_labels(frame,fold,study,"outer")
    assert result.Label_id.isin([0,1,2]).all()
    assert not result.loc[result.date.eq(result.date.max()),"_label_known"].any()
    assert result.attrs["post_open_label_contract"]["neutral_policy"]=="flat"
    assert result.attrs["post_open_label_contract"]["horizon_sessions"]==2
    from trading_system.labels.post_open_benchmark import build_post_open_labels
    reference=build_post_open_labels(frame,"volatility_position",horizon=study.horizon,
        volatility_window=study.volatility_window,long_threshold=study.long_threshold,
        short_threshold=study.short_threshold,exit_threshold=study.exit_threshold,
        min_holding_period=study.min_holding_period,cost_bps=study.cost_bps,
        partition_start=fold["outer_start"],partition_end=pd.Timestamp(fold["outer_end"])-pd.Timedelta(nanoseconds=1))
    reference=reference.loc[reference.date.ge(pd.Timestamp(fold["outer_start"])) &
                            reference.date.lt(pd.Timestamp(fold["outer_end"]))].reset_index(drop=True)
    pd.testing.assert_frame_equal(result[["Label_id","_label_known","target_position","fwd_ret"]],
                                  reference[["Label_id","_label_known","target_position","fwd_ret"]])


def test_graph_uses_only_previous_session_prices(tiny_study):
    _,_,study,_,frame,clock=tiny_study
    context=pd.DataFrame({"date":clock.date})
    rng=np.random.default_rng(2)
    for name in {"spy_close",*ETF.values()}:
        context[name]=100*np.exp(np.cumsum(rng.normal(0,.01,len(context))))
    config=replace(study,start=str(clock.date.iloc[5].date()),graph_rebalance=1)
    before,provenance=build_adjacencies(frame,context,clock,["A","B","C"],config)
    first=sorted(before)[0]
    changed=frame.copy()
    changed.loc[changed.date.ge(first),"adj_close"]*=2
    after,_=build_adjacencies(changed,context,clock,["A","B","C"],config)
    np.testing.assert_array_equal(before[first],after[first])
    assert pd.Timestamp(provenance[0]["source_end"])<clock.loc[clock.date.eq(first),"open_at"].iloc[0]
    assert np.isfinite(before[first]).all()


def test_new_selection_uses_morning_classes_and_no_validation_values():
    from trading_system.data.post_open_intraday.features import select_hourly
    dates=pd.date_range("2026-01-01",periods=70,freq="B",tz="UTC")
    rows=pd.DataFrame([(d,t,d+pd.Timedelta(hours=14,minutes=30),d+pd.Timedelta(hours=21))
        for d in dates for t in "ABCDE"],columns=["date","ticker","open_at","close_at"])
    rng=np.random.default_rng(1)
    values=rng.normal(size=(len(rows),6)).astype(np.float32)
    values[:,4]=1
    values[:,5]=np.nan
    columns=[{"name":f"x{i}","block":"ohlcv","family":f"family-{i%2}",
              "global_block":False,"is_presence_mask":False} for i in range(6)]
    labels=rows.loc[rows.date.lt(dates[45])].copy()
    labels["Label_id"]=np.arange(len(labels))%3
    labels["_label_known"]=True
    labels["label_end_date"]=labels.date+pd.Timedelta(days=1)
    config=replace(StudyConfig(),features=3)
    names,ranking=select_hourly(values,rows,columns,labels,config)
    values[rows.date.ge(dates[45])]=1e20
    again,_=select_hourly(values,rows,columns,labels,config)
    assert names==again and len(names)==2
    assert not set(names)&{"x4","x5"}
    assert ranking.selected.sum()==2


def test_canonical_daily_target_is_not_filled_from_missing_or_different_minutes(tiny_study,tmp_path):
    from trading_system.data.post_open_intraday.sources import build_prices
    _,_,study,_,prices,clock=tiny_study
    canonical=prices.drop(columns=["Label_id","_label_known","adj_open_target","open_gap"]).copy()
    canonical["date"]=canonical.date.dt.tz_localize(None)
    canonical["adj_close"]=canonical.close*.5
    path=tmp_path/"canonical.parquet"
    canonical.to_parquet(path,index=False)
    config=replace(study,start=str(clock.date.iloc[8].date()),daily_metadata=str(path))
    mapped={"hourly":{},"minute":{},"actions":{}}
    for ticker in "ABC":
        stamps=pd.DatetimeIndex([d+pd.Timedelta(hours=10) for d in clock.date])
        h=pd.DataFrame({"timestamp":stamps,"ticker":ticker,"open":50.,"high":51.,"low":49.,"close":50.,"volume":1.})
        hp=tmp_path/(ticker+"-h.parquet")
        h.to_parquet(hp,index=False)
        m=pd.DataFrame({"timestamp":[time for d in clock.date for time in (
            d+pd.Timedelta(hours=14,minutes=30),d+pd.Timedelta(hours=14,minutes=31),d+pd.Timedelta(hours=20,minutes=59))]})
        for col in ("open","high","low","close"):
            m[col]=777.
        m["volume"]=1.
        # A future minute hole must not shrink the canonical trained universe.
        m=m.loc[~m.timestamp.eq(clock.open_at.iloc[-1])]
        mp=tmp_path/(ticker+"-m.parquet")
        m.to_parquet(mp,index=False)
        mapped["hourly"][ticker]={"path":str(hp)}
        mapped["minute"][ticker]={"path":str(mp)}
    result,_,rejected,_=build_prices(tmp_path,tmp_path,clock,mapped,config)
    assert not rejected
    original=prices.set_index(["date","ticker"])
    got=result.set_index(["date","ticker"])
    np.testing.assert_array_equal(got.open,original.loc[got.index,"open"])
    np.testing.assert_allclose(got.adj_open_target,got.open*.5)
    assert got.minute_open.dropna().eq(777.).all()
    assert got.loc[(clock.date.iloc[-1],"A"),"minute_open"]!=got.loc[(clock.date.iloc[-1],"A"),"minute_open"]
