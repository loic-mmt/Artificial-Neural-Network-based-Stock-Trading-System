from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from trading_system.artifacts.multimodal_study import atomic_write_json
from trading_system.data.post_open_intraday.features import ns
from trading_system.experiments.post_open_intraday.config import StudyConfig,TrainConfig


@pytest.fixture
def tiny_study(tmp_path):
    output = tmp_path/"study"
    prepared = output/"prepared"
    (prepared/"clock").mkdir(parents=True)
    (prepared/"store").mkdir()
    (prepared/"fold-0").mkdir()
    rng = np.random.default_rng(19)
    days = pd.date_range("2026-01-05",periods=18,freq="B",tz="UTC")
    clock = pd.DataFrame({"date":days,"open_at":days+pd.Timedelta(hours=14,minutes=30),
                          "close_at":days+pd.Timedelta(hours=21)})
    clock.to_parquet(prepared/"clock/schedule.parquet",index=False)
    tickers = ["A","B","C"]
    study = StudyConfig(start=str(days[4].date()),development_end=str((days[-1]+pd.Timedelta(days=1)).date()),
        holdout_end="2026-05-01",context_sessions=2,features=4,baseline_features=3,horizon=2,
        volatility_window=3,min_holding_period=1,gap_sessions=0,n_folds=1,graph_lookback=3,
        graph_neighbors=1,graph_rebalance=2,seeds=(1,))
    config = TrainConfig(epochs=2,patience=5,hidden_size=4,dropout=.2,asset_batch=2,device="cpu")
    fold = {"fold":0,"train_start":days[4].isoformat(),"train_end":days[9].isoformat(),
        "inner_start":days[10].isoformat(),"inner_end":days[13].isoformat(),
        "outer_start":days[14].isoformat(),"outer_end":(days[-1]+pd.Timedelta(days=1)).isoformat()}
    atomic_write_json(prepared/"audit.json",{"tickers":tickers,"folds":[fold]})
    atomic_write_json(prepared/"store/columns.json",{"node":["x","z"],"market":["m"]})
    atomic_write_json(prepared/"baseline-columns.json",["a","b"])
    np.save(prepared/"baseline.npy",rng.normal(size=(len(days),3,2)).astype(np.float32))
    stamps = pd.DatetimeIndex([day+pd.Timedelta(hours=h) for day in days for h in (10,11,12,13)])
    np.save(prepared/"store/market-times.npy",ns(stamps)+pd.Timedelta(hours=1).value)
    np.save(prepared/"store/market.npy",rng.normal(size=(len(stamps),1)).astype(np.float32))
    for ticker in tickers:
        np.save(prepared/"store"/(ticker+"-times.npy"),ns(stamps)+pd.Timedelta(hours=1).value)
        np.save(prepared/"store"/(ticker+".npy"),rng.normal(size=(len(stamps),2)).astype(np.float32))
    selection = {"hourly1024":["x","z","m"],"daily32":["a","b"],"fold":fold}
    atomic_write_json(prepared/"fold-0/selection.json",selection)
    for condition,width in (("hourly1024",3),("daily32",2)):
        atomic_write_json(prepared/f"fold-0/{condition}-normalization.json",{
            "history":{"mean":[0.]*width,"scale":[1.]*width},
            "open_gap":{"mean":[0.],"scale":[1.]},"clip":12.})
    adjacency = np.ones((len(days),3,3),dtype=np.float32)/3
    np.save(prepared/"adjacency.npy",adjacency)
    atomic_write_json(prepared/"graph-provenance.json",[{"date":d.isoformat()} for d in days])
    prices = []
    for j,ticker in enumerate(tickers):
        opening = 100*np.exp(np.cumsum(rng.normal(.001,.01,len(days))))
        for i,day in enumerate(days):
            prices.append({"date":day,"ticker":ticker,"open_at":clock.open_at.iloc[i],
                "close_at":clock.close_at.iloc[i],"open":opening[i],"close":opening[i]*1.001,
                "adj_close":opening[i]*1.001,"adj_open_target":opening[i],"high":opening[i]*1.01,
                "low":opening[i]*.99,"volume":1000.,"open_gap":rng.normal(0,.01),
                "next_minute_open":opening[i]*1.0001,"Label_id":(i+j)%3,"_label_known":True,
                "split_event":False,"label_price_unknown":False,"sector":"Technology","industry":"Software"})
    frame = pd.DataFrame(prices).sort_values(["date","ticker"]).reset_index(drop=True)
    frame.to_parquet(prepared/"prices.parquet",index=False)
    for split in ("train","inner","outer"):
        part = frame.loc[frame.date.ge(pd.Timestamp(fold[split+"_start"])) & frame.date.lt(pd.Timestamp(fold[split+"_end"]))]
        part.to_parquet(prepared/f"fold-0/{split}.parquet",index=False)
    atomic_write_json(prepared/"prepared.json",{"signature":"synthetic","outputs":{"audit.json":"fixture_only"}})
    atomic_write_json(prepared/"preparation-recipe.json",{"synthetic":True})
    return output,prepared,study,config,frame,clock
