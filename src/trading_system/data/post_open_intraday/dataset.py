"""Memory-mapped observations; context is sixty sessions, not sixty H1 rows."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from trading_system.training.pfe_screening import read_json
from .sources import utc
from .features import ns


class Moments:
    def __init__(self, width):
        self.count = np.zeros(width, dtype=np.int64)
        self.mean = np.zeros(width)
        self.m2 = np.zeros(width)

    def add(self, values):
        finite = np.isfinite(values)
        count = finite.sum(axis=0)
        mean = np.divide(np.where(finite,values,0).sum(axis=0,dtype=float),count,
                         out=np.zeros(len(count)),where=count>0)
        m2 = np.where(finite,np.square(values-mean),0).sum(axis=0,dtype=float)
        total = self.count + count
        delta = mean-self.mean
        self.m2 += m2 + delta**2 * np.divide(self.count*count,total,out=np.zeros(len(count)),where=total>0)
        self.mean += delta * np.divide(count,total,out=np.zeros(len(count)),where=total>0)
        self.count = total

    def result(self):
        variance = np.divide(self.m2,self.count,out=np.zeros(len(self.count)),where=self.count>0)
        scale = np.sqrt(np.maximum(variance,0))
        scale = np.where(np.isfinite(scale)&(scale>1e-12),scale,1.)
        return {"mean":self.mean.tolist(),"scale":scale.tolist(),"observed":self.count.tolist()}


def transform(values, normalization, clip):
    mean, scale = np.asarray(normalization["mean"]),np.asarray(normalization["scale"])
    result = (np.asarray(values,dtype=float)-mean)/scale
    return np.clip(np.where(np.isfinite(result),result,0),-clip,clip).astype(np.float32)


class FeatureStore:
    def __init__(self, directory, config):
        self.root = Path(directory)
        self.config = config
        registry = read_json(self.root/"store/columns.json")
        self.node_names,self.market_names = registry["node"],registry["market"]
        self.node_lookup = {n:i for i,n in enumerate(self.node_names)}
        self.market_lookup = {n:i for i,n in enumerate(self.market_names)}
        self.market = np.load(self.root/"store/market.npy",mmap_mode="r",allow_pickle=False)
        self.market_times = np.load(self.root/"store/market-times.npy",mmap_mode="r",allow_pickle=False)
        self.clock = pd.read_parquet(self.root/"clock/schedule.parquet")
        self.baseline = np.load(self.root/"baseline.npy",mmap_mode="r",allow_pickle=False)
        self.baseline_names = read_json(self.root/"baseline-columns.json")
        self.baseline_lookup = {n:i for i,n in enumerate(self.baseline_names)}
        self.tickers = read_json(self.root/"audit.json")["tickers"]
        self.nodes,self.times = {},{}
        for ticker in self.tickers:
            self.nodes[ticker] = np.load(self.root/"store"/(ticker+".npy"),mmap_mode="r",allow_pickle=False)
            self.times[ticker] = np.load(self.root/"store"/(ticker+"-times.npy"),mmap_mode="r",allow_pickle=False)

    def start_at(self, date):
        index = pd.DatetimeIndex(self.clock.date).get_indexer([utc(date)])[0]
        if index < self.config.context_sessions:
            raise ValueError("Incomplete sixty-session context")
        # Includes the preceding sixty completed sessions plus today's known premarket.
        return pd.Timestamp(self.clock.open_at.iloc[index-self.config.context_sessions]).normalize().value

    def hourly(self, ticker, start, decision, names, *, last_only=False):
        times = self.times[ticker]
        a,b = np.searchsorted(times,[start,decision],side="right")
        if b<=a:
            raise ValueError("No known H1 observations in requested context")
        if last_only:
            a = b-1
        queried = times[a:b]
        result = np.empty((len(queried),len(names)),dtype=np.float32)
        ni = [(j,self.node_lookup[n]) for j,n in enumerate(names) if n in self.node_lookup]
        gi = [(j,self.market_lookup[n]) for j,n in enumerate(names) if n in self.market_lookup]
        if len(ni)+len(gi)!=len(names):
            raise ValueError("Selection contains an unregistered feature")
        if ni:
            out,source = zip(*ni)
            result[:,out] = self.nodes[ticker][a:b,list(source)]
            if last_only and decision-queried[-1] > pd.Timedelta(days=4).value:
                result[:,out] = np.nan
        if gi:
            out,source = zip(*gi)
            # A morning GNN snapshot observes public context at the decision,
            # independently of the last trade/bar of this particular ticker.
            # GRU sequence rows retain their original historical as-of clocks.
            market_queries = np.asarray([decision],dtype=np.int64) if last_only else queried
            indices = np.searchsorted(self.market_times,market_queries,side="right")-1
            result[:,out] = np.nan
            valid = indices>=0
            if last_only and len(self.market_times):
                age = market_queries-self.market_times[np.clip(indices,0,len(self.market_times)-1)]
                valid &= age <= pd.Timedelta(days=4).value
            result[np.ix_(valid,list(out))] = self.market[np.ix_(indices[valid],list(source))]
        return result

    def daily(self,ticker,date,names, *, last_only=False):
        end = pd.DatetimeIndex(self.clock.date).get_indexer([utc(date)])[0]
        start = end-self.config.context_sessions
        if start<0:
            raise ValueError("Incomplete daily context")
        if last_only:
            start = end-1
        asset = self.tickers.index(ticker)
        return np.asarray(self.baseline[start:end,asset,:][:,[self.baseline_lookup[n] for n in names]])


def fit_normalization(store, names, prices, fold, condition):
    training = prices.loc[prices.date.ge(utc(fold["train_start"])) & prices.date.lt(utc(fold["train_end"]))]
    first = store.start_at(training.date.min())
    last = ns(training.open_at)[-1]
    moments = Moments(len(names))
    if condition == "hourly1024":
        # Unique observations that may enter TRAIN windows; never validation clocks.
        for ticker in store.tickers:
            moments.add(store.hourly(ticker,first,last,names))
    else:
        lo = pd.DatetimeIndex(store.clock.date).get_indexer([training.date.min()])[0]-store.config.context_sessions
        hi = pd.DatetimeIndex(store.clock.date).get_indexer([training.date.max()])[0]
        cols = [store.baseline_lookup[n] for n in names]
        for i in range(len(store.tickers)):
            moments.add(store.baseline[lo:hi,i,:][:,cols])
    gap = Moments(1)
    gap.add(training.open_gap.to_numpy(float)[:,None])
    return {"history":moments.result(),"open_gap":gap.result(),"clip":store.config.z_clip,
            "fit_scope":"inner_TRAIN_context_observations_only","latest_observation_ns":int(last)}


class Partition:
    def __init__(self, store, prices, selection, normalization, condition, adjacency):
        self.store,self.frame = store,prices.reset_index(drop=True)
        self.names = selection
        self.normalization,self.condition = normalization,condition
        self.days = pd.DatetimeIndex(sorted(self.frame.date.unique()))
        self.assets = len(store.tickers)
        if len(self.frame)!=len(self.days)*self.assets:
            raise ValueError("Partition must be a complete fixed-slot calendar")
        expected = pd.MultiIndex.from_product([self.days,store.tickers],names=["date","ticker"])
        if not pd.MultiIndex.from_frame(self.frame[["date","ticker"]]).equals(expected):
            raise ValueError("Partition rows are not date-major fixed asset slots")
        self.adjacency = adjacency
        self.embeddings = None

    def blocks(self, model, asset_batch):
        for day_index,date in enumerate(self.days):
            base = day_index*self.assets
            if model == "gnn":
                yield np.arange(base,base+self.assets), self.batch(date,base,range(self.assets),sequence=False)
            elif model == "fusion":
                if self.embeddings is None:
                    raise ValueError("Frozen fusion representations have not been verified")
                for a in range(0,self.assets,asset_batch):
                    indices = np.arange(base+a,base+min(a+asset_batch,self.assets))
                    yield indices, {"embedding":np.asarray(self.embeddings[indices])}
            else:
                for a in range(0,self.assets,asset_batch):
                    slots = range(a,min(a+asset_batch,self.assets))
                    yield np.arange(base+a,base+min(a+asset_batch,self.assets)), self.batch(date,base,slots,sequence=True)

    def batch(self,date,base,slots,sequence):
        histories,gaps = [],[]
        for slot in slots:
            row = self.frame.iloc[base+slot]
            if self.condition == "daily32":
                x = self.store.daily(row.ticker,date,self.names,last_only=not sequence)
            else:
                x = self.store.hourly(row.ticker,self.store.start_at(date),utc(row.open_at).value,self.names,
                                      last_only=not sequence)
            if not sequence:
                x = x[-1:]
            histories.append(transform(x,self.normalization["history"],self.normalization["clip"]))
            gaps.append(row.open_gap)
        gap = transform(np.asarray(gaps)[:,None],self.normalization["open_gap"],self.normalization["clip"])
        if not sequence:
            return {"node":np.concatenate([np.stack([x[-1] for x in histories]),gap],axis=1),
                    "adjacency":self.adjacency[date]}
        lengths = np.array([len(x) for x in histories],dtype=np.int64)
        padded = np.zeros((len(histories),int(lengths.max()),len(self.names)),dtype=np.float32)
        for i,x in enumerate(histories):
            padded[i,:len(x)] = x
        return {"sequence":padded,"lengths":lengths,"open_gap":gap}
