"""The documented residual top-k GCN graph, cut off at previous-session close."""
import numpy as np
import pandas as pd

from trading_system.classification import resolve_classification
from trading_system.data.causal_graphs import GraphBuildConfig,_residualize,_pearson_edges
from .sources import utc


ETF = {"materials":"xlb_close","communication_services":"vox_close","energy":"xle_close",
       "financial_services":"xlf_close","industrials":"xli_close","technology":"xlk_close",
       "consumer_defensive":"xlp_close","real_estate":"vnq_close","utilities":"xlu_close",
       "healthcare":"xlv_close","consumer_cyclical":"xly_close"}


def build_adjacencies(prices, context, clock, tickers, config):
    pivot = prices.pivot(index="date",columns="ticker",values="adj_close").reindex(columns=tickers).sort_index()
    dates = pivot.index
    returns = pivot.pct_change(fill_method=None).to_numpy(float)
    factor_columns = tuple(dict.fromkeys(["spy_close",*ETF.values()]))
    factors = context.copy()
    factors["date"] = pd.to_datetime(factors.date,utc=True)
    factors = factors.set_index("date").reindex(dates)[list(factor_columns)].pct_change(fill_method=None).to_numpy(float)
    metadata = prices.loc[prices.date.lt(utc(config.start))].groupby("ticker").tail(1).set_index("ticker").reindex(tickers)
    sectors = [resolve_classification(s,i)["sector_canonical"] for s,i in zip(metadata.sector,metadata.industry)]
    graph_config = GraphBuildConfig("rolling_residual_topk",lookback=config.graph_lookback,
        weight_mode="absolute",neighbors=config.graph_neighbors,rebalance_bars=config.graph_rebalance)
    clocks = clock.set_index("date")
    outputs,provenance = {},[]
    cached,last = None,None
    for date in dates[(dates>=utc(config.start))&(dates<utc(config.development_end))]:
        index = dates.get_loc(date)
        if cached is None or index-last >= config.graph_rebalance:
            # Slice excludes J completely. All prices and factors end at J-1.
            a,b = index-config.graph_lookback,index
            if a<1 or not np.isfinite(returns[a:b]).all() or not np.isfinite(factors[a:b]).all():
                raise ValueError("Incomplete causal residual graph lookback at " + str(date))
            residual = _residualize(returns[a:b],factors[a:b],sectors=sectors,
                factor_columns=factor_columns,sector_columns=ETF,market_column="spy_close")
            edges,weights = _pearson_edges(residual,graph_config)
            adjacency = np.eye(len(tickers),dtype=np.float32)
            if edges.shape[1]:
                adjacency[edges[1],edges[0]] += weights
            degree = adjacency.sum(axis=1)
            cached = adjacency/np.sqrt(degree[:,None]*degree[None,:])
            source_end = pd.Timestamp(clocks.loc[dates[index-1],"close_at"])
            source_start = pd.Timestamp(clocks.loc[dates[a-1],"close_at"])
            last = index
        if not source_end < pd.Timestamp(clocks.loc[date,"open_at"]):
            raise ValueError("Graph provenance reaches the decision's future")
        outputs[date] = cached
        provenance.append({"date":date.isoformat(),"source_start":source_start.isoformat(),
            "source_end":source_end.isoformat(),"refreshed":index==last,
            "edges_without_self":int((cached>0).sum()-len(tickers))})
    return outputs,provenance
