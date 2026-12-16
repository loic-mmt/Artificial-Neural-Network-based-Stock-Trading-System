"""Native PFE PageRank with an explicit 1000-iteration convergence budget.

The frozen graph sidecar keeps the native 100-iteration NaNs. This separately
named supplement changes only the numerical convergence budget, not the graph.
"""
from __future__ import annotations

# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path
import argparse
import json
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import (
    ROOT,OUTPUT,ECONOMIC,initialize,locked,recipe,digest,atomic_json,atomic_parquet,
    grid,save_stage,stage_report,
)
from scripts.pfe.graph.build_us_pfe_graph_completion import pfe_snapshot


def converged_rank(snapshot):
    from pfe.features.graph_analytics import topology_features,GraphFeatureLimits
    import pandas as pd
    result=topology_features(snapshot,relations=tuple(sorted(set(snapshot.edges.relation_type))) or ('supplier',),
        max_iterations=1000,tolerance=1e-10,damping=.85,
        limits=GraphFeatureLimits(max_nodes=1024,max_edges=8192,max_operations=4000000))
    result=pd.DataFrame.from_dict(result,orient='index')
    if len(result) and not result.pagerank_converged.eq(1).all():
        raise ValueError('Native PageRank still not converged within explicit budget')
    return result


def execute(args):
    import pandas as pd
    import numpy as np
    from trading_system.data import economic_gnn as eg
    output=Path(args.output_dir)/'pagerank';source=Path(args.output_dir)/'graphs'
    if (source/'.writer.lock').exists():raise ValueError('Graph writer active')
    with locked(output):
        rec=recipe(output,[source/'report.json',source/'structural_states.parquet',ECONOMIC/'manifest.json'],
            resume=args.resume,code_paths=[__file__,ROOT/'scripts/pfe/graph/build_us_pfe_graph_completion.py',
                ROOT/'scripts/pfe/us_pfe_completion_common.py'])
        if (output/'states.parquet').exists():
            states=pd.read_parquet(output/'states.parquet')
        else:
            names=('facts','measurements','entities','instruments')
            facts,measures,entities,instruments=[pd.read_parquet(eg.registered_path(ECONOMIC,n+'.parquet')) for n in names]
            instruments=instruments.loc[instruments.hourly_available]
            epochs=pd.read_parquet(source/'structural_states.parquet',columns=['known_from']).known_from.unique()
            pieces=[]
            for i,at in enumerate(sorted(epochs)):
                snapshot,edges,selected=pfe_snapshot(facts,measures,entities,instruments,at)
                rank=converged_rank(snapshot).reindex(instruments.issuer_id)
                documented=set(snapshot.edges.source_entity_id)|set(snapshot.edges.target_entity_id)
                values=rank[['pagerank','pagerank_converged','pagerank_iterations']].copy()
                values.loc[~values.index.isin(documented),'pagerank']=np.nan
                values['mask.documented_business']=values.index.isin(documented).astype(float)
                values['mask.point_in_time']=0.
                values=values.rename(columns=lambda c:'completion_pagerank.'+c)
                values['known_from']=pd.Timestamp(at);values['issuer_id']=values.index
                pieces.append(values.reset_index(drop=True))
                if i%20==0:print(f'PageRank {i+1}/{len(epochs)}',flush=True)
            states=pd.concat(pieces,ignore_index=True)
            atomic_parquet(states,output/'states.parquet')
        frames,_,keys=grid();receipts=[]
        identities=pd.read_parquet(eg.registered_path(ECONOMIC,'instruments.parquet')).set_index('ticker').issuer_id
        for ticker,frame in frames.items():
            chosen=states.loc[states.issuer_id.eq(identities[ticker])].drop(columns='issuer_id').sort_values('known_from')
            chosen['known_from']=pd.to_datetime(chosen.known_from,utc=True).dt.as_unit('ns')
            clock=pd.DatetimeIndex(frame.structural_bar_close).as_unit('ns')
            values=pd.merge_asof(pd.DataFrame(dict(decision_at=clock)),chosen,
                left_on='decision_at',right_on='known_from',direction='backward').drop(columns=['decision_at','known_from'])
            values.index=pd.DatetimeIndex(frame.timestamp)
            receipts.append(save_stage(output,'publication_proxy',ticker,values,digest(rec),dict(keys=keys[ticker],recipe=digest(rec))))
        report=stage_report(output,'publication_proxy',expected=142,receipts=receipts)
        report.update(max_iterations=1000,tolerance=1e-10,damping=.85,
            numerical_engine='PFE topology_features; original graph sidecar unchanged')
        atomic_json(output/'report.json',report);return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);initialize(ROOT/'.cache/PFE')
    print(json.dumps(execute(args),indent=2))


if __name__=='__main__':main()
