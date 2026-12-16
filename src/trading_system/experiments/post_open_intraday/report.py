"""Matched outer paths and descriptive reports; never chooses a future global winner."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,f1_score

from trading_system.training.financial_loss import FinancialLossConfig
from trading_system.training.post_open_panel import PostOpenReturnPanel
from .artifacts import atomic_write_json,atomic_write_text,read_json,verified
from .config import tasks,task_name


def evaluate(partition,probabilities,study,directory):
    directory = Path(directory)
    frame = partition.frame
    if probabilities.shape != (len(frame),3) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid aligned probability table")
    loss = FinancialLossConfig("combined",cost_bps=study.cost_bps,combined_pnl_weight=.25)
    panel = PostOpenReturnPanel(frame,protocol="overnight",tickers=partition.store.tickers)
    predictions = frame[["date","ticker","open_at","Label_id","_label_known"]].copy()
    for j,name in enumerate(("sell","flat","buy")):
        predictions["p_"+name] = probabilities[:,j]
    predictions.to_parquet(directory/"predictions.parquet",index=False,compression="zstd")
    q = probabilities[:,2]-probabilities[:,0]
    decoded = {"continuous":q,"sign":np.sign(q),"argmax":probabilities.argmax(axis=1).astype(float)-1}
    results = []
    for name,positions in decoded.items():
        metrics = panel.metrics(positions,loss)
        net,executed,_,turnover,costs = panel.path(positions,loss)
        path = pd.DataFrame({"date":panel.dates,"net_return":net,
            "gross_return":net+costs.mean(axis=0),"cost":costs.mean(axis=0),
            "gross_exposure":np.abs(executed).mean(axis=0),"net_exposure":executed.mean(axis=0),
            "turnover":turnover.mean(axis=0)})
        path.to_parquet(directory/(name+"-portfolio.parquet"),index=False)
        targets = frame[["date","ticker"]].copy()
        targets["requested_position"] = positions
        targets["executed_position"] = executed.T.reshape(-1)
        targets.to_parquet(directory/(name+"-positions.parquet"),index=False,compression="zstd")
        entry = {"decoder":name,**metrics}
        # Frozen decisions, deterministic +1 minute price sensitivity, no refit.
        if frame.next_minute_open.notna().all():
            delayed = frame.copy()
            # Preserve the canonical adjustment units across both executions.
            delayed["adj_open_target"] = delayed.next_minute_open * delayed.adj_close / delayed.close
            shifted = PostOpenReturnPanel(delayed,protocol="overnight",tickers=partition.store.tickers)
            entry["next_minute_sensitivity"] = shifted.metrics(positions,loss)
        else:
            entry["next_minute_sensitivity"] = {"unavailable":"missing exact next-minute open; no filling"}
        results.append(entry)
    selected = frame._label_known.to_numpy(bool)
    classification = None
    if selected.any():
        true = frame.Label_id.to_numpy(int)[selected]
        predicted = probabilities[selected].argmax(axis=1)
        matrix = confusion_matrix(true,predicted,labels=[0,1,2])
        recall = np.divide(matrix.diagonal(),matrix.sum(axis=1),out=np.zeros(3),where=matrix.sum(axis=1)>0)
        classification = {"accuracy":float((true==predicted).mean()),"macro_recall_fixed_three_classes":float(recall.mean()),
            "macro_f1":float(f1_score(true,predicted,labels=[0,1,2],average="macro",zero_division=0)),
            "known":int(selected.sum()),"confusion_matrix_sell_flat_buy":matrix.tolist()}
    baselines = {"always_long":panel.metrics(np.ones(len(frame)),loss),"cash":panel.metrics(np.zeros(len(frame)),loss)}
    return {"paths":results,"classification":classification,"baselines":baselines,
        "execution":"open_proxy_not_guaranteed_fill","holdout_opened":False}


def consolidate(output,study):
    output = Path(output)
    completed,rows = [],[]
    for task in tasks(study):
        folder = output/"jobs"/task_name(task)
        marker = verified(folder,"complete.json") if folder.exists() else None
        if not marker:
            continue
        result = read_json(folder/"result.json")
        completed.append(result)
        for path in result["evaluation"]["paths"]:
            rows.append({**task,**{k:v for k,v in path.items() if not isinstance(v,dict)},
                         "parameters":result["parameters"],"best_epoch":result["fit"]["best_epoch"]})
    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_csv(output/"results.csv",index=False)
        metrics = ["net_return","net_sharpe","regularized_sharpe","max_drawdown","mean_gross_exposure","turnover"]
        groups = ["condition","model","objective","decoder"]
        summary = frame.groupby(groups)[metrics].agg(["mean","std","min","count"])
        summary.to_csv(output/"summary.csv")
        paired = frame.pivot(index=["fold","seed","model","objective","decoder"],columns="condition",values=metrics)
        if {"daily32","hourly1024"}.issubset(frame.condition.unique()):
            differences = paired.xs("hourly1024",level=1,axis=1)-paired.xs("daily32",level=1,axis=1)
            differences.to_csv(output/"paired-new-minus-old.csv")
    total = len(tasks(study))
    report = {"status":"complete" if len(completed)==total else "partial","completed":len(completed),"expected":total,
        "branch_fits":sum(r["task"]["model"]!="fusion" for r in completed),
        "fusion_heads":sum(r["task"]["model"]=="fusion" for r in completed),"holdout_opened":False,
        "limitations":["New inputs AND sampling frequency change jointly, not an isolated feature effect.",
            "Current universe, sectors, adjustment and publication proxies are not certified historical PIT.",
            "GRU depth two is the maximum documented challenger, not the historical depth winner.",
            "GCN is a morning snapshot, not a newly tested temporal graph encoder.",
            "Frozen-encoder fusion is not end-to-end joint training.",
            "No identity control retrained: no claim of relational alpha.",
            "Nine fold/seed scores are only three market periods, not nine independent samples.",
            "Hold means Flat; financial scores are not calibrated class probabilities.",
            "Canonical historical daily targets and LSE features use distinct provider sources, shared across candidates.",
            "Open proxy and cross-provider +1 minute sensitivity do not prove achievable fills."]}
    atomic_write_json(output/"report.json",report)
    lines = ["# Benchmark US post-open daily / H1", "",f"Statut : {report['status']} ; {len(completed)}/{total} configurations.",
        "", "Holdout fermé. 1 024 = 1 023 colonnes historiques + open_gap courant.",
        "Fusion : encodeurs gelés, tête apprise. Targets communs, deux losses séparées.",""]
    if len(frame):
        lines += ["| Entrées | Modèle | Loss | Sharpe net continu moyen | Rendement continu moyen |",
                  "| --- | --- | --- | ---: | ---: |"]
        for (condition,model,objective),part in frame.loc[frame.decoder.eq("continuous")].groupby(["condition","model","objective"]):
            lines.append(f"| {condition} | {model} | {objective} | {part.net_sharpe.mean():.4f} | {part.net_return.mean():.2%} |")
    lines += ["", "## Limites", ""]+["- "+s for s in report["limitations"]]
    atomic_write_text(output/"report.md","\n".join(lines)+"\n")
    return report
