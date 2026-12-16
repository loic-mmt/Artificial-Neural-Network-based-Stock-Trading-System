"""Resumable dependency-ordered study: 72 branches and 36 frozen fusion heads."""
from dataclasses import asdict,replace
from pathlib import Path
import time

import numpy as np
import pandas as pd

from trading_system.data.post_open_intraday.dataset import FeatureStore,Partition
from .artifacts import (
    atomic_write_json,atomic_torch_save,read_json,sha256_file,stable_digest,bind_recipe,
    code_identity,environment,verified,receipt,output_lock,
)
from .config import tasks,task_name
from .prepare import prepare
from .report import evaluate,consolidate


def partitions(prepared,store,condition,fold):
    folder = Path(prepared)/f"fold-{fold}"
    selection = read_json(folder/"selection.json")
    normalization = read_json(folder/(condition+"-normalization.json"))
    graphs = read_json(Path(prepared)/"graph-provenance.json")
    array = np.load(Path(prepared)/"adjacency.npy",mmap_mode="r",allow_pickle=False)
    adjacency = {pd.Timestamp(g["date"]):array[j] for j,g in enumerate(graphs)}
    return {split:Partition(store,pd.read_parquet(folder/(split+".parquet")),selection[condition],
            normalization,condition,adjacency) for split in ("train","inner","outer")}


def fit_task(output,prepared,store,task,config,study,run_signature,device,parts):
    import torch
    from trading_system.models.post_open_intraday import build_model
    from trading_system.models.neural.trainer import seed_torch_run
    from trading_system.training.post_open_intraday.trainer import train,predict,cpu_tree
    folder = Path(output)/"jobs"/task_name(task)
    folder.mkdir(parents=True,exist_ok=True)
    parent_receipts = {}
    if task["model"]=="fusion":
        for name in ("gru","gnn"):
            parent_task = {**task,"model":name}
            parent = Path(output)/"jobs"/task_name(parent_task)
            saved = verified(parent,"complete.json")
            if saved is None:
                raise ValueError("Fusion requires a completed verified branch: " + str(parent))
            parent_receipts[name] = sha256_file(parent/"complete.json")
        for split,part in parts.items():
            encoded = []
            for name in ("gru","gnn"):
                parent = Path(output)/"jobs"/task_name({**task,"model":name})
                encoded.append(np.load(parent/(split+"-representations.npy"),mmap_mode="r",allow_pickle=False))
            part.embeddings = np.concatenate(encoded,axis=1).astype(np.float32)
            if len(part.embeddings)!=len(part.frame):
                raise ValueError("Frozen representations do not align with partition")
    signature = stable_digest({"run":run_signature,"task":task,"parents":parent_receipts})
    saved = verified(folder,"complete.json",signature)
    if saved:
        print("Reused " + task_name(task),flush=True)
        return False
    seed_torch_run(task["seed"],True,torch)
    width = len(parts["train"].names)+1
    model = build_model(task["model"],width,config).to(device)
    if task["model"]=="fusion":
        model.set_normalization(parts["train"].embeddings)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    fit = train(model,parts["train"],parts["inner"],name=task["model"],objective=task["objective"],
        config=config,study=study,seed=task["seed"],directory=folder/"checkpoints",signature=signature)
    atomic_torch_save(folder/"model.pt",cpu_tree(model.state_dict()))
    files = ["model.pt"]
    if task["model"]!="fusion":
        for split,part in parts.items():
            representation = predict(model,part,task["model"],config.asset_batch,representations=True)
            np.save(folder/(split+"-representations.npy"),representation)
            files.append(split+"-representations.npy")
    probabilities = predict(model,parts["outer"],task["model"],config.asset_batch)
    evaluation = evaluate(parts["outer"],probabilities,study,folder)
    result = {"task":task,"fit":fit,"evaluation":evaluation,"input_columns":[*parts["train"].names,"open_gap"],
        "parameters":sum(p.numel() for p in model.parameters()),"parent_receipts":parent_receipts,
        "fusion_encoders_frozen":task["model"]=="fusion","elapsed_seconds_this_invocation":time.perf_counter()-started,
        "device":str(device),"gpu_name":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        "peak_vram_mib":torch.cuda.max_memory_allocated(device)/(1024**2) if device.type=="cuda" else 0.,
        "classes":["Sell/Short","Hold/Flat","Buy/Long"],"non_pit_exploratory":True}
    atomic_write_json(folder/"result.json",result)
    files += [p.name for p in folder.glob("*.parquet")]+["result.json"]
    receipt(folder,"complete.json",files,{"signature":signature,"task":task,"status":"complete"})
    return True


def report_existing(output,study):
    """Read a saved study independently of the machine that trained it.

    Checksums and saved identities remain mandatory, but report generation must
    not prepare data, rebind recipes or inspect the current CUDA environment.
    A globally completed report is immutable: return its verified bytes' data.
    """
    output = Path(output)
    prepared = output/"prepared"
    preparation_recipe = read_json(prepared/"preparation-recipe.json")
    if (stable_digest(preparation_recipe.get("study")) != stable_digest(asdict(study))
            or preparation_recipe.get("non_pit_exploratory") is not True
            or preparation_recipe.get("holdout_opened") is not False):
        raise ValueError("Saved preparation belongs to a different study or scope")
    preparation = verified(prepared,"prepared.json",stable_digest(preparation_recipe))
    if (preparation is None or preparation.get("status")!="prepared"
            or preparation.get("holdout_opened") is not False
            or "preparation-recipe.json" not in preparation["outputs"]):
        raise ValueError("Reporting requires an owned completed preparation")
    run_recipe = read_json(output/"run-recipe.json")
    if (run_recipe.get("preparation")!=sha256_file(prepared/"prepared.json")
            or run_recipe.get("smoke_only") is not False
            or run_recipe.get("fusion")!="frozen_representations_trainable_linear_head"):
        raise ValueError("Saved training recipe does not match this preparation or study")
    signature = stable_digest(run_recipe)
    completed = verified(output,"complete.json",signature)
    if completed is not None and completed.get("status")!="complete":
        raise ValueError("Invalid study completion status")
    grid = tasks(study)
    expected_plan = {"tasks":grid,"expected":len(grid),
        "branch_fits":sum(t["model"]!="fusion" for t in grid),
        "fusion_heads":sum(t["model"]=="fusion" for t in grid)}
    if read_json(output/"plan.json")!=expected_plan:
        raise ValueError("Saved plan belongs to a different study")
    markers = {}
    for task in grid:
        name = task_name(task)
        folder = output/"jobs"/name
        marker = verified(folder,"complete.json")
        if marker is None:
            if completed is not None:
                raise ValueError("A registered completed job disappeared")
            continue
        parents = {}
        if task["model"]=="fusion":
            for model in ("gru","gnn"):
                parent_name = task_name({**task,"model":model})
                if parent_name not in markers:
                    raise ValueError("Completed fusion has no verified completed parent")
                parents[model] = sha256_file(output/"jobs"/parent_name/"complete.json")
        expected_signature = stable_digest({"run":signature,"task":task,"parents":parents})
        if (marker.get("signature")!=expected_signature or marker.get("task")!=task
                or marker.get("status")!="complete" or "result.json" not in marker["outputs"]):
            raise ValueError("Completed job identity/signature does not match the saved study")
        result = read_json(folder/"result.json")
        if result.get("task")!=task or result.get("parent_receipts")!=parents:
            raise ValueError("Completed job result identity/parents do not match the saved study")
        markers[name] = marker
    if completed is not None:
        required = {"run-recipe.json","plan.json","report.json","results.csv","summary.csv","paired-new-minus-old.csv"}
        required.update("jobs/"+task_name(t)+"/complete.json" for t in grid)
        if not required.issubset(completed["outputs"]):
            raise ValueError("Incomplete study completion manifest")
        report = read_json(output/"report.json")
        if (report.get("status")!="complete" or report.get("completed")!=len(grid)
                or report.get("expected")!=len(grid) or report.get("holdout_opened") is not False):
            raise ValueError("Completed report does not match the saved study")
        print("Report reused: saved study and outputs verified, no preparation or device required",flush=True)
        return report
    return consolidate(output,study)


def run(root,output,study,training,*,resume=False,stage="run",allow_non_pit=False,max_tasks=None,reuse_warmup_from=None):
    if not allow_non_pit:
        raise ValueError("Explicit --exploratory-non-pit required; the sources are not historical PIT certified")
    output = Path(output).resolve()
    root = Path(root).resolve()
    if output == root or output in root.parents:
        raise ValueError("Output must not be the workspace or an ancestor")
    if max_tasks is not None and max_tasks<1:
        raise ValueError("max_tasks must be positive")
    if stage=="report" and not (output/"run-recipe.json").is_file():
        raise ValueError("Reporting requires an existing owned training run")
    if output.exists() and any(p.name!=".lock" for p in output.iterdir()):
        if not resume:
            raise ValueError("Nonempty output requires --resume")
        if not (output/"prepared/preparation-recipe.json").exists():
            raise ValueError("Refusing to adopt an unrelated nonempty output")
    output.mkdir(parents=True,exist_ok=True)
    with output_lock(output):
        if stage=="report":
            return report_existing(output,study)
        prepared = output/"prepared"
        result = prepare(root,prepared,study,audit_only=stage=="audit",reuse_warmup_from=reuse_warmup_from)
        if stage in ("audit","prepare"):
            return result
        import torch
        from trading_system.models.neural.trainer import resolve_device
        device = resolve_device(training.device,torch)
        target = output/"smoke" if stage=="smoke" else output
        target.mkdir(parents=True,exist_ok=True)
        config = replace(training,epochs=1,patience=1) if stage=="smoke" else training
        run_recipe = {"preparation":sha256_file(prepared/"prepared.json"),"training":asdict(config),
            "code":code_identity(),"environment":environment(),"device":str(device),
            "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
            "fusion":"frozen_representations_trainable_linear_head","smoke_only":stage=="smoke"}
        signature = bind_recipe(target,"run-recipe.json",run_recipe)
        completed = verified(target,"complete.json",signature)
        if completed is not None:
            for task in tasks(study):
                if verified(target/"jobs"/task_name(task),"complete.json") is None:
                    raise ValueError("A registered completed job disappeared")
            print("Study reused: verified outputs, zero refits",flush=True)
            return read_json(target/"report.json")
        atomic_write_json(target/"plan.json",{"tasks":tasks(study),"expected":len(tasks(study)),
            "branch_fits":sum(t["model"]!="fusion" for t in tasks(study)),"fusion_heads":sum(t["model"]=="fusion" for t in tasks(study))})
        store = FeatureStore(prepared,study)
        grid = tasks(study)
        if stage=="smoke":
            grid = [t for t in grid if t["fold"]==0 and t["seed"]==study.seeds[0]]
        current,parts = None,None
        fitted = 0
        for number,task in enumerate(grid,1):
            identity = (task["fold"],task["condition"])
            if current!=identity:
                parts = partitions(prepared,store,task["condition"],task["fold"])
                current = identity
            print(f"Task {number}/{len(grid)} {task_name(task)}",flush=True)
            fitted += fit_task(target,prepared,store,task,config,study,signature,device,parts)
            if max_tasks is not None and fitted>=max_tasks:
                break
        report = consolidate(target,study)
        if report["status"]=="complete":
            files = ["run-recipe.json","plan.json","report.json","results.csv","summary.csv","paired-new-minus-old.csv"]
            files += ["jobs/"+task_name(task)+"/complete.json" for task in tasks(study)]
            receipt(target,"complete.json",files,{"signature":signature,"status":"complete"})
        return report
