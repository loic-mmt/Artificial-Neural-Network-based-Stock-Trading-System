"""Deterministic two-pass gradients, one update/epoch, resumable epoch transactions."""
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from trading_system.artifacts.multimodal_study import atomic_write_json,atomic_torch_save,sha256_file,artifact_path
from trading_system.training.pfe_screening import read_json
from trading_system.training.weights import compute_class_weights
from trading_system.models.neural.trainer import seed_torch_run
from trading_system.training.financial_loss import FinancialLossConfig
from trading_system.training.post_open_panel import PostOpenReturnPanel


def cpu_tree(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value,dict):
        return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):
        return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def rng_state():
    state = np.random.get_state()
    return {"python":random.getstate(),"numpy":[state[0],state[1].tolist(),state[2],state[3],state[4]],
            "torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    array = state["numpy"]
    np.random.set_state((array[0],np.asarray(array[1],dtype=np.uint32),array[2],array[3],array[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def checkpoint(directory,payload,signature):
    """Publish immutable generation, then atomic pointer. Keep at most two."""
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    name = f"epoch-{payload['epoch']:05d}.pt"
    atomic_torch_save(directory/name,payload)
    atomic_write_json(directory/"progress.json",{"signature":signature,"epoch":payload["epoch"],
        "checkpoint":name,"sha256":sha256_file(directory/name)})
    # Only our obsolete, regenerable checkpoints inside this exact job folder.
    for path in directory.glob("epoch-*.pt"):
        if path.name < f"epoch-{max(0,payload['epoch']-1):05d}.pt":
            if path.resolve().parent != directory.resolve():
                raise ValueError("Unsafe checkpoint location")
            path.unlink()


def resume_checkpoint(directory,signature):
    marker = Path(directory)/"progress.json"
    if not marker.exists():
        return None
    saved = read_json(marker)
    if saved["signature"] != signature:
        raise ValueError("Changed checkpoint signature")
    path = artifact_path(saved["checkpoint"],directory)
    if sha256_file(path) != saved["sha256"]:
        raise ValueError("Changed checkpoint bytes")
    return torch.load(path,map_location="cpu",weights_only=True)


def predict(model,partition,name,asset_batch,*,representations=False):
    model.eval()
    width = model.embedding_size if representations else 3
    output = np.empty((len(partition.frame),width),dtype=np.float32)
    with torch.no_grad():
        for indices,batch in partition.blocks(name,asset_batch):
            values = model.encode(batch) if representations else model(batch).softmax(dim=-1)
            output[indices] = values.detach().cpu().numpy()
    if not np.isfinite(output).all():
        raise FloatingPointError("Nonfinite predictions or frozen representations")
    return output


def train(model,train_part,inner_part,*,name,objective,config,study,seed,directory,signature,epoch_callback=None):
    if objective not in ("cross_entropy","financial"):
        raise ValueError("Unknown objective")
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(),lr=config.learning_rate,
        weight_decay=config.gnn_weight_decay if name=="gnn" else config.weight_decay)
    financial = FinancialLossConfig("combined",cost_bps=study.cost_bps,combined_pnl_weight=.25,
        combined_pnl_scale=1e-4,sharpe_epsilon=1e-4,annualization=252)
    parts = (train_part,inner_part)
    panels = [PostOpenReturnPanel(p.frame,protocol="overnight",tickers=p.store.tickers) for p in parts]
    class_weights,labels,known,denominators = None,None,None,None
    if objective=="cross_entropy":
        known = [p.frame._label_known.to_numpy(bool) for p in parts]
        labels = [p.frame.Label_id.to_numpy(np.int64) for p in parts]
        if not all(k.any() for k in known):
            raise ValueError("No known TRAIN/inner class labels")
        weights = compute_class_weights(labels[0][known[0]],3)
        class_weights = torch.tensor(weights,device=device)
        denominators = [float(weights[y[k]].sum(dtype=float)) for y,k in zip(labels,known)]

    def ce_loss(logits,indices,split):
        mask = known[split][indices]
        if not mask.any():
            return logits.sum()*0
        chosen = torch.tensor(np.flatnonzero(mask),device=device)
        target = torch.tensor(labels[split][indices][mask],dtype=torch.long,device=device)
        return F.cross_entropy(logits[chosen],target,weight=class_weights,reduction="sum")/denominators[split]

    def objective_pass(split):
        part,panel = parts[split],panels[split]
        positions = np.empty(len(part.frame)) if objective=="financial" else None
        total = 0.
        with torch.no_grad():
            for indices,batch in part.blocks(name,config.asset_batch):
                logits = model(batch)
                if objective=="financial":
                    probs = logits.softmax(dim=-1)
                    positions[indices] = (probs[:,2]-probs[:,0]).cpu().numpy()
                else:
                    total += float(ce_loss(logits,indices,split).item())
        if objective=="financial":
            total,gradient = panel.loss_and_gradient(positions,financial)
        else:
            gradient = None
        if not np.isfinite(total) or (gradient is not None and not np.isfinite(gradient).all()):
            raise FloatingPointError("Nonfinite full-portfolio loss/gradient")
        return float(total),gradient,positions

    best,best_epoch,stale,best_weights = np.inf,0,0,None
    trace,start_epoch = [],0
    restored = resume_checkpoint(directory,signature)
    if restored is not None:
        model.load_state_dict(restored["model"])
        optimizer.load_state_dict(restored["optimizer"])
        best,best_epoch,stale = restored["best_loss"],restored["best_epoch"],restored["stale"]
        best_weights = restored["best_model"]
        trace,start_epoch = restored["trace"],restored["epoch"]
        restore_rng(restored["rng"])
        print(f"Resume {name} at epoch {start_epoch+1}",flush=True)
    stop = "early_stopping" if stale>=config.patience else "max_epochs"
    for epoch in range(start_epoch,config.epochs):
        if stale>=config.patience:
            break
        started = time.perf_counter()
        epoch_seed = (seed+epoch+1)%(2**32)
        model.train()
        seed_torch_run(epoch_seed,True,torch)
        before,gradient,first_positions = objective_pass(0)
        seed_torch_run(epoch_seed,True,torch)
        optimizer.zero_grad(set_to_none=True)
        for indices,batch in train_part.blocks(name,config.asset_batch):
            logits = model(batch)
            if objective=="financial":
                probs = logits.softmax(dim=-1)
                q = probs[:,2]-probs[:,0]
                if not np.array_equal(q.detach().cpu().numpy(),first_positions[indices]):
                    raise RuntimeError("Dropout replay mismatch: refusing a gradient of another portfolio path")
                q.backward(torch.tensor(gradient[indices],dtype=q.dtype,device=device))
            else:
                ce_loss(logits,indices,0).backward()
        parameters = [p for p in model.parameters() if p.grad is not None]
        if not parameters or not all(torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError("Missing or nonfinite parameter gradients")
        norm = float(torch.nn.utils.clip_grad_norm_(parameters,config.gradient_clip).item())
        optimizer.step()  # exactly one global update, not one per memory block
        model.eval()
        train_loss,_,_ = objective_pass(0)
        inner_loss,_,_ = objective_pass(1)
        if inner_loss < best-config.min_delta:
            best,best_epoch,stale,best_weights = inner_loss,epoch+1,0,cpu_tree(model.state_dict())
        else:
            stale += 1
        record = {"epoch":epoch+1,"train_loss":train_loss,"inner_loss":inner_loss,
            "stochastic_train_loss":before,"gradient_norm":norm,"best_epoch":best_epoch,
            "stale":stale,"seconds":time.perf_counter()-started}
        trace.append(record)
        payload = {"epoch":epoch+1,"signature":signature,"model":cpu_tree(model.state_dict()),
            "optimizer":cpu_tree(optimizer.state_dict()),"best_model":best_weights,"best_loss":best,
            "best_epoch":best_epoch,"stale":stale,"trace":trace,"rng":rng_state()}
        checkpoint(directory,payload,signature)
        print(f"{name}/{objective} epoch={epoch+1} train={train_loss:.6g} inner={inner_loss:.6g} best={best_epoch} ({record['seconds']:.1f}s)",flush=True)
        if epoch_callback:
            epoch_callback(record)
        if stale>=config.patience:
            stop="early_stopping"
            break
    if best_weights is None:
        raise RuntimeError("No finite inner-validation checkpoint")
    model.load_state_dict(best_weights)
    model.eval()
    return {"epochs":len(trace),"best_epoch":best_epoch,"best_inner_loss":best,"stop_reason":stop,
        "trace":trace,"optimizer_updates":len(trace),"update_cadence":"one_global_step_per_epoch",
        "class_weights":None if class_weights is None else class_weights.cpu().tolist(),
        "financial_dropout_replay_checked":objective=="financial",
        "selection":"inner_validation_only","resumed_from_epoch":start_epoch,
        "budget_insufficient":bool(stop=="max_epochs" and len(trace)>1 and trace[-1]["inner_loss"]<trace[-2]["inner_loss"]-config.min_delta)}
