from dataclasses import replace
import importlib
import numpy as np
import pytest

torch=pytest.importorskip("torch")

from trading_system.models.post_open_intraday import build_model
from trading_system.models.neural.trainer import seed_torch_run
from trading_system.data.post_open_intraday.dataset import FeatureStore
from trading_system.experiments.post_open_intraday.run import partitions
from trading_system.training.post_open_intraday.trainer import train,predict,resume_checkpoint
from trading_system.experiments.post_open_intraday.artifacts import read_json,verified


def test_padding_and_frozen_representation_head(tiny_study):
    _,prepared,study,config,_,_=tiny_study
    parts=partitions(prepared,FeatureStore(prepared,study),"hourly1024",0)
    _,batch=next(parts["train"].blocks("gru",2))
    model=build_model("gru",study.features,config).eval()
    with torch.no_grad():
        a=model(batch)
        extra={**batch,"sequence":np.pad(batch["sequence"],((0,0),(0,5),(0,0)),constant_values=123.)}
        b=model(extra)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert a.shape==(2,3)
    gnn=build_model("gnn",study.features,config)
    _,gbatch=next(parts["train"].blocks("gnn",2))
    assert gnn(gbatch).shape==(3,3)
    assert len(gnn.branch.convolutions)==1


@pytest.mark.parametrize("objective",["cross_entropy","financial"])
def test_interrupted_epoch_resume_is_bitwise_identical(tiny_study,tmp_path,objective):
    _,prepared,study,config,_,_=tiny_study
    config=replace(config,epochs=3,min_delta=0.)
    parts=partitions(prepared,FeatureStore(prepared,study),"hourly1024",0)
    seed_torch_run(1,True,torch)
    full=build_model("gru",study.features,config)
    complete=train(full,parts["train"],parts["inner"],name="gru",objective=objective,config=config,
        study=study,seed=1,directory=tmp_path/"full",signature="fixed")
    seed_torch_run(1,True,torch)
    resumed=build_model("gru",study.features,config)
    def interrupt(record):
        if record["epoch"]==1:
            raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        train(resumed,parts["train"],parts["inner"],name="gru",objective=objective,config=config,
            study=study,seed=1,directory=tmp_path/"resumed",signature="fixed",epoch_callback=interrupt)
    result=train(resumed,parts["train"],parts["inner"],name="gru",objective=objective,config=config,
        study=study,seed=1,directory=tmp_path/"resumed",signature="fixed")
    assert result["resumed_from_epoch"]==1 and result["optimizer_updates"]==3
    assert result["best_epoch"]==complete["best_epoch"]
    for name,value in full.state_dict().items():
        torch.testing.assert_close(value,resumed.state_dict()[name],rtol=0,atol=0)
    assert len(list((tmp_path/"resumed").glob("epoch-*.pt")))==2
    with pytest.raises(ValueError,match="signature"):
        resume_checkpoint(tmp_path/"resumed","changed")


def test_financial_trainer_does_not_read_class_supervision(tiny_study,tmp_path):
    _,prepared,study,config,_,_=tiny_study
    parts=partitions(prepared,FeatureStore(prepared,study),"hourly1024",0)
    for part in (parts["train"],parts["inner"]):
        part.frame["Label_id"]=999
        part.frame["_label_known"]=False
    model=build_model("gnn",study.features,config)
    result=train(model,parts["train"],parts["inner"],name="gnn",objective="financial",config=config,
        study=study,seed=1,directory=tmp_path/"no-labels",signature="financial")
    assert result["class_weights"] is None and np.isfinite(result["best_inner_loss"])


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
def test_cuda_multilayer_dropout_financial_path_replays_exactly(tiny_study,tmp_path):
    _,prepared,study,config,_,_=tiny_study
    parts=partitions(prepared,FeatureStore(prepared,study),"hourly1024",0)
    seed_torch_run(7,True,torch)
    model=build_model("gru",study.features,config).to("cuda")
    result=train(model,parts["train"],parts["inner"],name="gru",objective="financial",config=config,
        study=study,seed=7,directory=tmp_path/"cuda-dropout",signature="cuda")
    assert result["financial_dropout_replay_checked"]


def test_complete_dependency_ordered_run_and_checksum_resume(tiny_study,monkeypatch):
    output,prepared,study,config,_,_=tiny_study
    runner=importlib.import_module("trading_system.experiments.post_open_intraday.run")
    monkeypatch.setattr(runner,"prepare",lambda *a,**kw:read_json(prepared/"prepared.json"))
    result=runner.run(output.parent,output,study,config,resume=True,allow_non_pit=True)
    assert result["status"]=="complete" and result["completed"]==12
    assert result["branch_fits"]==8 and result["fusion_heads"]==4
    assert not result["holdout_opened"]
    for path in (output/"jobs").rglob("complete.json"):
        verified(path.parent,"complete.json")
    from trading_system.training.post_open_intraday import trainer
    monkeypatch.setattr(trainer,"train",lambda *a,**kw:pytest.fail("completed run must not refit"))
    again=runner.run(output.parent,output,study,config,resume=True,allow_non_pit=True)
    assert again["completed"]==12
    branch=next((output/"jobs").rglob("model.pt"))
    branch.write_bytes(b"changed")
    with pytest.raises(ValueError,match="corrupt"):
        runner.run(output.parent,output,study,config,resume=True,allow_non_pit=True)
