"""Saved results can be reported without preparing data or resolving CUDA."""
from dataclasses import asdict,replace
import importlib
import sys
from types import SimpleNamespace

import pytest

from trading_system.experiments.post_open_intraday.artifacts import (
    atomic_write_json,read_json,receipt,sha256_file,stable_digest,
)
from trading_system.experiments.post_open_intraday.config import StudyConfig,TrainConfig,tasks,task_name


@pytest.fixture
def saved_cuda_study(tmp_path):
    output = tmp_path/"saved"
    prepared = output/"prepared"
    prepared.mkdir(parents=True)
    study = StudyConfig(n_folds=1,seeds=(1,))
    preparation_recipe = {"study":asdict(study),"code":{"older.py":"saved"},
        "non_pit_exploratory":True,"holdout_opened":False}
    atomic_write_json(prepared/"preparation-recipe.json",preparation_recipe)
    receipt(prepared,"prepared.json",["preparation-recipe.json"],{
        "signature":stable_digest(preparation_recipe),"status":"prepared","holdout_opened":False})
    run_recipe = {"preparation":sha256_file(prepared/"prepared.json"),
        "training":asdict(TrainConfig(device="cuda",epochs=99)),"device":"cuda:0",
        "cuda":"older CUDA","gpu":"A different GPU","code":{"older.py":"saved"},
        "environment":{"python":"3.10"},"smoke_only":False,
        "fusion":"frozen_representations_trainable_linear_head"}
    atomic_write_json(output/"run-recipe.json",run_recipe)
    grid = tasks(study)
    atomic_write_json(output/"plan.json",{"tasks":grid,"expected":len(grid),
        "branch_fits":8,"fusion_heads":4})

    def add_job(task):
        folder = output/"jobs"/task_name(task)
        folder.mkdir(parents=True)
        parents = {name:sha256_file(output/"jobs"/task_name({**task,"model":name})/"complete.json")
            for name in ("gru","gnn")} if task["model"]=="fusion" else {}
        result = {"task":task,"parent_receipts":parents,"parameters":10,"fit":{"best_epoch":1},
            "evaluation":{"paths":[{"decoder":"continuous","net_return":.01,"net_sharpe":.2,
                "regularized_sharpe":.1,"max_drawdown":-.02,"mean_gross_exposure":.5,"turnover":.1}]}}
        atomic_write_json(folder/"result.json",result)
        receipt(folder,"complete.json",["result.json"],{"status":"complete","task":task,
            "signature":stable_digest({"run":stable_digest(run_recipe),"task":task,"parents":parents})})
        return folder

    return output,study,grid,add_job


def no_preparation_or_device(monkeypatch):
    runner = importlib.import_module("trading_system.experiments.post_open_intraday.run")
    def refuse(*args,**kwargs):
        pytest.fail("Reporting must not prepare, bind current recipes or resolve/import Torch")
    for name in ("prepare","code_identity","environment","bind_recipe","FeatureStore"):
        monkeypatch.setattr(runner,name,refuse)
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(__getattr__=refuse))
    monkeypatch.setitem(sys.modules,"trading_system.models.neural.trainer",SimpleNamespace(resolve_device=refuse))
    return runner


def immutable_files(output):
    return {p.relative_to(output).as_posix():p.read_bytes() for p in output.rglob("*.json")
        if p.name not in ("report.json",)}


def test_partial_cuda_run_reports_on_cpu_without_prepare_or_recipe_mutation(saved_cuda_study,monkeypatch):
    output,study,grid,add_job = saved_cuda_study
    add_job(grid[0])
    before = immutable_files(output)
    runner = no_preparation_or_device(monkeypatch)
    report = runner.run(output.parent,output,study,TrainConfig(device="cpu",epochs=1),
        resume=True,stage="report",allow_non_pit=True)
    assert report["status"]=="partial" and report["completed"]==1
    assert before==immutable_files(output)
    assert not (output/"complete.json").exists()
    assert read_json(output/"run-recipe.json")["device"]=="cuda:0"


def test_complete_report_preserves_completion_manifest_and_all_bytes(saved_cuda_study,monkeypatch):
    output,study,grid,add_job = saved_cuda_study
    for task in grid:
        add_job(task)
    from trading_system.experiments.post_open_intraday.report import consolidate
    consolidate(output,study)
    files = ["run-recipe.json","plan.json","report.json","results.csv","summary.csv","paired-new-minus-old.csv"]
    files += ["jobs/"+task_name(task)+"/complete.json" for task in grid]
    receipt(output,"complete.json",files,{
        "signature":stable_digest(read_json(output/"run-recipe.json")),"status":"complete"})
    before = {p.relative_to(output).as_posix():p.read_bytes() for p in output.rglob("*") if p.is_file()}
    runner = no_preparation_or_device(monkeypatch)
    monkeypatch.setattr(runner,"consolidate",lambda *a:pytest.fail("Completed report must remain immutable"))
    report = runner.run(output.parent,output,study,TrainConfig(device="cpu"),
        resume=True,stage="report",allow_non_pit=True)
    assert report["status"]=="complete" and report["completed"]==12
    assert before=={name:(output/name).read_bytes() for name in before}


@pytest.mark.parametrize("damage",["bytes","signature","identity","parent"])
def test_reporting_refuses_corrupt_or_foreign_jobs(saved_cuda_study,monkeypatch,damage):
    output,study,grid,add_job = saved_cuda_study
    for task in grid[:3]:
        add_job(task)
    folder = output/"jobs"/task_name(grid[2] if damage=="parent" else grid[0])
    if damage=="bytes":
        (folder/"result.json").write_bytes(b"corrupt")
    elif damage=="parent":
        marker = read_json(folder/"complete.json")
        result = read_json(folder/"result.json")
        result["parent_receipts"]["gru"]="wrong-parent"
        atomic_write_json(folder/"result.json",result)
        receipt(folder,"complete.json",["result.json"],{k:v for k,v in marker.items() if k!="outputs"})
    else:
        marker = read_json(folder/"complete.json")
        marker["signature"]="wrong" if damage=="signature" else marker["signature"]
        if damage=="identity":
            marker["task"]={**grid[0],"seed":99}
        atomic_write_json(folder/"complete.json",marker)
    runner = no_preparation_or_device(monkeypatch)
    with pytest.raises(ValueError,match="corrupt|signature|identity|parents"):
        runner.run(output.parent,output,study,TrainConfig(device="cpu"),
            resume=True,stage="report",allow_non_pit=True)
    assert not (output/"report.json").exists()


def test_reporting_refuses_wrong_study_and_unowned_output(saved_cuda_study,tmp_path,monkeypatch):
    output,study,_,_ = saved_cuda_study
    runner = no_preparation_or_device(monkeypatch)
    with pytest.raises(ValueError,match="different study"):
        runner.run(output.parent,output,replace(study,seeds=(7,)),TrainConfig(device="cpu"),
            resume=True,stage="report",allow_non_pit=True)
    fresh = tmp_path/"fresh"
    with pytest.raises(ValueError,match="existing owned"):
        runner.run(tmp_path,fresh,study,TrainConfig(device="cpu"),
            resume=True,stage="report",allow_non_pit=True)
    assert not fresh.exists()


def test_reporting_refuses_changed_preparation_and_plan(saved_cuda_study,monkeypatch):
    output,study,_,_ = saved_cuda_study
    runner = no_preparation_or_device(monkeypatch)
    plan = read_json(output/"plan.json")
    atomic_write_json(output/"plan.json",{**plan,"expected":999})
    with pytest.raises(ValueError,match="different study"):
        runner.run(output.parent,output,study,TrainConfig(device="cpu"),
            resume=True,stage="report",allow_non_pit=True)
    atomic_write_json(output/"plan.json",plan)
    recipe = read_json(output/"prepared/preparation-recipe.json")
    atomic_write_json(output/"prepared/preparation-recipe.json",{**recipe,"code":{"changed":"yes"}})
    with pytest.raises(ValueError,match="signature"):
        runner.run(output.parent,output,study,TrainConfig(device="cpu"),
            resume=True,stage="report",allow_non_pit=True)
