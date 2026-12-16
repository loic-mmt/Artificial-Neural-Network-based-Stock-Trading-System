"""Inventory reuse is hash-checked and cannot silently change a sealed batch."""
import json
from pathlib import Path
import hashlib
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())))
import scripts.pfe.news.review_us_news_batch as workflow


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    if not hasattr(hashlib, "file_digest"):
        pytest.skip("Frozen PFE hashing requires hashlib.file_digest; use the isolated PFE interpreter")
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    source = tmp_path / "data/derived/pfe-news/old/inventory"
    source.mkdir(parents=True)
    chunk = source / "chunks/00000.parquet"
    chunk.parent.mkdir()
    chunk.write_bytes(b"verified-inventory-chunk")
    report = source / "report.json"
    report.write_text(json.dumps(dict(sources=1, reviewed_facts_created=0)), encoding="utf-8")
    (source / "manifest.json").write_text(json.dumps([
        dict(path="chunks/00000.parquet", sha256=workflow.sha256(chunk), rows=1),
        dict(path="report.json", sha256=workflow.sha256(report)),
    ]), encoding="utf-8")
    config = tmp_path / "config.json"
    cfg = dict(root="data/derived/pfe-news/next", inventory_from=source.relative_to(tmp_path).as_posix())
    config.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(workflow.batch, "CONFIG", config)
    return source, tmp_path / cfg["root"] / "inventory", config


def test_inventory_reuses_verified_chunks_and_resumes_without_reparsing(inventory):
    source, target, _ = inventory
    result = workflow.inherited_inventory(SimpleNamespace(resume=True))
    assert result["new_network_requests"] == 0
    assert result["reparsed_documents"] == 0
    assert result["reviewed_facts_created"] == 0
    assert (target / "chunks/00000.parquet").read_bytes() == (source / "chunks/00000.parquet").read_bytes()
    first = (target / "manifest.json").read_bytes()
    assert workflow.inherited_inventory(SimpleNamespace(resume=True)) == result
    assert (target / "manifest.json").read_bytes() == first


def test_inventory_refuses_modified_source(inventory):
    source, target, _ = inventory
    (source / "chunks/00000.parquet").write_bytes(b"modified")
    with pytest.raises(ValueError):
        workflow.inherited_inventory(SimpleNamespace(resume=True))
    assert not target.exists()


def test_inventory_refuses_modified_destination(inventory):
    _, target, _ = inventory
    workflow.inherited_inventory(SimpleNamespace(resume=True))
    (target / "chunks/00000.parquet").write_bytes(b"modified")
    with pytest.raises(ValueError):
        workflow.inherited_inventory(SimpleNamespace(resume=True))


def test_inventory_refuses_changed_recipe(inventory):
    _, target, config = inventory
    workflow.inherited_inventory(SimpleNamespace(resume=True))
    first = (target / "manifest.json").read_bytes()
    cfg = json.loads(config.read_bytes())
    cfg["policy"] = "changed review inputs"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        workflow.inherited_inventory(SimpleNamespace(resume=True))
    assert (target / "manifest.json").read_bytes() == first
