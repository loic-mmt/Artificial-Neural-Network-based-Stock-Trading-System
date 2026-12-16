"""Physical PFE implementations and strictly verified archived source lineage."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.pfe import _source_identity as identity
from scripts.pfe._source_layout import relocate_source

ROOT = identity.ROOT
LAYOUT = json.loads((ROOT / "scripts/pfe/layout.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("old,new", LAYOUT["entrypoints"].items())
def test_pfe_has_one_live_implementation_and_exact_archived_source(old, new):
    assert not (ROOT / old).exists()
    archive = identity.archived_source(new)
    assert archive.suffix == ".txt"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == LAYOUT["preserved_source_sha256"][old]
    assert identity.sealed_sha256(ROOT / old) == identity.sealed_sha256(ROOT / new)
    assert identity.sealed_sha256(ROOT / old) == LAYOUT["preserved_source_sha256"][old]
    assert hashlib.sha256((ROOT / new).read_bytes()).hexdigest() != identity.sealed_sha256(new)
    assert identity.script_path(Path(old).name) == ROOT / new


@pytest.mark.parametrize("old,new", [*LAYOUT["moves"]["docs"].items(),
                                     *LAYOUT["moves"]["tests"].items()])
def test_no_legacy_document_or_test_aliases(old, new):
    assert (ROOT / new).is_file()
    assert not (ROOT / old).exists()


def test_pfe_namespace_does_not_mask_the_external_library():
    assert not (ROOT / "scripts/pfe/__init__.py").exists()


@pytest.mark.parametrize("name", ["../x.py", "a/b.py", "a\\b.py", "missing.py"])
def test_commands_are_resolved_only_from_the_registered_inventory(name):
    with pytest.raises(ValueError):
        identity.script_path(name)


@pytest.fixture
def relocated(tmp_path, monkeypatch):
    old, new = "scripts/probe.py", "scripts/pfe/context/probe.py"
    mapping = {old: new}
    original = '"""Original implementation."""\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\ndef compute(x): return x * 2\n'
    archive = tmp_path / "scripts/pfe/_archive/v1/probe.py.txt"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(original.encode("utf-8"))
    runtime = tmp_path / new
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(relocate_source(original, mapping).encode("utf-8"))
    layout = dict(version=2, entrypoints=mapping,
        archived_sources={old: archive.relative_to(tmp_path).as_posix()},
        preserved_source_sha256={old: hashlib.sha256(archive.read_bytes()).hexdigest()})
    (tmp_path / "scripts/pfe/layout.json").write_text(json.dumps(layout), encoding="utf-8")
    monkeypatch.setattr(identity, "ROOT", tmp_path)
    return old, runtime, archive


def test_runtime_formula_change_refuses_historical_source_identity(relocated):
    old, runtime, archive = relocated
    assert identity.sealed_sha256(old) == hashlib.sha256(archive.read_bytes()).hexdigest()
    runtime.write_text(runtime.read_text(encoding="utf-8").replace("x * 2", "x * 3"), encoding="utf-8")
    with pytest.raises(ValueError, match="mechanical relocation"):
        identity.sealed_sha256(old)


def test_changed_archive_is_not_accepted_even_with_unchanged_runtime(relocated):
    old, runtime, archive = relocated
    archive.write_bytes(archive.read_bytes() + b"# modified\n")
    with pytest.raises(ValueError, match="Archived source changed"):
        identity.sealed_sha256(runtime)


def test_recipe_logical_paths_and_snapshots_remain_unchanged(relocated, tmp_path):
    old, runtime, archive = relocated
    saved = tmp_path / "recipe.json"
    payload = {"code": {str(tmp_path / old): hashlib.sha256(archive.read_bytes()).hexdigest()}}
    saved.write_text(json.dumps(payload), encoding="utf-8")
    before = saved.read_bytes()
    assert identity.sealed_code([runtime]) == payload["code"]
    assert identity.sealed_code([runtime], style="relative") == {
        str(Path(old)): hashlib.sha256(archive.read_bytes()).hexdigest()}
    assert saved.read_bytes() == before


def test_other_code_and_data_hashes_are_never_remapped(relocated, tmp_path):
    source = tmp_path / "input.parquet"
    source.write_bytes(b"original-data")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    assert identity.sealed_sha256(source) == expected
    source.write_bytes(b"changed-data")
    assert identity.sealed_sha256(source) != expected
    with pytest.raises(FileNotFoundError):
        identity.sealed_sha256(tmp_path / "scripts/unregistered.py")


def test_duplicate_or_unknown_identity_styles_are_rejected(relocated):
    old, runtime, archive = relocated
    with pytest.raises(ValueError, match="Duplicate"):
        identity.sealed_code([old, runtime])
    with pytest.raises(ValueError, match="style"):
        identity.sealed_code([runtime], style="unknown")


def test_shared_recipe_resumes_without_rewriting_and_still_refuses_changed_data(tmp_path):
    if not hasattr(hashlib, "file_digest"):
        pytest.skip("Use the isolated PFE interpreter for the original hashing helper")
    from scripts.pfe import us_pfe_completion_common as common
    old = "scripts/build_us_pfe_completion.py"
    runtime = ROOT / LAYOUT["entrypoints"][old]
    data = tmp_path / "input.json"
    data.write_bytes(b"original-data")
    output = tmp_path / "output"
    output.mkdir()
    saved = dict(version=1, pfe_revision=common.PFE_REVISION,
        start=common.START, end_exclusive=common.END,
        inputs={str(data.resolve()): common.sha256(data)},
        code={str(ROOT / old): LAYOUT["preserved_source_sha256"][old]},
        point_in_time=False, captured_at="2026-10-14T00:00:00+00:00")
    receipt = output / "recipe.json"
    receipt.write_text(json.dumps(saved), encoding="utf-8")
    original_bytes = receipt.read_bytes()
    assert common.recipe(output, [data], resume=True, code_paths=[runtime]) == saved
    assert receipt.read_bytes() == original_bytes
    data.write_bytes(b"modified-data")
    with pytest.raises(ValueError, match="Changed completion recipe"):
        common.recipe(output, [data], resume=True, code_paths=[runtime])
    assert receipt.read_bytes() == original_bytes


def test_pfe_launchers_construct_real_canonical_child_paths(monkeypatch):
    from scripts.pfe import run_us_pfe_completion as completion
    from scripts.pfe.graph import run_us_counterparty_features as counterparties
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    completion.launch("build_us_pfe_completion.py", "--stage", "local", "--resume")
    counterparties.main(["--stage", "collect"])
    assert len(calls) == 2
    for command, kwargs in calls:
        assert command[:2] == [sys.executable, "-u"]
        assert Path(command[2]).is_file()
        assert Path(command[2]).is_relative_to(ROOT / "scripts/pfe")
        assert kwargs == {"cwd": ROOT, "check": True}


def test_canonical_pfe_functions_remain_importable_in_windows_spawn(tmp_path):
    probe = tmp_path / "spawn_probe.py"
    probe.write_text(
        "import sys, multiprocessing\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from scripts.pfe.ohlcv.build_us_hourly_pfe_features import bounds\n"
        "if __name__ == '__main__':\n"
        "    with multiprocessing.get_context('spawn').Pool(1) as pool:\n"
        "        start, end = pool.apply(bounds, ('2026-10-14T00:00:00Z',))\n"
        "        print(start.isoformat(), end.isoformat())\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-B", str(probe)], cwd=ROOT,
                            capture_output=True, text=True, timeout=45, check=True)
    assert result.stdout.strip() == "2025-10-14T00:00:00+00:00 2026-10-14T00:00:00+00:00"
