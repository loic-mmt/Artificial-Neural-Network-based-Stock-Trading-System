"""Physical configuration relocation without version guessing or recipe rewrites."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from trading_system.config_paths import (
    ROOT, data_config_moves, logical_config_path, physical_config_path,
)
from scripts.pfe import _source_identity as identity

LAYOUT = json.loads((ROOT / "configs/data/layout.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("old,record", LAYOUT["files"].items())
def test_original_configuration_bytes_have_one_canonical_location(old, record):
    source = ROOT / record["path"]
    assert not (ROOT / old).exists()
    assert source.is_file()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == record["sha256"]
    assert physical_config_path(ROOT / old) == source
    assert physical_config_path(source) == source
    assert logical_config_path(source) == ROOT / old
    assert logical_config_path(ROOT / old) == ROOT / old
    assert identity.sealed_sha256(ROOT / old) == record["sha256"]
    assert identity.sealed_inputs([source]) == {str(ROOT / old): record["sha256"]}
    for previous in record.get("previous_paths", ()):
        assert not (ROOT / previous).exists()
        assert physical_config_path(ROOT / previous) == source
        assert logical_config_path(ROOT / previous) == ROOT / old
        assert identity.sealed_inputs([ROOT / previous]) == {str(ROOT / old): record["sha256"]}
    for consumer in record["used_by"]:
        assert record["path"] in (ROOT / consumer).read_text(encoding="utf-8")


def test_configuration_root_is_only_the_index_and_manifest():
    assert {p.name for p in (ROOT / "configs/data").iterdir() if p.is_file()} == {
        "README.md", "layout.json"}
    assert sum(r["status"] == "active" for r in LAYOUT["files"].values()) == 10
    assert sum(r["status"] == "archive" for r in LAYOUT["files"].values()) == 28
    assert sum(r["status"] == "requirements" for r in LAYOUT["files"].values()) == 3
    folders = (ROOT / "configs/data/active", ROOT / "configs/data/archive", ROOT / "requirements/pfe")
    assert {p.relative_to(ROOT).as_posix() for folder in folders
            for p in folder.rglob("*") if p.suffix in {".json", ".txt"}} == {
        r["path"] for r in LAYOUT["files"].values()}


def test_only_the_retained_current_profile_is_classified_active():
    profile = LAYOUT["current_profile"]
    assert {name: len(roles) for name, roles in profile.items()} == {"graph": 6, "preparation": 2, "news": 2}
    selected = {old for roles in profile.values() for old in roles.values()}
    assert selected == {old for old, record in LAYOUT["files"].items() if record["status"] == "active"}
    assert all(old.endswith(".json") for old in selected)
    assert LAYOUT["files"]["configs/data/us_economic_gnn_v3.json"]["status"] == "archive"
    assert LAYOUT["files"]["configs/data/us_news_research_review_v3.json"]["status"] == "archive"
    assert LAYOUT["files"]["configs/data/us_economic_gnn_v3.json"]["used_by"]
    assert LAYOUT["files"]["configs/data/us_news_research_review_v3.json"]["used_by"]


def test_historical_configurations_are_not_excluded_from_git():
    git = shutil.which("git")
    if git is None:
        windows_git = Path("C:/Program Files/Git/cmd/git.exe")
        if windows_git.is_file():
            git = str(windows_git)
    if git is None:
        pytest.skip("Git is unavailable; file existence and checksums are still checked")
    files = "\n".join(record["path"] for record in LAYOUT["files"].values()) + "\n"
    result = subprocess.run([git, "check-ignore", "--no-index", "--stdin"],
        input=files, cwd=ROOT, text=True, capture_output=True, timeout=10)
    assert result.returncode == 1 and not result.stdout, (result.stdout, result.stderr)


def test_defaults_are_not_silently_upgraded_to_the_maximum_version():
    from scripts.pfe import us_pfe_completion_common as completion
    from scripts.pfe.graph import build_us_economic_gnn as graph
    from scripts.pfe.news import review_us_news_remaining as news
    assert completion.CONFIG == ROOT / "configs/data/active/us_pfe_completion_v2.json"
    assert graph.CURATION == ROOT / "configs/data/archive/us_economic_gnn_v3.json"
    assert news.CONFIG == ROOT / "configs/data/archive/us_news_research_review_v3.json"
    assert (ROOT / "configs/data/active/us_economic_gnn_v4.json").is_file()
    assert (ROOT / "configs/data/active/us_news_research_review_v8_qualified.json").is_file()


@pytest.fixture
def moved_config(tmp_path, monkeypatch):
    old, new = "configs/data/settings_v1.json", "configs/data/archive/settings_v1.json"
    target = tmp_path / new
    target.parent.mkdir(parents=True)
    target.write_bytes(b'{"version": 1, "threshold": 0.5}\n')
    record = dict(path=new, status="archive", sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    manifest = tmp_path / "configs/data/layout.json"
    manifest.write_text(json.dumps(dict(version=1, files={old: record})), encoding="utf-8")
    sources = tmp_path / "scripts/pfe/layout.json"
    sources.parent.mkdir(parents=True)
    sources.write_text(json.dumps(dict(entrypoints={})), encoding="utf-8")
    monkeypatch.setattr(identity, "ROOT", tmp_path)
    return tmp_path, old, target, manifest


def test_resolver_is_not_a_latest_version_selector(moved_config):
    root, old, target, manifest = moved_config
    assert physical_config_path(root / old, root=root) == target
    missing = root / "configs/data/settings_v999.json"
    assert physical_config_path(missing, root=root) == missing
    with pytest.raises(FileNotFoundError):
        identity.sealed_sha256(missing)


def test_input_hashes_are_physical_even_for_archived_configurations(moved_config):
    root, old, target, manifest = moved_config
    saved_hash = identity.sealed_sha256(root / old)
    target.write_bytes(b'{"version": 1, "threshold": 0.75}\n')
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    assert actual != saved_hash
    assert identity.sealed_sha256(root / old) == actual
    assert identity.sealed_inputs([target]) == {str(root / old): actual}


def test_recipe_resumes_with_logical_config_identity_and_rejects_changed_bytes(moved_config):
    from scripts.pfe import us_pfe_completion_common as common
    root, old, target, manifest = moved_config
    output = root / "output"
    output.mkdir()
    saved = dict(version=1, pfe_revision=common.PFE_REVISION,
        start=common.START, end_exclusive=common.END,
        inputs={str(root / old): hashlib.sha256(target.read_bytes()).hexdigest()},
        code={}, point_in_time=False, captured_at="2026-10-14T00:00:00+00:00")
    recipe = output / "recipe.json"
    recipe.write_text(json.dumps(saved), encoding="utf-8")
    before = recipe.read_bytes()
    assert common.recipe(output, [target], resume=True, code_paths=[]) == saved
    assert recipe.read_bytes() == before
    target.write_bytes(b"changed configuration")
    with pytest.raises(ValueError, match="Changed completion recipe"):
        common.recipe(output, [target], resume=True, code_paths=[])
    assert recipe.read_bytes() == before


def test_relative_recipe_inputs_and_publication_fingerprints_keep_their_old_keys(moved_config):
    root, old, target, manifest = moved_config
    expected = hashlib.sha256(target.read_bytes()).hexdigest()
    assert identity.sealed_inputs([target], style="relative_if_local", root=root) == {str(Path(old)): expected}
    assert identity.sealed_code([target], style="relative") == {str(Path(old)): expected}
    with pytest.raises(ValueError, match="Duplicate"):
        identity.sealed_inputs([target, root / old])
    with pytest.raises(ValueError, match="style"):
        identity.sealed_inputs([target], style="unknown")


@pytest.mark.parametrize("bad", ["../outside.json", "configs/data/active/../../secret.json",
                                  "C:/outside.json", "configs/data/active/other_name.json"])
def test_layout_refuses_path_escapes_and_unregistered_renames(moved_config, bad):
    root, old, target, manifest = moved_config
    layout = json.loads(manifest.read_text(encoding="utf-8"))
    layout["files"][old]["path"] = bad
    manifest.write_text(json.dumps(layout), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid data configuration relocation"):
        data_config_moves(root)


def test_unrelated_paths_keep_their_original_hashes_and_names(moved_config):
    root, old, target, manifest = moved_config
    data = root / "data.bin"
    data.write_bytes(b"real input")
    assert physical_config_path(data, root=root) == data
    assert logical_config_path(data, root=root) == data
    assert identity.sealed_inputs([data]) == {str(data): hashlib.sha256(data.read_bytes()).hexdigest()}


def test_layout_cache_detects_same_length_same_timestamp_manifest_edits(moved_config):
    root, old, target, manifest = moved_config
    assert data_config_moves(root)[old] == target.relative_to(root).as_posix()
    previous = manifest.stat()
    original = manifest.read_bytes()
    changed = original.replace(b'"version": 1', b'"version": 9')
    assert len(changed) == len(original) and changed != original
    manifest.write_bytes(changed)
    os.utime(manifest, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    with pytest.raises(ValueError, match="Unsupported data configuration layout"):
        data_config_moves(root)


def test_layout_cache_does_not_expose_a_mutable_shared_mapping(moved_config):
    root, old, target, manifest = moved_config
    mapping = data_config_moves(root)
    mapping.clear()
    assert data_config_moves(root)[old] == target.relative_to(root).as_posix()


def test_previous_physical_locations_preserve_recipe_identity(moved_config):
    root, old, target, manifest = moved_config
    saved = json.loads(manifest.read_bytes())
    saved["version"] = 2
    previous = "configs/data/active/settings_v1.json"
    saved["files"][old]["previous_paths"] = [previous]
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    expected = hashlib.sha256(target.read_bytes()).hexdigest()
    assert physical_config_path(root / previous, root=root) == target
    assert logical_config_path(root / previous, root=root) == root / old
    assert identity.sealed_inputs([root / previous]) == {str(root / old): expected}


def test_environment_files_outside_configs_keep_their_original_logical_id(moved_config):
    root, old, target, manifest = moved_config
    requirement = root / "requirements/pfe/runtime_requirements.txt"
    requirement.parent.mkdir(parents=True)
    requirement.write_bytes(b"package==1.0\n")
    key = "configs/data/runtime_requirements.txt"
    previous = "configs/data/active/runtime_requirements.txt"
    saved = json.loads(manifest.read_bytes())
    saved["version"] = 2
    saved["files"][key] = dict(status="requirements", path="requirements/pfe/runtime_requirements.txt",
                               previous_paths=[previous])
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    expected = hashlib.sha256(requirement.read_bytes()).hexdigest()
    assert physical_config_path(root / previous, root=root) == requirement
    assert logical_config_path(requirement, root=root) == root / key
    assert identity.sealed_inputs([requirement]) == {str(root / key): expected}
    assert identity.sealed_sha256(root / previous) == expected
    requirement.write_bytes(b"package==2.0\n")
    assert identity.sealed_sha256(root / key) != expected


@pytest.mark.parametrize("previous", ["../secret.json", "requirements/pfe/settings_v1.json",
                                      "configs/data/active/other_name.json"])
def test_historical_locations_cannot_escape_or_rename_the_file(moved_config, previous):
    root, old, target, manifest = moved_config
    saved = json.loads(manifest.read_bytes())
    saved["version"] = 2
    saved["files"][old]["previous_paths"] = [previous]
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid historical configuration location"):
        data_config_moves(root)
