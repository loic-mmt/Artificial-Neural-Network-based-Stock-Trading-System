"""Feature routing/selection metadata belongs to the immutable cache contract."""
from copy import deepcopy
import importlib
from pathlib import Path

import pytest

from trading_system.experiments.post_open_intraday.artifacts import (
    atomic_write_json, bind_recipe, code_identity, sha256_file, stable_digest,
)
from trading_system.experiments.post_open_intraday.config import StudyConfig


prepare_module = importlib.import_module("trading_system.experiments.post_open_intraday.prepare")


@pytest.fixture
def frozen_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_module, "code_identity", lambda: {"implementation.py": "unchanged-code"})
    monkeypatch.setattr(prepare_module, "environment", lambda: {"python": "frozen-test-runtime"})
    source = tmp_path / "registered-source.json"
    atomic_write_json(source, {"feature_values": [1.0, 2.0]})
    columns = [{"name": "returns.value", "block": "ohlcv", "family": "returns",
                "global_block": False, "is_presence_mask": False}]
    masks = [{"name": "returns.mask.available", "block": "ohlcv", "family": "returns",
              "global_block": False, "is_presence_mask": True}]
    sources = [{"path": source.name, "sha256": sha256_file(source), "block": "ohlcv"}]
    return StudyConfig(), columns, masks, sources, source


def test_code_identity_includes_the_feature_registry_implementation():
    relative = "src/trading_system/training/pfe_screening.py"
    root = Path(__file__).resolve().parents[3]
    identity = code_identity()
    assert relative in identity
    assert identity[relative] == sha256_file(root / relative)


def test_preparation_recipe_binds_the_full_registry(frozen_registry):
    config, columns, masks, sources, _ = frozen_registry
    recipe = prepare_module.preparation_recipe(config, columns, masks, sources)
    assert recipe["registry"] == {"columns": columns, "protected_masks": masks}
    assert recipe["inputs"] == sources
    assert recipe["holdout_opened"] is False


@pytest.mark.parametrize("changed_field", ["global_block", "family", "protected_masks"])
def test_registry_only_changes_refuse_cache_reuse_without_changing_sources(
    frozen_registry, tmp_path, changed_field,
):
    config, columns, masks, sources, source = frozen_registry
    source_bytes = source.read_bytes()
    original = prepare_module.preparation_recipe(config, columns, masks, sources)
    signature = bind_recipe(tmp_path, "preparation-recipe.json", original)
    old_recipe_bytes = (tmp_path / "preparation-recipe.json").read_bytes()
    assert bind_recipe(tmp_path, "preparation-recipe.json", original) == signature

    changed_columns, changed_masks = deepcopy(columns), deepcopy(masks)
    if changed_field == "protected_masks":
        changed_masks[0]["name"] = "returns.mask.reclassified"
    elif changed_field == "global_block":
        changed_columns[0]["global_block"] = True
    else:
        changed_columns[0]["family"] = "reclassified-family"
    changed = prepare_module.preparation_recipe(config, changed_columns, changed_masks, sources)
    assert changed["inputs"] == original["inputs"]
    assert changed["code"] == original["code"]
    assert stable_digest(changed) != signature
    with pytest.raises(ValueError, match="changed; use a new destination"):
        bind_recipe(tmp_path, "preparation-recipe.json", changed)
    assert (tmp_path / "preparation-recipe.json").read_bytes() == old_recipe_bytes
    assert source.read_bytes() == source_bytes
    assert sha256_file(source) == sources[0]["sha256"]


def test_prepare_refuses_a_pre_patch_recipe_before_opening_cached_outputs(
    frozen_registry, tmp_path, monkeypatch,
):
    config, columns, masks, sources, source = frozen_registry
    output = tmp_path / "prepared"
    output.mkdir()
    legacy = prepare_module.preparation_recipe(config, columns, masks, sources)
    legacy.pop("registry")
    bind_recipe(output, "preparation-recipe.json", legacy)
    before = (output / "preparation-recipe.json").read_bytes()
    source_before = source.read_bytes()
    monkeypatch.setattr(prepare_module, "inventory", lambda *args: (columns, masks, sources, {}))

    def no_cached_read(*args, **kwargs):
        pytest.fail("A stale recipe must be refused before any cached artifact is read")

    monkeypatch.setattr(prepare_module, "verified", no_cached_read)
    with pytest.raises(ValueError, match="changed; use a new destination"):
        prepare_module.prepare(tmp_path, output, config)
    assert (output / "preparation-recipe.json").read_bytes() == before
    assert source.read_bytes() == source_before
