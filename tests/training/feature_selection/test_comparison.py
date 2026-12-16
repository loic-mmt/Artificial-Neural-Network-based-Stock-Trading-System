from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from trading_system.artifacts.multimodal_study import atomic_write_json
from trading_system.training.feature_selection import load_selection
from trading_system.training.feature_selection import comparison as module
from trading_system.training.feature_selection.artifacts import artifact_path, load_screening, verify_manifest
from trading_system.training.feature_selection.comparison import BudgetConfig, compare_budgets, prepare_fold
from trading_system.training.pfe_screening import read_json, sha256


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "screening"
    root.mkdir()
    rng = np.random.default_rng(19)
    n = 1400
    values = rng.normal(size=(n, 8)).astype(np.float32)
    dates = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    keys = pd.DataFrame({"timestamp": dates, "ticker": "A", "structural_bar_close": dates + pd.Timedelta(hours=1),
                         "target_available_at": dates + pd.Timedelta(hours=6),
                         "target": .03 * values[:, 0] + rng.normal(0, .01, n)})
    keys.to_parquet(root / "sample_keys.parquet", index=False)
    np.save(root / "values.npy", values)
    columns = [{"name": f"x{i}", "block": "market" if i >= 6 else "prices", "family": f"f-{i%3}",
                "global_block": i >= 6, "is_presence_mask": False} for i in range(8)]
    atomic_write_json(root / "columns.json", {"candidates": columns, "protected_masks": [
        {"name": "present", "block": "prices", "family": "quality", "is_presence_mask": True}]})
    atomic_write_json(root / "recipe.json", {"configuration": {"horizon": 5}})
    folds = [{"fold": fold, "inner_train_end": dates[a].isoformat(), "outer_train_end": dates[b].isoformat(),
              "outer_validation_end": dates[c].isoformat()}
             for fold, (a, b, c) in enumerate(((500, 700, 900), (700, 900, 1100), (900, 1100, 1300)))]
    # No sealed-holdout row in this synthetic source either.
    atomic_write_json(root / "report.json", {"target_horizon": 5,
                      "development_end_exclusive": (dates[-1] + pd.Timedelta(hours=1)).isoformat()})
    atomic_write_json(root / "cache-ready.json", {"folds": folds})
    for fold in folds:
        atomic_write_json(root / f"fold-{fold['fold']}.json", {**fold, "selected_columns": [r["name"] for r in columns]})
    seal_source(root)
    return root


def seal_source(root):
    atomic_write_json(root / "complete.json", {"outputs": {p.name: sha256(p) for p in root.iterdir()
                                                         if p.name != "complete.json"}})


def config():
    return BudgetConfig(budgets=(2, 4, 6), min_observed=10, min_overlap=32, correlation_rows=128, threads=1)


def test_select_then_compare_interruption_resume_zero_refits(source, tmp_path, monkeypatch):
    output = tmp_path / "budgets"
    before = {p.name: sha256(p) for p in source.iterdir()}
    dry = compare_budgets(source, output, config=config(), allow_non_pit=True, dry_run=True)
    assert dry["maximum_fits"] == 18 and not output.exists()
    selected = compare_budgets(source, output, config=config(), stage="select", allow_non_pit=True)
    assert selected["fits"] == 0
    assert all(f["feasible_budgets"] == [2, 4, 6] for f in selected["folds"])
    selection_path = output / "fold-0/selection-2.json"
    selection_time = selection_path.stat().st_mtime_ns
    calls = []
    original = module._model
    def interrupted(name):
        if len(calls) == 3:
            raise RuntimeError("synthetic interruption")
        calls.append(name)
        return original(name)
    monkeypatch.setattr(module, "_model", interrupted)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        compare_budgets(source, output, config=config(), resume=True, allow_non_pit=True)
    assert len(list(output.rglob("fit-*.receipt.json"))) == 3
    monkeypatch.setattr(module, "_model", lambda name: (calls.append(name), original(name))[1])
    report = compare_budgets(source, output, config=config(), resume=True, allow_non_pit=True)
    assert len(calls) == report["fits"] == 18
    assert len(report["recommendations"]) == 3 and not report["neural_training_launched"]
    assert selection_path.stat().st_mtime_ns == selection_time
    assert before == {p.name: sha256(p) for p in source.iterdir()}
    monkeypatch.setattr(module, "_model", lambda name: pytest.fail("Resume must not refit"))
    assert compare_budgets(source, output, config=config(), resume=True, allow_non_pit=True) == report
    for fold in range(3):
        chosen = load_selection(output, fold=fold, allow_non_pit=True)
        assert chosen["budget"] in (2, 4, 6)
        assert len(chosen["node_columns"]) + len(chosen["market_columns"]) == chosen["budget"]
        assert not chosen["masks_are_model_inputs"]
        a, b, c = [load_selection(output, fold=fold, budget=k, allow_non_pit=True)["selected_columns"] for k in (2, 4, 6)]
        assert a == b[:2] and b == c[:4]
    with pytest.raises(ValueError, match="different outer TRAIN"):
        load_selection(output, fold=0, allow_non_pit=True, expected_outer_train_end="2020-01-01")
    with pytest.raises(ValueError, match="non-PIT"):
        load_selection(output, fold=0)
    with pytest.raises(ValueError, match="Changed code"):
        compare_budgets(source, output, config=replace(config(), selection_tolerance=.01), resume=True, allow_non_pit=True)
    with pytest.raises(ValueError, match="Non-empty"):
        compare_budgets(source, output, config=config(), allow_non_pit=True)
    selection_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed or corrupt"):
        compare_budgets(source, output, config=config(), resume=True, allow_non_pit=True)


def test_selection_unchanged_by_future_values_and_targets(source, tmp_path):
    cache = load_screening(source, allow_non_pit=True)
    fold = cache.folds[0]
    keys, values = cache.keys.copy(), cache.values.copy()
    future = keys.structural_bar_close.ge(pd.Timestamp(fold["inner_train_end"]))
    keys.loc[future, "target"] *= -1e6
    values[future] = np.nan
    changed = replace(cache, keys=keys, values=values)
    outputs = [tmp_path / "normal", tmp_path / "future_changed"]
    for item, output in zip((cache, changed), outputs):
        output.mkdir()
        prepare_fold(item, output, fold, config(), "test-recipe")
    assert (outputs[0] / "fold-0/ranking.csv").read_bytes() == (outputs[1] / "fold-0/ranking.csv").read_bytes()
    assert read_json(outputs[0] / "fold-0/selection-6.json") == read_json(outputs[1] / "fold-0/selection-6.json")


def test_insufficient_budget_never_padded(source, tmp_path):
    output = tmp_path / "infeasible"
    settings = replace(config(), budgets=(2, 4, 100))
    result = compare_budgets(source, output, config=settings, stage="select", allow_non_pit=True)
    assert all(f["infeasible_budgets"] == [100] for f in result["folds"])
    assert not list(output.rglob("selection-100.*"))
    with pytest.raises(ValueError, match="No requested budget"):
        compare_budgets(source, tmp_path / "none", config=replace(config(), budgets=(100,)), stage="select", allow_non_pit=True)


def test_changed_partial_selection_refused_instead_of_silent_reranking(source, tmp_path):
    output = tmp_path / "partial"
    compare_budgets(source, output, config=config(), stage="select", allow_non_pit=True)
    (output / "fold-0/selection-2.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed or corrupt"):
        compare_budgets(source, output, config=config(), stage="select", resume=True, allow_non_pit=True)


def test_existing_unrelated_output_is_not_adopted(source, tmp_path):
    output = tmp_path / "unrelated"
    output.mkdir()
    user_file = output / "mine.txt"
    user_file.write_text("preserve", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-empty"):
        compare_budgets(source, output, config=config(), resume=True, allow_non_pit=True)
    assert user_file.read_text(encoding="utf-8") == "preserve"


def test_cli_defaults_budget_scope_and_import_safe():
    from trading_system.pipelines.compare_pfe_budgets import build_parser
    args = build_parser().parse_args([])
    assert args.budgets == [256, 512, 1024] and args.stage == "compare"
    assert args.threads == 2 and not args.exploratory_non_pit
    import scripts.training.compare_pfe_feature_budgets as script
    assert callable(script.main)


def test_input_integrity_consent_paths_and_holdout(source, tmp_path):
    with pytest.raises(ValueError, match="non-PIT"):
        load_screening(source)
    cache = load_screening(source, allow_non_pit=True)
    assert not cache.values.flags.writeable
    for output in (source, source.parent, source / "child"):
        with pytest.raises(ValueError, match="separate"):
            compare_budgets(source, output, config=config(), allow_non_pit=True, dry_run=True)
    with pytest.raises(ValueError, match="escapes"):
        artifact_path(source, "../outside")
    with pytest.raises(ValueError, match="manifest"):
        verify_manifest(source, {})
    keys = cache.keys.copy()
    keys.loc[0, "timestamp"] = pd.Timestamp("2027-01-01", tz="UTC")
    keys.to_parquet(source / "sample_keys.parquet", index=False)
    with pytest.raises(ValueError, match="corrupt"):
        load_screening(source, allow_non_pit=True)
    seal_source(source)
    with pytest.raises(ValueError, match="holdout"):
        load_screening(source, allow_non_pit=True)


@pytest.mark.parametrize("kwargs", [{"budgets": (512, 256)}, {"budgets": (True,)}, {"budgets": ()},
    {"threads": 0}, {"clip": np.inf}, {"selection_tolerance": np.nan}, {"correlation_rows": 2.5}])
def test_invalid_configuration_refused(kwargs):
    with pytest.raises(ValueError):
        BudgetConfig(**kwargs)
