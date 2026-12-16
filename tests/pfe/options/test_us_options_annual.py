"""Annual option queue safety and causal PFE price/volume adapters, offline."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3, 12) or not (ROOT / ".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+", allow_module_level=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".cache/PFE/src"))
import scripts.pfe.options.build_us_options_pfe_features as feature
import scripts.pfe.options.run_us_options_pfe as runner


@pytest.fixture
def archive():
    return pd.DataFrame({"ts": pd.to_datetime(["2026-01-02T14:00Z", "2026-01-02T14:00Z", "2026-01-02T15:00Z"]),
             "underlying": ["X"] * 3, "expiry": ["2026-01-09"] * 3, "opt_type": ["C", "P", "C"],
             "strike": [100., 100., 100.], "osi": ["O:X260109C00100000", "O:X260109P00100000", "O:X260109C00100000"],
             "open": [2., 3., 3.], "high": [3., 3., 4.], "low": [2., 2., 3.],
             "close": [3., 2., 4.], "volume": [10., 5., 8.]})


@pytest.fixture
def market():
    index = pd.date_range("2026-01-02T13:00Z", periods=5, freq="h", name="timestamp")
    return pd.DataFrame({"close": [100.] * 5}, index=index)


def normalize(frame):
    return feature.normalize_archive(frame, "X", pd.Timestamp("2025-10-14T00:00Z"), pd.Timestamp("2026-10-14T00:00Z"))


def test_normalize_preserves_contracts_and_does_not_invent_missing_fields(archive):
    normalized = normalize(archive)
    assert len(normalized) == 3 and normalized.ticker.nunique() == 2
    assert not any(c in normalized for c in ("iv", "gamma", "premium", "print_count"))


@pytest.mark.parametrize("change", ["offgrid", "wrong_symbol", "duplicate", "bad_ohlc", "past_expiry", "negative_volume"])
def test_bad_archives_fail_closed(archive, change):
    if change == "offgrid":
        archive.loc[0, "ts"] += pd.Timedelta(minutes=1)
    elif change == "wrong_symbol":
        archive.loc[0, "underlying"] = "OTHER"
    elif change == "duplicate":
        archive = pd.concat([archive, archive.iloc[:1]])
    elif change == "bad_ohlc":
        archive.loc[0, "high"] = 1.
    elif change == "past_expiry":
        archive.loc[0, "expiry"] = "2025-01-01"
    elif change == "negative_volume":
        archive.loc[0, "volume"] = -1.
    with pytest.raises(ValueError):
        normalize(archive)


def test_exact_hour_counts_ratios_and_price_transforms(archive, market):
    result = feature.build_features(normalize(archive), market)
    at = pd.Timestamp("2026-01-02T14:00Z")
    assert result.loc[at, "options.hour_volume.total_volume"] == 15
    assert result.loc[at, "options.hour_volume.put_call_volume_ratio"] == .5
    assert result.loc[at, "options.hour_all.traded_contract_count"] == 2
    assert result.loc[at, "options.hour_all.close_volume_weighted"] == pytest.approx(40 / 15)
    assert result.loc[at, "options.hour_call.intrabar_return_volume_weighted"] == .5
    assert result.loc[at, "options.hour_all.moneyness_volume_weighted"] == 1.
    assert len(result.columns) == 31
    assert not result.columns.str.contains(r"\.(?:iv|gamma|premium|greeks)(?:_|$)").any()


def test_no_hour_fill_and_no_future_dependence(archive, market):
    result = feature.build_features(normalize(archive), market)
    prefix = feature.build_features(normalize(archive.iloc[:2]), market.iloc[:2])
    assert_frame_equal(prefix, result.loc[prefix.index], check_freq=False)
    after = pd.Timestamp("2026-01-02T16:00Z")
    assert result.loc[after, "options.mask.observed_hour"] == 0
    assert np.isnan(result.loc[after, "options.hour_volume.total_volume"])
    assert result["options.mask.point_in_time"].eq(0).all()


def test_empty_archive_is_missing_not_zero_activity(archive, market):
    result = feature.build_features(normalize(archive.iloc[:0]), market)
    assert result.columns.tolist() == list(feature.FEATURE_NAMES)
    assert result.loc[:, ~result.columns.str.contains(r"\.mask\.")].isna().all().all()
    assert result["options.mask.observed_hour"].eq(0).all()


def test_zero_prices_are_not_changed_and_remain_in_volume(archive, market):
    archive.loc[0, ["open", "high", "low", "close"]] = 0.
    normalized = normalize(archive)
    result = feature.build_features(normalized, market)
    at = pd.Timestamp("2026-01-02T14:00Z")
    assert result.loc[at, "options.hour_volume.total_volume"] == 15
    assert result.loc[at, "options.hour_all.positive_price_volume_coverage"] == pytest.approx(1 / 3)
    assert np.isnan(result.loc[at, "options.hour_call.intrabar_return_volume_weighted"])
    assert normalized.loc[normalized.contract_type.eq("call"), "open"].iloc[0] == 0


def test_quota_respects_provider_and_sliding_local_window():
    usage = {"exports_cap_hour": 5, "exports_this_hour": 0}
    assert runner.quota_delay(usage, [], 4000) == 0
    assert runner.quota_delay({**usage, "exports_this_hour": 5}, [], 4000) == 60
    assert runner.quota_delay(usage, [500, 600, 700, 800, 900], 4000) == 105
    assert runner.quota_delay(usage, [1, 2, 3, 4, 5], 4000) == 0
    with pytest.raises(ValueError):
        runner.quota_delay({"exports_cap_hour": 0}, [], 1)


def test_singleton_lock_prevents_two_collectors(tmp_path):
    with runner.single_runner(tmp_path / "run.lock"):
        with pytest.raises(ValueError, match="already holds"):
            with runner.single_runner(tmp_path / "run.lock"):
                pass


def test_raw_store_uses_explicit_archive_budget_not_small_page_default(tmp_path):
    args = SimpleNamespace(archive_dir=tmp_path / "rawout", output_dir=tmp_path / "features")
    recipe = {"inputs": [], "unavailable": [], "max_file_bytes": 2048}
    r = runner.Runner(args, recipe, object())
    assert r.store.max_page_bytes == 2048
    collection = r.store.begin("lse", "test", {"sample": "offline"})
    r.store.write_page(collection, "parquet", b"x" * 1536, complete=True)
    assert len(r.store.read_page(collection, "parquet")) == 1536


def test_intent_is_durable_before_post_and_unknown_response_not_recreated(tmp_path, monkeypatch):
    r = runner.Runner.__new__(runner.Runner)
    r.root, r.output = tmp_path, tmp_path / "out"
    r.recipe = {"start": "2025-10-14T00:00:00+00:00", "end_exclusive": "2026-10-14T00:00:00+00:00"}
    r.recipe_hash = "test"
    r.jobs, r.attempts, r.new_exports = {}, [], 0
    r.ledger_path = tmp_path / "attempts.json"
    r.progress = lambda *args, **kw: None
    r.usage = lambda: {"exports_cap_hour": 5, "exports_this_hour": 0}
    r.transport = object()

    def fail(transport, path, payload):
        stored = json.loads((tmp_path / "jobs/X.json").read_text())
        assert stored["creation_in_flight"]
        raise ValueError("uncertain network outcome")

    monkeypatch.setattr(runner, "export_metadata", fail)
    item = {"ticker": "X", "underlying": "X"}
    with pytest.raises(ValueError, match="uncertain"):
        r.create_job(item)
    assert len(json.loads(r.ledger_path.read_text())) == 1
    with pytest.raises(ValueError, match="Uncertain prior"):
        r.obtain(item)
