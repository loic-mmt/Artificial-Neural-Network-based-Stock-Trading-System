"""Offline bounded-feature contracts; isolated PFE Python 3.12+ only."""

import importlib.util
import json
from pathlib import Path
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
spec = importlib.util.spec_from_file_location("hourly_features", ROOT / "scripts/pfe/ohlcv/build_us_hourly_pfe_features.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def bars():
    rng = np.random.default_rng(4)
    index = pd.date_range("2025-10-01", periods=360, freq="h", tz="UTC", name="timestamp")
    close = 100 * np.exp(rng.normal(0, .002, len(index)).cumsum())
    opening = np.r_[100., close[:-1]]
    return pd.DataFrame({"open": opening, "high": np.maximum(opening, close) + .3,
                         "low": np.minimum(opening, close) - .3, "close": close,
                         "volume": rng.integers(1, 10000, len(index)).astype(float)}, index=index)


def test_calendar_year_not_fixed_row_count():
    start, end = module.bounds("2024-03-01T00:00:00Z")
    assert start == pd.Timestamp("2023-03-01", tz="UTC")
    assert (end - start).days == 366


def test_bounds_refuse_naive_time():
    with pytest.raises(ValueError, match="timezone"):
        module.bounds("2026-10-14")


@pytest.mark.parametrize("warmup", [0, 3, 1000])
def test_window_never_includes_future_or_unbounded_prefix(bars, warmup):
    start, end = bars.index[90], bars.index[250]
    result, prefix, target = module.take_window(bars, start, end, warmup)
    assert prefix == min(warmup, 90) and target == 160
    assert (result.index < end).all()
    assert len(result) == prefix + target
    assert result.index[-1] == bars.index[249]


def test_window_rejects_unsorted_bars(bars):
    with pytest.raises(ValueError, match="sorted"):
        module.take_window(bars.iloc[::-1], bars.index[90], bars.index[250], 10)


def test_compute_preserves_prefix_and_gaps_without_filling(bars):
    # Compare the identical initialization origin: no future observations may
    # change prior features, including confirmed pivots and session descriptors.
    bars = bars.drop(bars.index[120:126])
    expected = module.compute(bars.iloc[:240], "cpp")
    complete = module.compute(bars, "cpp")
    assert_frame_equal(expected, complete.loc[expected.index], atol=1e-10, rtol=1e-9)
    assert expected.index.equals(bars.index[:240])
    assert "returns.open_gap" not in expected
    assert expected.isna().any().any()
    assert expected.dtypes.eq("float64").all()


def test_native_matches_python_on_hourly_inputs(bars):
    expected = module.compute(bars.iloc[:150], "python")
    actual = module.compute(bars.iloc[:150], "cpp")
    assert_frame_equal(expected, actual, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("local_hour", [7, 8, 9])
def test_pivots_do_not_reveal_future_regular_session_presence(bars, local_hour):
    local = bars.index.tz_convert("America/New_York")
    positions = np.flatnonzero((local.day == 3) & (local.hour == local_hour))
    stop = positions[0] + 1
    prefix = module.compute(bars.iloc[:stop], "cpp")
    full = module.compute(bars, "cpp")
    assert np.isnan(prefix["session.previous_high"].iloc[-1])
    assert_frame_equal(prefix, full.loc[prefix.index], atol=1e-10, rtol=1e-9)


def test_profile_preserves_missing_and_constant_signals():
    frame = pd.DataFrame({"empty": [np.nan] * 3, "constant": [2., np.nan, 2.],
                          "variable": [0., 3., 6.]})
    stats = module.profile(frame).set_index("name")
    assert stats.loc["empty", "count"] == 0 and np.isnan(stats.loc["empty", "min"])
    assert stats.loc["constant", "count"] == 2 and stats.loc["constant", "m2"] == 0
    assert stats.loc["variable", "mean"] == 3 and stats.loc["variable", "zero_count"] == 1


def test_infinity_is_not_silently_profiled():
    with pytest.raises(ValueError, match="Infinite"):
        module.profile(pd.DataFrame({"x": [np.inf]}))


def test_merged_profiles_match_direct_calculation(tmp_path):
    frames = [pd.DataFrame({"signal": [1., np.nan, 3.], "absent": [np.nan] * 3,
                            "fixed": [2., 2., 2.]}),
              pd.DataFrame({"signal": [10., 12.], "absent": [np.nan, np.nan],
                            "fixed": [2., np.nan]})]
    receipts = []
    for i, frame in enumerate(frames):
        path = tmp_path / f"profile{i}.parquet"
        module.atomic_parquet(module.profile(frame), path)
        receipts.append({"rows": len(frame), "profile": {"path": path.name}})
    result = module.aggregate_profiles(tmp_path, receipts).set_index("name")
    joined = pd.concat(frames, ignore_index=True)
    np.testing.assert_allclose(result["mean"], joined.mean(), equal_nan=True)
    np.testing.assert_allclose(result["std"], joined.std(), equal_nan=True)
    assert result.loc["absent", "all_missing"]
    assert result.loc["fixed", "constant_observed"]
    assert result.loc["fixed", "tickers_constant"] == 2
    assert result.loc["signal", "missing_fraction"] == pytest.approx(.2)


def test_receipt_rejects_changed_files_and_recipe(tmp_path):
    path = tmp_path / "sample.parquet"
    module.atomic_parquet(pd.DataFrame({"x": [1.]}), path)
    catalog = {"columns": ["x"]}
    catalog_hash = module.digest(catalog)
    module.atomic_json(tmp_path / "catalogs" / (catalog_hash + ".json"), catalog)
    artifact = {"path": path.name, "sha256": module.sha256(path)}
    receipt = {"recipe_sha256": "recipe", "source_sha256": "source", "ticker": "X",
               "catalog_sha256": catalog_hash, "features": artifact, "profile": artifact}
    item = {"sha256": "source", "ticker": "X"}
    module.verify_receipt(tmp_path, receipt, "recipe", item)
    with pytest.raises(ValueError, match="recipe/input"):
        module.verify_receipt(tmp_path, receipt, "different", item)
    module.atomic_parquet(pd.DataFrame({"x": [2.]}), path)
    with pytest.raises(ValueError, match="missing/changed"):
        module.verify_receipt(tmp_path, receipt, "recipe", item)


def test_build_exports_only_target_year_and_explicit_close(bars, tmp_path):
    path = tmp_path / "source.parquet"
    source = bars.reset_index()
    source["ticker"] = "X"
    module.atomic_parquet(source, path)
    start, end = bars.index[200], bars.index[300]
    module.start_worker(ROOT / ".cache/PFE", {"input": str(tmp_path), "output": str(tmp_path / "out"),
                        "start": start.isoformat(), "end_exclusive": end.isoformat(),
                        "warmup": 70, "backend": "cpp", "recipe_sha256": "test"})
    receipt = module.build_ticker({"path": path.name, "sha256": module.sha256(path),
                                   "ticker": "X", "rows": len(source)})
    result = pd.read_parquet(tmp_path / "out" / receipt["features"]["path"])
    assert len(result) == 100 and receipt["warmup_rows"] == 70
    assert result.timestamp.min() == start and result.timestamp.max() < end
    assert result.structural_bar_close.eq(result.timestamp + pd.Timedelta(hours=1)).all()
    assert not any(name.startswith("label") for name in result)
    assert result.timestamp.is_unique
    registered = json.loads((tmp_path / "out/receipts/X.json").read_text())
    assert registered["features"]["sha256"] == receipt["features"]["sha256"]
