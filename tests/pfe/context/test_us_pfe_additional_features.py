"""Offline numerical parity, clocks, maturity and append-only sidecar safety."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3, 12) or not (ROOT / ".cache/PFE/src/pfe").exists():
    pytest.skip("Needs isolated PFE Python 3.12+", allow_module_level=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".cache/PFE/src"))
import scripts.pfe.context.build_us_pfe_additional_features as m
from pfe import (compute_cross_sectional_features, exchange_schedule,
                 compute_linear_features, compute_selected_features, feature_backend)


def test_cross_parity_with_pfe_missing_ties_and_constant():
    time = pd.Timestamp("2026-01-05T15:00Z")
    frame = pd.DataFrame({"timestamp": [time] * 4, "ticker": ["A", "B", "C", "D"]})
    points = []
    for i, metric in enumerate(m.CROSS):
        values = [1., 1., 3., np.nan] if i % 2 == 0 else [2., 2., np.nan, np.nan]
        frame[metric] = values
        for ticker, value in zip(frame.ticker, values):
            points.append(dict(entity_id=ticker, metric=metric, value=value, unit="fraction",
                source_id="fixture", revision_id="1", schema_version="1", published_at=None,
                observation_date=time, available_at=time))
    out = m.cross_snapshot(frame)
    registry = [dict(name=c, metric=c, source_id="fixture", unit="fraction") for c in m.CROSS]
    expected = compute_cross_sectional_features([time], pd.DataFrame(points),
                    entity_ids=list(frame.ticker), registry=registry)
    for metric in m.CROSS:
        prefix = f"cross_section.{metric}.universe."
        for name in ("rank_pct", "zscore", "demeaned", "mean", "std", "count"):
            np.testing.assert_allclose(out[prefix + name], expected[prefix + name], equal_nan=True)
        np.testing.assert_array_equal(out[f"cross_section.mask.{metric}"], expected[prefix + "mask"])


def test_cross_disallows_mixed_return_horizons_and_ignores_future():
    times = pd.date_range("2026-01-05T15:00Z", periods=2, freq="h")
    frame = pd.DataFrame({"timestamp": [times[0]] * 3 + [times[1]], "ticker": ["A", "B", "C", "A"],
                          "anchor": [times[0] - pd.Timedelta("1h"), times[0] - pd.Timedelta("1h"), times[0] - pd.Timedelta("2h"), times[0]]})
    for metric in m.CROSS:
        frame[metric] = [1., 3., 999., 1e9]
    out = m.cross_snapshot(frame, {"returns.log": "anchor"})
    assert out["cross_section.returns.log.universe.rank_pct"].iloc[:2].tolist() == [.5, 1.]
    assert np.isnan(out["cross_section.returns.log.universe.rank_pct"].iloc[2])
    pd.testing.assert_frame_equal(out.iloc[:3], m.cross_snapshot(frame.iloc[:3], {"returns.log": "anchor"}))


def test_cross_duplicate_rejected():
    frame = pd.DataFrame({"timestamp": [1, 1], "ticker": ["A", "A"]})
    with pytest.raises(ValueError, match="Duplicate"):
        m.cross_snapshot(frame)


def synthetic_bars():
    index = pd.date_range("2025-10-01T00:00Z", periods=650, freq="h")
    rng = np.random.default_rng(19)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .01, len(index))))
    return pd.DataFrame(dict(open=close * .999, high=close * 1.01, low=close * .99,
                             close=close, volume=rng.uniform(1, 1000, len(index))), index=index)


@pytest.mark.parametrize("model", ["ols", "ridge"])
def test_walk_forward_future_invariance_and_maturity(model):
    bars = synthetic_bars()
    with feature_backend("cpp"):
        full = compute_linear_features(bars, model=model, train_window=250, min_train_size=250,
                refit_every=20, horizons=(5,), source_frequency="1h", gap_policy="allow")
        cut = compute_linear_features(bars.iloc[:500], model=model, train_window=250, min_train_size=250,
                refit_every=20, horizons=(5,), source_frequency="1h", gap_policy="allow")
    pd.testing.assert_frame_equal(full.iloc[:500], cut)
    predicted = full["linear.prediction_h5"]
    error = np.log(bars.close / bars.close.shift(5)) - predicted.shift(5)
    np.testing.assert_allclose(full["linear.realized_error_h5"], error, equal_nan=True, atol=1e-14)
    assert predicted.iloc[:255].isna().all()


def test_targeted_transforms_are_causal_and_bounded():
    bars = synthetic_bars()
    with feature_backend("cpp"):
        source = compute_selected_features(bars, m.TRANSFORM, source_frequency="1h", gap_policy="allow")
        full = m.targeted(source)
        cut = m.targeted(source.iloc[:500])
    assert len(full.columns) == 44
    pd.testing.assert_frame_equal(full.iloc[:500], cut)
    np.testing.assert_allclose(full["transform.returns.log__lag1"], source["returns.log"].shift(1), equal_nan=True)


def test_calendar_month_end_holiday_and_midterm():
    schedule = exchange_schedule("2025-01-01", "2026-12-31")
    now = pd.DatetimeIndex(["2026-11-03T17:00Z", "2026-11-26T17:00Z", "2026-11-27T17:00Z"])
    out = m.calendar_features(now, schedule)
    assert out["politics.us.is_midterm_election_day"].iloc[0] == 1
    assert out["calendar_xnys.mask.schedule_month"].iloc[1] == 0  # Thanksgiving
    assert out["calendar_xnys.mask.schedule_month"].iloc[2] == 1
    assert len(out.columns) == 28
    assert not any("party" in c or ".president." in c for c in out)


def test_reference_daily_proxy_and_staleness():
    schedule = exchange_schedule("2025-01-01", "2026-12-31")
    rows = pd.DataFrame({"date": pd.date_range("2025-04-01", "2025-08-31"), "close": np.arange(153) + 100.})
    target = m.canonical_daily(rows, "A", "close", schedule, "fixture", "equity")
    assert (target.available_at > target.observed_at).all()
    assert not target.point_in_time.any()
    references = pd.concat([m.canonical_daily(rows, ref, "close", schedule, "fixture") for ref in m.REFS])
    now = pd.DatetimeIndex(["2025-08-28T03:59:59Z", "2025-08-28T04:00:00Z", "2025-09-10T16:00Z"])
    out = m.market_features(now, references, target)
    age = out["market.reference[SPY].age_seconds"]
    assert age.iloc[1] == 0 and age.iloc[0] > 0
    assert out.filter(regex="beta|corr|relative_strength").iloc[-1].isna().all()


def test_registered_sidecar_resume_refuses_changes(tmp_path):
    frame = pd.DataFrame({"a": [1., np.nan]}, index=pd.date_range("2025-10-14", periods=2, freq="h", tz="UTC"))
    receipt = m.write_block(tmp_path, "local", "A", frame, "recipe", {"input": "hash"})
    assert m.existing(tmp_path, "local", "A", "recipe", {"input": "hash"}) == receipt
    with pytest.raises(ValueError, match="Changed"):
        m.existing(tmp_path, "local", "A", "recipe", {"input": "changed"})
    path = tmp_path / "local" / receipt["features"]["path"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        m.existing(tmp_path, "local", "A", "recipe", {"input": "hash"})


def test_options_no_forward_fill_and_only_registered_files(tmp_path):
    from types import SimpleNamespace
    index = pd.date_range("2025-10-14T12:00Z", periods=60, freq="h")
    source = pd.DataFrame(index=index, data={c: np.arange(60.) + 1 for c in m.OPTION_TRANSFORM})
    source["options.mask.observed_hour"] = np.tile([1., 0.], 30)
    source.loc[source["options.mask.observed_hour"].eq(0), list(m.OPTION_TRANSFORM)] = np.nan
    source_dir = tmp_path / "source"
    m.atomic_parquet(m.stamped(source, "A"), source_dir / "features/A.parquet")
    m.atomic_json(source_dir / "receipts/A.json", {"ticker": "A", "features": dict(path="features/A.parquet", sha256=m.sha256(source_dir / "features/A.parquet"))})
    m.atomic_json(source_dir / "recipe.json", {"inputs": ["A", "B"]})
    # Orphan files from in-progress collectors must not be consumed.
    (source_dir / "features/B.parquet").write_bytes(b"in progress")
    args = SimpleNamespace(options_dir=source_dir, output_dir=tmp_path / "dest")
    out = m.options_stage(args, "recipe")
    assert out["completed_tickers"] == 1 and out["status"] == "partial"
    features = pd.read_parquet(args.output_dir / "options/features/A.parquet").set_index("timestamp")
    assert features.filter(like="transform.").iloc[1::2].isna().all().all()
    assert features["transform.options.hour_volume.total_volume__lag1"].iloc[2] == 1.
    assert features["transform.options.previous_observation_age_hours"].iloc[2] == 2.
    assert features["transform.options.hour_volume.total_volume__zscore_w20"].notna().sum() == 11


def test_external_absent_produces_no_fake_zero_macro(tmp_path):
    index = pd.date_range("2025-10-14", periods=2, freq="h", tz="UTC")
    frame, status = m.external_features(index, tmp_path, None)
    assert frame.empty and status["status"] == "not_collected"


def test_cboe_context_never_uses_same_day_close_before_next_midnight(tmp_path):
    from pfe.data.cboe import parse_cboe_vix_csv
    observations = parse_cboe_vix_csv(
        b"DATE,OPEN,HIGH,LOW,CLOSE\n10/10/2025,10,10,10,10\n10/13/2025,15,15,15,15\n10/14/2025,9999,9999,9999,9999\n",
        received_at="2026-10-15T12:00Z")
    source = tmp_path / "observations/VIX.parquet"
    m.atomic_parquet(observations, source)
    m.atomic_json(tmp_path / "report.json", {"sources": {"CBOE_VIX": dict(status="ready",
        path="observations/VIX.parquet", sha256=m.sha256(source))}})
    now = pd.DatetimeIndex(["2025-10-14T03:59:59Z", "2025-10-14T04:00Z", "2025-10-14T20:00Z"])
    out, _ = m.external_features(now, tmp_path, exchange_schedule("2025-01-01", "2026-12-31"))
    assert out["context.reference[VIX].level"].tolist() == [10., 15., 15.]
    assert not out["context.mask.point_in_time"].any()


def test_alfred_context_joins_on_vintage_not_observation_date(tmp_path):
    from pfe.data.fred import normalize_fred_observations
    metadata = dict(id="CPIAUCSL", units="Index", title="fixture", frequency="Monthly",
                    seasonal_adjustment="Seasonally Adjusted")
    rows = [dict(date="2025-08-01", realtime_start="2025-09-15", realtime_end="2026-10-13", value="100"),
            dict(date="2025-09-01", realtime_start="2025-10-14", realtime_end="2026-10-13", value="110")]
    observations = normalize_fred_observations(rows, metadata, received_at="2026-10-15T12:00Z", availability="vintage_next_day")
    source = tmp_path / "observations/CPI.parquet"
    m.atomic_parquet(observations, source)
    m.atomic_json(tmp_path / "report.json", {"sources": {"CPIAUCSL": dict(status="ready",
        path="observations/CPI.parquet", sha256=m.sha256(source))}})
    now = pd.DatetimeIndex(["2025-10-14T04:00Z", "2025-10-15T03:59:59Z", "2025-10-15T04:00Z"])
    out, _ = m.external_features(now, tmp_path, None)
    assert out["macro.CPIAUCSL.level"].tolist() == [100., 100., 110.]
    assert not out["context.mask.point_in_time"].any()


def test_missing_reference_daily_date_not_synthesized():
    schedule = exchange_schedule("2025-01-01", "2026-12-31")
    source = pd.DataFrame(dict(date=["2025-07-03", "2025-07-04"], close=[100., 9999.]))
    out = m.canonical_daily(source, "SPY", "close", schedule, "fixture")
    assert out.observation_date.tolist() == ["2025-07-03"]
    assert out.observed_at.iloc[0] == pd.Timestamp("2025-07-03T17:00Z")  # early close


def test_options_watcher_observes_only_committed_receipts(tmp_path):
    from scripts.pfe.options.watch_us_pfe_options_transforms import receipt_signature
    (tmp_path / "features").mkdir()
    (tmp_path / "features/A.parquet").write_bytes(b"unfinished")
    assert receipt_signature(tmp_path) == ()
    m.atomic_json(tmp_path / "receipts/A.json", {"hash": "a"})
    before = receipt_signature(tmp_path)
    assert len(before) == 1
    assert before == receipt_signature(tmp_path)
    m.atomic_json(tmp_path / "receipts/A.json", {"hash": "changed"})
    assert before != receipt_signature(tmp_path)


def test_options_watcher_waits_for_existing_writer(tmp_path, monkeypatch):
    import scripts.pfe.options.watch_us_pfe_options_transforms as watcher
    (tmp_path / ".writer.lock").write_text("99999")
    called = []
    monkeypatch.setattr(watcher.subprocess, "run", lambda *a, **k: called.append(a))
    with pytest.raises(ValueError, match="already active"):
        watcher.main(["--once", "--output-dir", str(tmp_path), "--options-dir", str(tmp_path / "source")])
    assert not called
    assert not (tmp_path / "options/.watcher.lock").exists()
    assert json.loads((tmp_path / "options/watcher.json").read_text())["status"] == "needs_attention"


def test_options_watcher_stop_marker_never_launches_builder(tmp_path, monkeypatch):
    import scripts.pfe.options.watch_us_pfe_options_transforms as watcher
    (tmp_path / "STOP_OPTIONS_TRANSFORMS").touch()
    called = []
    monkeypatch.setattr(watcher.subprocess, "run", lambda *a, **k: called.append(a))
    watcher.main(["--once", "--output-dir", str(tmp_path)])
    assert not called
    assert json.loads((tmp_path / "options/watcher.json").read_text())["status"] == "stopped"
