import numpy as np
import pandas as pd
import pytest

from argparse import Namespace

from trading_system.training import pfe_screening as screening

from trading_system.training.pfe_screening import (
    make_folds, redundancy_filter, sample_keys, split_masks, target_frame,
    univariate_scores, utc,
)


def test_target_five_observations_not_clock_hours_and_no_ticker_crossing():
    dates = pd.to_datetime(["2026-01-02T20:00Z", "2026-01-05T14:00Z", "2026-01-05T15:00Z"])
    frame = pd.DataFrame({"timestamp": list(dates) * 2, "ticker": ["A"] * 3 + ["B"] * 3,
                          "close": [10., 12., 15., 100., 80., 50.]})
    result = target_frame(frame, 2, utc("2026-01-01"), utc("2026-02-01"))
    first = result.loc[result.timestamp.eq(dates[0])].set_index("ticker")
    assert first.loc["A", "target"] == .5
    assert first.loc["B", "target"] == -.5
    assert first.loc["A", "target_available_at"] == dates[2] + pd.Timedelta(hours=1)
    assert result.target.notna().sum() == 2


def test_horizon_and_duplicate_or_invalid_prices_refused():
    f = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-01"], utc=True), "ticker": ["A"], "close": [1.]})
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            target_frame(f, bad, utc("2026-01-01"), utc("2026-02-01"))
    with pytest.raises(ValueError, match="Duplicate"):
        target_frame(pd.concat([f, f]), 1, utc("2026-01-01"), utc("2026-02-01"))
    with pytest.raises(ValueError, match="price"):
        target_frame(f.assign(close=0), 1, utc("2026-01-01"), utc("2026-02-01"))


def test_holdout_not_used_to_build_target():
    dates = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
    f = pd.DataFrame({"timestamp": dates, "ticker": "A", "close": np.arange(1., 13.)})
    end = dates[8]
    a = target_frame(f, 5, dates[0], end)
    f.loc[f.timestamp.ge(end), "close"] = 999999.
    b = target_frame(f, 5, dates[0], end)
    pd.testing.assert_frame_equal(a, b)
    assert a.target.notna().sum() == 3


def test_mature_labels_purged_from_inner_train_and_validation():
    keys = pd.DataFrame({"structural_bar_close": pd.to_datetime(["2026-01-01T01:00Z", "2026-01-01T02:00Z", "2026-01-01T03:00Z"]),
                         "target_available_at": pd.to_datetime(["2026-01-01T02:00Z", "2026-01-01T04:00Z", "2026-01-01T05:00Z"]),
                         "target": [1., 1., 1.]})
    train, val = split_masks(keys, {"inner_train_end": "2026-01-01T03:00Z", "outer_train_end": "2026-01-01T05:00Z"})
    assert train.tolist() == [True, False, False]
    assert not val.any()


def test_sampling_preserves_complete_cross_sections_and_budget():
    dates = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    f = pd.DataFrame([(date, ticker) for date in dates for ticker in "ABC"], columns=["timestamp", "ticker"])
    selected = sample_keys(f, 120, 1)
    assert len(selected) <= 120
    assert selected.groupby("timestamp").ticker.nunique().eq(3).all()
    pd.testing.assert_frame_equal(selected, sample_keys(f, 120, 1))


def test_univariate_r2_is_out_of_sample_and_missing_rows_share_baseline():
    x = np.arange(100.)[:, None]
    y = 2 * x[:, 0] + 3
    r2, skill = univariate_scores(x[:70], y[:70], x[70:], y[70:])
    np.testing.assert_allclose(r2, 1.)
    np.testing.assert_allclose(skill, 1.)
    r2_bad, _ = univariate_scores(x[:70], y[:70], x[70:], -y[70:])
    assert r2_bad[0] < 0
    v = x[70:].copy(); v[:] = np.nan
    _, skill = univariate_scores(x[:70], y[:70], v, y[70:])
    assert skill[0] == 0


def test_redundancy_requires_matching_availability_and_both_correlations():
    a = np.arange(200., dtype=np.float32)
    x = np.column_stack([a, 3*a+5, a.copy(), np.ones(200), np.full(200, np.nan)])
    x[:20, 2] = np.nan
    cols = [{"name": n, "block": "b", "family": "f"} for n in "abcde"]
    reasons, reps = redundancy_filter(x, cols, np.isfinite(x).sum(axis=0),
                                     [0, 5, 20, 1, np.inf], [199, 602, 199, 1, -np.inf])
    assert reasons["a"] == "keep"
    assert reasons["b"] == "sample_redundant_inner_train"
    assert reps["b"] == "a"
    assert reasons["c"] == "keep"
    assert reasons["d"] == "constant_observed_inner_train"
    assert reasons["e"] == "empty_inner_train"


def test_rare_nonconstant_features_not_dropped_for_sample_coverage():
    x = np.full((200, 1), np.nan)
    cols = [{"name": "rare", "block": "b", "family": "f"}]
    reasons, _ = redundancy_filter(x, cols, [2], [1.], [2.])
    assert reasons["rare"] == "keep_insufficient_sample"


def test_fold_boundaries_expand_and_inner_validation_is_inside_outer_train():
    dates = pd.date_range("2026-01-01", periods=300, freq="h", tz="UTC")
    folds = make_folds(dates)
    assert len(folds) == 3
    for fold in folds:
        assert utc(fold["inner_train_end"]) < utc(fold["outer_train_end"]) < utc(fold["outer_validation_end"])
    assert [utc(f["outer_train_end"]) for f in folds] == sorted(utc(f["outer_train_end"]) for f in folds)


def test_outer_schedule_never_extends_past_the_declared_holdout():
    dates = pd.date_range("2026-01-01", periods=301, freq="h", tz="UTC")
    folds = make_folds(dates, end_exclusive=dates[-1])
    assert utc(folds[-1]["outer_validation_end"]) == dates[-1]
    assert all(utc(f["outer_validation_end"]) <= dates[-1] for f in folds)


def test_full_run_resume_refuses_changed_outputs_and_never_changes_inputs(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    block = screening.Block("ohlcv", "features")
    directory = root / block.path
    (directory / "features").mkdir(parents=True)
    (directory / "receipts").mkdir()
    (root / screening.RAW).mkdir(parents=True)
    monkeypatch.setattr(screening, "BLOCKS", (block,))
    # registry's default tuple is immutable; explicitly supply the synthetic
    # registry while still exercising source verification and the CLI runner.
    original_registry = screening.registry
    monkeypatch.setattr(screening, "registry", lambda root: original_registry(root, (block,)))
    dates = pd.date_range("2026-01-01", periods=700, freq="h", tz="UTC")
    for ticker in ("A", "B", "C"):
        raw = pd.DataFrame({"timestamp": dates, "ticker": ticker, "close": np.arange(1., 701.)})
        raw_path = root / screening.RAW / (ticker + ".parquet")
        raw.to_parquet(raw_path, index=False)
        f = raw.drop(columns="close").assign(structural_bar_close=dates + pd.Timedelta(hours=1),
              signal=np.arange(700.), empty=np.nan, constant=1., **{"b.mask.available": 1.})
        path = directory / "features" / (ticker + ".parquet")
        f.to_parquet(path, index=False)
        screening.write_json(directory / "receipts" / (ticker + ".json"), {
            "features": {"path": "features/" + path.name, "sha256": screening.sha256(path)},
            "source_sha256": screening.sha256(raw_path)})
    pd.DataFrame({"name": ["signal", "empty", "constant", "b.mask.available"],
                  "family": "f", "is_presence_mask": [False, False, False, True]}).to_parquet(
                      directory / "feature_inventory.parquet", index=False)
    before = {str(p): screening.sha256(p) for p in root.rglob("*.parquet")}
    output = tmp_path / "out"
    args = Namespace(root=str(root), output_dir=str(output), exploratory_non_pit=True,
                     horizon=5, start="2026-01-01", development_end="2026-01-29",
                     max_rows=1500, seed=1, correlation=.98, resume=True)
    report = screening.run(args)
    assert report["candidates"] == 3
    assert report["protected_masks"] == 1
    assert all(fold["retained"] == 1 for fold in report["folds"])
    assert screening.run(args)["status"] == report["status"]
    assert before == {str(p): screening.sha256(p) for p in root.rglob("*.parquet")}
    with (output / "fold-0.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="Changed screening output"):
        screening.run(args)


def test_non_pit_consent_and_wrong_horizon_refused_before_io(tmp_path):
    args = Namespace(root=str(tmp_path), output_dir=str(tmp_path / "out"),
                     exploratory_non_pit=False, horizon=5)
    with pytest.raises(ValueError, match="PIT"):
        screening.run(args)
    args.exploratory_non_pit = True
    args.horizon = 1
    with pytest.raises(ValueError, match="5-observed"):
        screening.run(args)
