"""Offline collector checks. Run with the isolated PFE runtime, not training Python."""

import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3, 12) or not (ROOT / ".cache/PFE/src/pfe").is_dir():
    pytest.skip("Hourly collector needs the isolated Python 3.12+ PFE checkout", allow_module_level=True)
sys.path.insert(0, str(ROOT / ".cache/PFE/src"))
spec = importlib.util.spec_from_file_location("hourly_download", ROOT / "scripts/pfe/ohlcv/download_us_hourly_pfe.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def candle(stamp, close=10.0):
    return {"ts": stamp, "open": 10., "high": 11., "low": 9., "close": close, "volume": 2}


def test_alias_and_foreign_domicile_are_not_dropped():
    rows = [{"dataset": "stocks", "symbol": "BRK.B", "country": ""},
            {"dataset": "stocks", "symbol": "ETN", "country": "IE"},
            {"dataset": "options", "symbol": "BRK-A"}]
    results = module.bind_symbols(["BRK-B", "ETN", "BRK-A"], rows)
    assert [x["provider_symbol"] for x in results] == ["BRK.B", "ETN", None]
    assert all("not_historical_PIT" in x["binding_basis"] for x in results)


def test_windows_are_half_open_and_cover_remainder():
    start, end = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-04", tz="UTC")
    windows = list(module.window_bounds(start, end, 2))
    assert windows[0][0] == start and windows[-1][1] == end
    assert windows[0][1] == windows[1][0]


def test_normalization_keeps_gaps_and_exclusive_end():
    start, end = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC")
    rows = [candle("2026-01-01 09:00:00"), candle("2026-01-01 11:00:00"),
            candle("2026-01-01 09:00:00"), candle("2026-01-02 00:00:00")]
    result = module.normalize_rows(rows, start, end)
    assert len(result) == 2
    assert result.index.hour.tolist() == [9, 11]
    assert str(result.index.tz) == "UTC"


def test_conflicting_duplicate_is_rejected():
    start, end = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC")
    with pytest.raises(ValueError, match="Duplicate"):
        module.normalize_rows([candle("2026-01-01 09:00:00"), candle("2026-01-01 09:00:00", 10.5)], start, end)


@pytest.mark.parametrize("rows", [[candle("2026-01-01 09:30:00")],
                                   [candle("2026-01-01 09:00:00", 20.)]])
def test_invalid_alignment_or_geometry_is_rejected(rows):
    start, end = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC")
    with pytest.raises(ValueError):
        module.normalize_rows(rows, start, end)


def test_request_budget_does_not_overshoot():
    budget = module.RequestBudget(1000, 1, 100)
    budget.request()
    with pytest.raises(ValueError, match="budget"):
        budget.request()
    assert budget.requests == 1


def test_nonpositive_prices_are_quarantined_without_changing_raw():
    good, bad = candle("2026-01-01 09:00:00"), candle("2026-01-01 10:00:00")
    bad["open"] = 0.
    rows = [good, bad]
    accepted, rejected = module.quarantine_nonpositive_prices(rows)
    assert accepted == [good] and rejected == [bad]
    assert rows == [good, bad] and bad["open"] == 0.
    # A zero volume is not a zero price and remains a valid observation.
    good["volume"] = 0
    assert module.quarantine_nonpositive_prices([good])[1] == []


def test_cancellation_prevents_new_requests():
    budget = module.RequestBudget(160, 100, 1000)
    budget.stopped.set()
    with pytest.raises(InterruptedError):
        budget.request()
    assert budget.requests == 0


def test_atomic_report_contains_only_declared_fields(tmp_path):
    path = tmp_path / "report.json"
    module.atomic_json(path, {"rows": 1, "features_computed": False})
    assert 'features_computed' in path.read_text()
    assert not list(tmp_path.glob(".pending-*"))


def test_atomic_report_retries_transient_windows_locks(tmp_path, monkeypatch):
    replace = module.os.replace
    calls = []

    def transient(source, target):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("temporary lock")
        return replace(source, target)

    monkeypatch.setattr(module.os, "replace", transient)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    path = tmp_path / "report.json"
    module.atomic_json(path, {"rows": 1})
    assert len(calls) == 3 and path.is_file()
