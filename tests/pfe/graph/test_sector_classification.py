import numpy as np
import pandas as pd
import pytest

from trading_system.classification import canonicalize_frame, normalize_sector_bucket, resolve_classification
from trading_system.features.market import _normalize_sector_bucket, compute_market_features, EXTERNAL_REQUIRED_COLUMNS


@pytest.mark.parametrize("sector,industry,bucket", [
    ("Technology", "Semiconductor Equipment & Materials", "technology"),
    ("Utilities", "Utilities - Regulated Electric", "utilities"),
    ("Utilities", "Utilities - Regulated Gas", "utilities"),
    ("Financial Services", "Banks - Diversified", "banks"),
    ("Financial Services", "Insurance - Diversified", "insurance"),
    ("Communication Services", "Entertainment", "communication_services"),
    ("Communication Services", "Telecom Services", "telecom"),
    ("Technology", "Communication Equipment", "technology"),
    ("Real Estate", "REIT - Industrial", "real_estate"),
    (None, "Semiconductor Equipment & Materials", "technology"),
    (None, "Gas Utilities", "utilities"),
    (None, None, "unknown"),
])
def test_scalar_and_series_share_the_same_mapping(sector, industry, bucket):
    assert normalize_sector_bucket(sector, industry) == bucket
    assert _normalize_sector_bucket(pd.Series([sector]), pd.Series([industry])).iloc[0] == bucket


def test_source_preservation_correction_and_idempotence():
    frame = pd.DataFrame(dict(sector=["Technology", "Utilities", "Communication Services"],
        industry=["Semiconductor Equipment & Materials", "Utilities - Regulated Gas", "Entertainment"],
        sector_bucket=["materials", "unknown", "telecom"]))
    out = canonicalize_frame(frame)
    assert out.sector_bucket.tolist() == ["technology", "utilities", "communication_services"]
    assert out.sector_bucket_raw.equals(frame.sector_bucket)
    assert out.sector_bucket_corrected.all()
    assert "sector_raw" not in frame
    pd.testing.assert_frame_equal(out, canonicalize_frame(out))


def test_explicit_sector_not_overwritten_by_industry_keyword():
    out = resolve_classification("Industrials", "Specialty Chemicals")
    assert out["sector_canonical"] == "industrials"
    assert out["industry_canonical"] == "specialty_chemicals"
    assert out["sector_source_conflict"]


def prices():
    dates = pd.date_range("2025-01-01", periods=100, freq="B")
    frames = []
    for ticker, rate in (("A", .01), ("B", .02), ("C", -.005)):
        close = 100 * (1 + rate) ** np.arange(len(dates))
        f = pd.DataFrame(dict(date=dates, ticker=ticker, open=close, high=close * 1.01,
            low=close * .99, close=close, adj_close=close, volume=1000.,
            sector="Technology", industry="Semiconductor Equipment & Materials", sector_bucket="materials"))
        for column in EXTERNAL_REQUIRED_COLUMNS:
            if column not in f:
                f[column] = np.nan
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def test_market_recomputes_stale_buckets_and_excludes_own_return():
    result = compute_market_features(prices())
    a = result[result.ticker.eq("A")]
    assert a.sector_bucket.eq("technology").all()
    assert a.sector_bucket_raw.eq("materials").all()
    np.testing.assert_allclose(a.sector_ret_1.iloc[1:], (.02 - .005) / 2)
    assert a.sector_peer_count.iloc[1:].eq(2).all()
    assert a.sector_primary_technology.eq(1).all()
    assert a.sector_primary_materials.eq(0).all()


def test_single_stock_and_unknown_groups_are_masked():
    source = prices()
    single = compute_market_features(source.loc[source.ticker.eq("A")])
    assert single.sector_ret_1.isna().all() and single.sector_mask.eq(0).all()
    unknown = compute_market_features(source.assign(sector="unknown", industry="unknown", sector_bucket="unknown"))
    assert unknown.sector_ret_1.isna().all()
    assert unknown.ret_20_rank_sector.isna().all()


def test_future_mutations_do_not_change_earlier_sector_features():
    source = prices()
    before = compute_market_features(source)
    source.loc[source.date.ge("2025-04-01"), ["open", "high", "low", "close", "adj_close"]] *= 2
    after = compute_market_features(source)
    pd.testing.assert_frame_equal(before.loc[before.date.lt("2025-04-01")], after.loc[after.date.lt("2025-04-01")])
