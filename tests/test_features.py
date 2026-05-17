"""AIRPRED-32: Unit tests — feature engineering correctness."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from features.build import (
    load_and_merge, add_lagged_macro, add_seasonality,
    add_market_share_hhi, verify_operational_ratios, add_rolling_features,
)


@pytest.fixture(scope="module")
def panel():
    return load_and_merge()


# ── Merge correctness (AIRPRED-10) ─────────────────────────────────────────────

def test_merge_no_duplicates(panel):
    dupes = panel.duplicated(subset=["carrier", "year", "quarter"]).sum()
    assert dupes == 0, f"{dupes} duplicate carrier×quarter rows after merge"


def test_merge_period_format(panel):
    valid = panel["period"].str.match(r"^\d{4}-Q[1-4]$").all()
    assert valid, "Some period values do not match YYYY-Qn format"


def test_merge_all_carriers(panel):
    expected = {"AA", "AS", "B6", "DL", "F9", "NK", "UA", "WN"}
    found = set(panel["carrier"].unique())
    assert expected == found, f"Missing carriers: {expected - found}"


def test_merge_macro_joined(panel):
    assert "gdp_growth" in panel.columns
    assert "oil_price" in panel.columns
    assert panel["gdp_growth"].notna().sum() > 0


# ── Lag generation (AIRPRED-11) ────────────────────────────────────────────────

def test_lags_correct_offset(panel):
    p = add_lagged_macro(panel.copy())
    # For a single carrier, gdp_growth_lag1q at row i should equal gdp_growth at row i-1
    aa = p[p["carrier"] == "AA"].sort_values(["year", "quarter"]).reset_index(drop=True)
    # First 8 rows have NaN lags (one per carrier, 8 carriers)
    non_null = aa.dropna(subset=["gdp_growth_lag1q"])
    assert len(non_null) > 0
    # lag1q at position n should equal the gdp_growth at position n-1 in the same quarter series
    idx = non_null.index[0]
    if idx > 0:
        expected = aa.loc[idx - 1, "gdp_growth"]
        actual   = aa.loc[idx,     "gdp_growth_lag1q"]
        assert abs(actual - expected) < 1e-9, f"Lag1 mismatch: {actual} vs {expected}"


def test_lags_no_forward_leakage(panel):
    """lag4q must be NaN for the first 4 quarters of each carrier's series."""
    p = add_lagged_macro(panel.copy())
    for carrier in ["AA", "DL"]:
        c = p[p["carrier"] == carrier].sort_values(["year", "quarter"]).reset_index(drop=True)
        assert c.loc[0:3, "gdp_growth_lag4q"].isna().all(), \
            f"{carrier}: lag4q is not NaN for first 4 quarters"


def test_lags_columns_present(panel):
    p = add_lagged_macro(panel.copy())
    for col in ["gdp_growth_lag1q", "oil_price_lag2q", "unemployment_lag4q"]:
        assert col in p.columns


# ── Seasonality dummies (AIRPRED-12) ──────────────────────────────────────────

def test_seasonality_dummies(panel):
    p = add_seasonality(panel.copy())
    for q in [2, 3, 4]:
        assert f"q{q}" in p.columns
    # Q1 rows should have q2=q3=q4=0
    q1_rows = p[p["quarter"] == 1]
    assert (q1_rows[["q2", "q3", "q4"]] == 0).all().all()
    # Q3 rows should have q3=1
    q3_rows = p[p["quarter"] == 3]
    assert (q3_rows["q3"] == 1).all()


# ── HHI (AIRPRED-13) ──────────────────────────────────────────────────────────

def test_hhi_range(panel):
    p = add_market_share_hhi(panel.copy())
    assert "industry_hhi" in p.columns
    valid = p["industry_hhi"].dropna()
    # HHI for N equal-share firms = 10000/N; for 8 carriers min ~1250, max 10000
    assert (valid >= 0).all()
    assert (valid <= 10_000).all()


def test_market_share_sums_to_one(panel):
    p = add_market_share_hhi(panel.copy())
    # Deduplicate to one row per carrier×year before summing shares
    annual = p.drop_duplicates(subset=["carrier", "year"])
    for year in [2018, 2020, 2023]:
        yr = annual[annual["year"] == year].dropna(subset=["mkt_share"])
        if not yr.empty:
            total = yr["mkt_share"].sum()
            assert abs(total - 1.0) < 0.01, f"Year {year}: mkt shares sum to {total:.3f}"


# ── Operational ratios (AIRPRED-14) ───────────────────────────────────────────

def test_load_factor_bounds(panel):
    p = verify_operational_ratios(panel.copy())
    lf = p["load_factor"].dropna()
    assert (lf >= 0).all()
    assert (lf <= 1).all(), f"Max load factor: {lf.max()}"


def test_rasm_positive(panel):
    p = verify_operational_ratios(panel.copy())
    rasm = p["rasm"].dropna()
    assert (rasm > 0).all()


def test_load_factor_derived(panel):
    """load_factor should equal rpms / asms within floating-point tolerance."""
    valid = panel.dropna(subset=["load_factor", "rpms", "asms"])
    valid = valid[valid["asms"] > 0]
    derived = valid["rpms"] / valid["asms"]
    diff = (derived - valid["load_factor"]).abs()
    assert (diff < 1e-6).all(), f"Max deviation: {diff.max()}"


# ── Rolling features (AIRPRED-15) ─────────────────────────────────────────────

def test_rolling_cols_exist(panel):
    p = add_rolling_features(panel.copy())
    for col in ["load_factor_roll4_mean", "load_factor_roll8_std",
                "rasm_roll4_mean", "rasm_roll8_std"]:
        assert col in p.columns


def test_rolling_no_future_leakage(panel):
    """Rolling mean at position t must NOT equal the actual value at t (it uses t-1 and before)."""
    p = add_rolling_features(panel.copy())
    aa = p[p["carrier"] == "AA"].sort_values(["year", "quarter"]).reset_index(drop=True)
    # In normal quarters, roll4_mean should not equal load_factor exactly
    middle = aa.iloc[10:50]
    matches = (middle["load_factor_roll4_mean"] == middle["load_factor"]).sum()
    assert matches == 0, f"Rolling mean equals target in {matches} rows — possible leakage"
