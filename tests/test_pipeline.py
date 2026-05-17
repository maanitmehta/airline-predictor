"""AIRPRED-34: Data pipeline idempotency — re-running must not corrupt output."""

import pytest
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import DATA_RAW, FEATURES_DIR


def _load(filename: str) -> pd.DataFrame:
    path = DATA_RAW / filename
    assert path.exists(), f"Expected file not found: {path}"
    return pd.read_csv(path)


# ── File existence ────────────────────────────────────────────────────────────

def test_raw_files_exist():
    for f in ["bts_financial.csv", "bts_t100.csv", "fred_macro.csv"]:
        assert (DATA_RAW / f).exists(), f"Missing: {f}"


def test_feature_store_exists():
    assert (FEATURES_DIR / "features_panel.parquet").exists()


# ── No duplicate rows ─────────────────────────────────────────────────────────

def test_financial_no_duplicates():
    df = _load("bts_financial.csv")
    dupes = df.duplicated(subset=["carrier", "year", "quarter"]).sum()
    assert dupes == 0, f"bts_financial has {dupes} duplicate rows"


def test_t100_no_duplicates():
    df = _load("bts_t100.csv")
    dupes = df.duplicated(subset=["carrier_code", "year"]).sum()
    assert dupes == 0, f"bts_t100 has {dupes} duplicate rows"


def test_macro_no_duplicates():
    df = _load("fred_macro.csv")
    dupes = df.duplicated(subset=["year", "quarter"]).sum()
    assert dupes == 0, f"fred_macro has {dupes} duplicate rows"


# ── Feature panel idempotency ─────────────────────────────────────────────────

def test_feature_panel_idempotent():
    """Running build() twice from cached inputs produces identical parquet."""
    from features.build import build

    run1 = build(force=False)
    run2 = build(force=False)

    pd.testing.assert_frame_equal(
        run1.reset_index(drop=True),
        run2.reset_index(drop=True),
        check_like=False,
    )


# ── Column types stable ───────────────────────────────────────────────────────

def test_financial_dtypes():
    df = _load("bts_financial.csv")
    for col in ["load_factor", "rasm", "op_revenues", "rpms", "asms"]:
        assert pd.api.types.is_numeric_dtype(df[col]), f"{col} is not numeric"


def test_macro_period_format():
    df = _load("fred_macro.csv")
    assert df["period"].str.match(r"^\d{4}-Q[1-4]$").all()


def test_feature_panel_row_count():
    df = pd.read_parquet(FEATURES_DIR / "features_panel.parquet")
    # 8 carriers × 100 quarters (2000-Q1 to 2024-Q4)
    assert len(df) == 800, f"Expected 800 rows, got {len(df)}"


def test_feature_panel_no_all_null_columns():
    df = pd.read_parquet(FEATURES_DIR / "features_panel.parquet")
    all_null = [c for c in df.columns if df[c].isna().all()]
    assert len(all_null) == 0, f"Completely null columns: {all_null}"
