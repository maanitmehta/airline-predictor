"""AIRPRED-9: Data validation — row counts, date coverage, nulls, carrier completeness."""

import sys
import pandas as pd
from config import DATA_RAW, CARRIERS, BTS_START_YEAR, BTS_END_YEAR

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m⚠\033[0m"

_issues = []


def _check(label: str, condition: bool, detail: str = "", warn_only: bool = False) -> None:
    symbol = PASS if condition else (WARN if warn_only else FAIL)
    print(f"  {symbol}  {label}" + (f" — {detail}" if detail else ""))
    if not condition and not warn_only:
        _issues.append(label)


def validate_financial() -> None:
    path = DATA_RAW / "bts_financial.csv"
    print("\n[bts_financial]")
    _check("File exists", path.exists(), str(path))
    if not path.exists():
        return

    df = pd.read_csv(path)
    _check("Non-empty", len(df) > 0, f"{len(df)} rows")

    years = df["year"].unique() if "year" in df.columns else []
    _check(
        "Year coverage",
        min(years) <= BTS_START_YEAR and max(years) >= BTS_END_YEAR - 2,
        f"{int(min(years))}–{int(max(years))}",
        warn_only=True,
    )

    carrier_col = "carrier" if "carrier" in df.columns else "unique_carrier"
    found_carriers = set(df[carrier_col].unique()) if carrier_col in df.columns else set()
    missing = set(CARRIERS) - found_carriers
    _check("All carriers present", len(missing) == 0, f"missing: {missing}" if missing else "", warn_only=True)

    null_pct = df.isnull().mean().mul(100).round(1)
    high_null = null_pct[null_pct > 20]
    _check("No high-null columns (>20%)", high_null.empty, high_null.to_dict() if not high_null.empty else "", warn_only=True)

    for col in ["avail_seat_miles", "rev_pax_miles", "rasm"]:
        if col in df.columns:
            _check(f"{col} numeric", pd.api.types.is_numeric_dtype(df[col]))


def validate_t100() -> None:
    path = DATA_RAW / "bts_t100.csv"
    print("\n[bts_t100]")
    _check("File exists", path.exists(), str(path))
    if not path.exists():
        return

    df = pd.read_csv(path)
    _check("Non-empty", len(df) > 0, f"{len(df)} rows")

    if "load_factor_t100" in df.columns:
        lf = df["load_factor_t100"].dropna()
        _check("Load factor in [0,1]", lf.between(0, 1).all(), f"min={lf.min():.3f} max={lf.max():.3f}")

    if "avl_seat_miles_320" in df.columns:
        _check("ASMs positive", (df["avl_seat_miles_320"].dropna() > 0).all())


def validate_fred() -> None:
    path = DATA_RAW / "fred_macro.csv"
    print("\n[fred_macro]")
    _check("File exists", path.exists(), str(path))
    if not path.exists():
        return

    df = pd.read_csv(path)
    _check("Non-empty", len(df) > 0, f"{len(df)} rows")

    expected_cols = ["gdp_growth", "cpi", "oil_price", "unemployment", "consumer_conf", "jet_fuel"]
    for col in expected_cols:
        present = col in df.columns
        _check(f"{col} column present", present, warn_only=not present)
        if present:
            null_pct = df[col].isnull().mean() * 100
            _check(f"{col} < 10% nulls", null_pct < 10, f"{null_pct:.1f}% null", warn_only=True)

    if "period" in df.columns:
        _check("period column formatted", df["period"].str.match(r"\d{4}-Q[1-4]").all())


def run_all() -> int:
    print("=" * 55)
    print("  AIRPRED — Sprint 1 Data Validation")
    print("=" * 55)

    validate_financial()
    validate_t100()
    validate_fred()

    print("\n" + "=" * 55)
    if _issues:
        print(f"  {FAIL}  {len(_issues)} failure(s): {_issues}")
        return 1
    else:
        print(f"  {PASS}  All checks passed")
        return 0


if __name__ == "__main__":
    sys.exit(run_all())
