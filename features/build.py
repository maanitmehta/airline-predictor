"""Sprint 2 Feature Engineering — AIRPRED-10 through AIRPRED-16."""

import numpy as np
import pandas as pd
from config import (
    DATA_RAW, FEATURES_DIR, CARRIERS,
    LAG_QUARTERS, ROLLING_WINDOWS, COVID_QUARTERS,
)

OUTPUT = FEATURES_DIR / "features_panel.parquet"

# Macro columns that get lagged (AIRPRED-11)
_MACRO_LAG_COLS = ["gdp_growth", "oil_price", "unemployment", "consumer_conf", "jet_fuel"]

# Operational columns that get rolling stats (AIRPRED-15)
_ROLL_COLS = ["load_factor", "rasm"]


# ── AIRPRED-10 ─────────────────────────────────────────────────────────────────

def load_and_merge() -> pd.DataFrame:
    """Load Sprint 1 outputs and merge BTS financial + macro on quarter key."""
    fin   = pd.read_csv(DATA_RAW / "bts_financial.csv")
    macro = pd.read_csv(DATA_RAW / "fred_macro.csv", parse_dates=["date"])

    fin["year"]    = fin["year"].astype(int)
    fin["quarter"] = fin["quarter"].astype(int)
    macro["year"]  = macro["year"].astype(int)
    macro["quarter"] = macro["quarter"].astype(int)

    macro_cols = ["year", "quarter"] + [
        c for c in macro.columns
        if c not in ("date", "year", "quarter", "period", "cpi")
    ]

    panel = fin.merge(macro[macro_cols], on=["year", "quarter"], how="left")
    panel = panel.sort_values(["carrier", "year", "quarter"]).reset_index(drop=True)

    print(f"[AIRPRED-10] Merged panel: {panel.shape[0]} rows × {panel.shape[1]} cols")
    _null_report(panel, "post-merge")
    return panel


# ── AIRPRED-11 ─────────────────────────────────────────────────────────────────

def add_lagged_macro(panel: pd.DataFrame) -> pd.DataFrame:
    """Add 1Q, 2Q, 4Q lags for macro variables.

    Lags are identical across carriers for a given quarter (macro is not
    carrier-specific), so we compute them on the unique quarter timeline
    then merge back.
    """
    # Build unique quarter-level macro series
    q_macro = (
        panel[["year", "quarter"] + _MACRO_LAG_COLS]
        .drop_duplicates(subset=["year", "quarter"])
        .sort_values(["year", "quarter"])
        .reset_index(drop=True)
    )

    for col in _MACRO_LAG_COLS:
        for lag in LAG_QUARTERS:
            q_macro[f"{col}_lag{lag}q"] = q_macro[col].shift(lag)

    lag_cols = [c for c in q_macro.columns if "_lag" in c]
    panel = panel.merge(q_macro[["year", "quarter"] + lag_cols],
                        on=["year", "quarter"], how="left")

    added = len(lag_cols)
    print(f"[AIRPRED-11] Added {added} lagged macro features "
          f"({len(_MACRO_LAG_COLS)} vars × {len(LAG_QUARTERS)} lags)")
    return panel


# ── AIRPRED-12 ─────────────────────────────────────────────────────────────────

def add_seasonality(panel: pd.DataFrame) -> pd.DataFrame:
    """Add Q1–Q4 one-hot dummies (Q1 dropped as reference category)."""
    for q in range(2, 5):
        panel[f"q{q}"] = (panel["quarter"] == q).astype(int)

    print("[AIRPRED-12] Added Q2, Q3, Q4 seasonality dummies (Q1 = reference)")
    return panel


# ── AIRPRED-13 ─────────────────────────────────────────────────────────────────

def add_market_share_hhi(panel: pd.DataFrame) -> pd.DataFrame:
    """Add carrier market share and industry HHI from T-100 annual data.

    T-100 coverage: 2014–2024. For years outside this range the columns are
    forward/back-filled so no NaN values propagate into the model.
    """
    t100 = pd.read_csv(DATA_RAW / "bts_t100.csv")
    t100["year"] = t100["year"].astype(int)
    t100 = t100[t100["carrier_code"].isin(CARRIERS)].copy()

    # Total industry passengers per year across our carrier universe
    industry = (
        t100.groupby("year")["total_passengers"]
        .sum()
        .rename("industry_pax")
        .reset_index()
    )
    t100 = t100.merge(industry, on="year")
    t100["mkt_share"] = t100["total_passengers"] / t100["industry_pax"]

    # HHI = Σ (share_i²) × 10,000 — computed at industry level per year
    hhi = (
        t100.groupby("year")["mkt_share"]
        .apply(lambda s: (s ** 2).sum() * 10_000)
        .rename("industry_hhi")
        .reset_index()
    )
    t100 = t100.merge(hhi, on="year")
    t100 = t100[["carrier_code", "year", "mkt_share", "industry_hhi"]].rename(
        columns={"carrier_code": "carrier"}
    )

    panel = panel.merge(t100, on=["carrier", "year"], how="left")

    # Fill years outside T-100 coverage by propagating nearest known value
    for col in ["mkt_share", "industry_hhi"]:
        panel[col] = (
            panel.groupby("carrier")[col]
            .transform(lambda s: s.ffill().bfill())
        )

    print(f"[AIRPRED-13] Added market share + HHI "
          f"(T-100 direct: {t100['year'].min()}–{t100['year'].max()}, rest interpolated)")
    return panel


# ── AIRPRED-14 ─────────────────────────────────────────────────────────────────

def verify_operational_ratios(panel: pd.DataFrame) -> pd.DataFrame:
    """Sanity-check load_factor and RASM; clip obvious outliers."""
    # Load factor must be in (0, 1]
    bad_lf = panel["load_factor"].isna() | ~panel["load_factor"].between(0.3, 1.0)
    if bad_lf.sum():
        print(f"  [warn] {bad_lf.sum()} rows with load_factor outside [0.3, 1.0] — clipping")
        panel.loc[panel["load_factor"] < 0.3, "load_factor"] = np.nan
        panel.loc[panel["load_factor"] > 1.0,  "load_factor"] = 1.0

    # RASM typically 10–30 ¢/ASM
    bad_rasm = panel["rasm"].isna() | ~panel["rasm"].between(0.05, 0.35)
    if bad_rasm.sum():
        print(f"  [warn] {bad_rasm.sum()} rows with rasm outside [0.05, 0.35] — flagging")

    # Flag COVID structural-break quarters
    panel["is_covid"] = panel["period"].isin(COVID_QUARTERS).astype(int)

    lf_stats  = panel["load_factor"].describe()
    rasm_stats = panel["rasm"].describe()
    print(f"[AIRPRED-14] load_factor: mean={lf_stats['mean']:.3f} "
          f"min={lf_stats['min']:.3f} max={lf_stats['max']:.3f}")
    print(f"             rasm:        mean={rasm_stats['mean']:.4f} "
          f"min={rasm_stats['min']:.4f} max={rasm_stats['max']:.4f}")
    print(f"             COVID-flagged quarters: {panel['is_covid'].sum()} rows")
    return panel


# ── AIRPRED-15 ─────────────────────────────────────────────────────────────────

def add_rolling_features(panel: pd.DataFrame) -> pd.DataFrame:
    """4Q and 8Q rolling mean + std per carrier for load_factor and rasm."""
    panel = panel.sort_values(["carrier", "year", "quarter"]).reset_index(drop=True)

    added = 0
    for col in _ROLL_COLS:
        for window in ROLLING_WINDOWS:
            grp = panel.groupby("carrier")[col]
            # shift(1) so window covers t-window…t-1, not t-window+1…t (avoids leakage)
            panel[f"{col}_roll{window}_mean"] = grp.transform(
                lambda s, w=window: s.shift(1).rolling(w, min_periods=2).mean()
            )
            panel[f"{col}_roll{window}_std"] = grp.transform(
                lambda s, w=window: s.shift(1).rolling(w, min_periods=3).std()
            )
            added += 2

    print(f"[AIRPRED-15] Added {added} rolling features "
          f"({len(_ROLL_COLS)} metrics × {len(ROLLING_WINDOWS)} windows × mean+std)")
    return panel


# ── AIRPRED-16 ─────────────────────────────────────────────────────────────────

def export_feature_store(panel: pd.DataFrame) -> pd.DataFrame:
    """Save carrier × quarter feature panel to parquet."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUTPUT, index=False)
    print(f"[AIRPRED-16] Feature store saved → {OUTPUT}")
    print(f"             {panel.shape[0]} rows × {panel.shape[1]} columns")
    print(f"             Carriers: {sorted(panel['carrier'].unique())}")
    print(f"             Period:   {panel['period'].min()} → {panel['period'].max()}")
    print(f"             Nulls per column:")
    null_summary = panel.isnull().sum()
    for col, n in null_summary[null_summary > 0].items():
        pct = n / len(panel) * 100
        print(f"               {col}: {n} ({pct:.1f}%)")
    if null_summary.sum() == 0:
        print("               none — panel is complete")
    return panel


# ── Helpers ────────────────────────────────────────────────────────────────────

def _null_report(df: pd.DataFrame, label: str) -> None:
    n = df.isnull().sum().sum()
    if n > 0:
        cols = df.columns[df.isnull().any()].tolist()
        print(f"  nulls {label}: {n} across {cols}")


# ── Pipeline entry point ───────────────────────────────────────────────────────

def build(force: bool = False) -> pd.DataFrame:
    if OUTPUT.exists() and not force:
        print(f"[features] Using cached {OUTPUT}")
        return pd.read_parquet(OUTPUT)

    print("=" * 55)
    print("  Sprint 2 — Feature Engineering")
    print("=" * 55)

    panel = load_and_merge()          # AIRPRED-10
    panel = add_lagged_macro(panel)   # AIRPRED-11
    panel = add_seasonality(panel)    # AIRPRED-12
    panel = add_market_share_hhi(panel)  # AIRPRED-13
    panel = verify_operational_ratios(panel)  # AIRPRED-14
    panel = add_rolling_features(panel)  # AIRPRED-15
    panel = export_feature_store(panel)  # AIRPRED-16

    print("=" * 55)
    print("  Sprint 2 complete.")
    print("=" * 55)
    return panel


if __name__ == "__main__":
    build(force=True)
