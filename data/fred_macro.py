"""AIRPRED-7: Macro data fetcher — FRED API (primary) + World Bank / Alpha Vantage (fallback).

Priority:
  1. FRED API (via api.stlouisfed.org) if FRED_API_KEY is in .env
  2. World Bank Open Data (GDP growth, CPI, unemployment — annual → quarterly interpolated)
  3. Alpha Vantage demo key (WTI oil — monthly → quarterly)
"""

import os
import requests
import pandas as pd
from dotenv import load_dotenv
from config import DATA_RAW, FRED_SERIES, FRED_START, FRED_END

load_dotenv(DATA_RAW.parent.parent / ".env")  # project root/.env

OUTPUT      = DATA_RAW / "fred_macro.csv"
_HEADERS    = {"User-Agent": "AIRPRED research project"}
_START      = FRED_START
_END        = FRED_END
_START_YEAR = int(FRED_START[:4])
_END_YEAR   = int(FRED_END[:4])
_FRED_KEY   = os.getenv("FRED_API_KEY", "")


# ── FRED API (primary) ─────────────────────────────────────────────────────────

def _fred_series(series_id: str, name: str) -> pd.Series:
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id":         series_id,
        "api_key":           _FRED_KEY,
        "file_type":         "json",
        "observation_start": _START,
        "observation_end":   _END,
        "frequency":         "q",
        "aggregation_method":"avg",
    }
    try:
        r = requests.get(url, params=params, timeout=30, headers=_HEADERS)
        r.raise_for_status()
        obs = r.json().get("observations", [])
        rows = {o["date"]: float(o["value"]) for o in obs if o["value"] not in (".", "")}
        s = pd.Series(rows, name=name)
        s.index = pd.to_datetime(s.index)
        s = s.sort_index()
        # FRED returns period-start dates; shift to quarter-end for alignment
        s.index = s.index + pd.offsets.QuarterEnd(0)
        return s
    except Exception as e:
        print(f"  [warn] FRED {series_id}: {e}")
        return pd.Series(dtype=float, name=name)


def _fetch_via_fred() -> dict[str, pd.Series]:
    print("  Using FRED API (key found)...")
    result = {}
    for name, series_id in FRED_SERIES.items():
        print(f"    {name} ({series_id})...")
        s = _fred_series(series_id, name)
        if not s.empty:
            result[name] = s
    return result


# ── World Bank (fallback GDP / CPI / unemployment) ─────────────────────────────

_WB_BASE   = "https://api.worldbank.org/v2/country/US/indicator"
_WB_SERIES = {
    "gdp_growth":   "NY.GDP.MKTP.KD.ZG",
    "cpi":          "FP.CPI.TOTL",
    "unemployment": "SL.UEM.TOTL.ZS",
}


def _fetch_worldbank(indicator: str, name: str) -> pd.Series:
    url    = f"{_WB_BASE}/{indicator}"
    params = {"format": "json", "per_page": 100, "mrv": 80}
    try:
        r    = requests.get(url, params=params, timeout=20, headers=_HEADERS)
        r.raise_for_status()
        data = r.json()
        if len(data) < 2:
            return pd.Series(dtype=float, name=name)
        rows = {d["date"]: d["value"] for d in data[1] if d["value"] is not None}
        s    = pd.Series(rows, dtype=float, name=name)
        s.index = pd.to_datetime(s.index, format="%Y") + pd.offsets.YearEnd(0)
        return s.sort_index()
    except Exception as e:
        print(f"  [warn] WorldBank {indicator}: {e}")
        return pd.Series(dtype=float, name=name)


def _annual_to_quarterly(s: pd.Series) -> pd.Series:
    q_idx = pd.date_range(s.index.min(), s.index.max() + pd.offsets.QuarterEnd(1), freq="QE")
    return s.reindex(s.index.union(q_idx)).interpolate("time").reindex(q_idx)


def _fetch_via_worldbank() -> dict[str, pd.Series]:
    print("  Falling back to World Bank (no FRED key)...")
    result = {}
    for name, indicator in _WB_SERIES.items():
        s = _fetch_worldbank(indicator, name)
        if not s.empty:
            result[name] = _annual_to_quarterly(s)
    if "cpi" in result:
        result["cpi_yoy"] = result["cpi"].pct_change(4) * 100
    return result


# ── Alpha Vantage demo (oil fallback) ─────────────────────────────────────────

_AV_WTI = "https://www.alphavantage.co/query?function=WTI&interval=monthly&apikey=demo"


def _fetch_wti_av() -> pd.Series:
    try:
        r    = requests.get(_AV_WTI, timeout=20, headers=_HEADERS)
        r.raise_for_status()
        data = r.json().get("data", [])
        rows = {d["date"]: float(d["value"]) for d in data if d["value"] not in (".", "", None)}
        s    = pd.Series(rows, name="oil_price")
        s.index = pd.to_datetime(s.index)
        return s.sort_index().resample("QE").mean()
    except Exception as e:
        print(f"  [warn] Alpha Vantage WTI: {e}")
        return pd.Series(dtype=float, name="oil_price")


# ── Main fetcher ───────────────────────────────────────────────────────────────

def fetch_fred_macro(force: bool = False) -> pd.DataFrame:
    if OUTPUT.exists() and not force:
        print(f"[fred_macro] Using cached {OUTPUT}")
        return pd.read_csv(OUTPUT, parse_dates=["date"])

    print("[fred_macro] Fetching macro data...")
    quarterly: dict[str, pd.Series] = {}

    if _FRED_KEY:
        quarterly = _fetch_via_fred()
    else:
        quarterly = _fetch_via_worldbank()
        if "oil_price" not in quarterly:
            print("  oil_price (Alpha Vantage WTI)...")
            oil = _fetch_wti_av()
            if not oil.empty:
                quarterly["oil_price"] = oil

    if not quarterly:
        print("[fred_macro] No macro data retrieved.")
        return pd.DataFrame()

    # Align all series to a common quarterly index
    all_idx = pd.date_range(_START, _END, freq="QE")
    aligned = {k: v.reindex(all_idx) for k, v in quarterly.items()}
    df = pd.DataFrame(aligned)
    df.index.name = "date"
    df = df.reset_index()

    df["year"]    = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    df["period"]  = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"[fred_macro] Saved {len(df)} rows → {OUTPUT}")
    return df


if __name__ == "__main__":
    fetch_fred_macro(force=True)
