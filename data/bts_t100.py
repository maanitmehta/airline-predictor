"""AIRPRED-6: BTS T-100 annual load factor by carrier via data.bts.gov (Socrata)."""

import requests
import pandas as pd
from config import DATA_RAW, BTS_T100_URL, BTS_T100_CARRIER_NAMES, BTS_START_YEAR, BTS_END_YEAR

OUTPUT = DATA_RAW / "bts_t100.csv"
_PAGE = 10_000
_HEADERS = {"User-Agent": "AIRPRED research project"}

# Full carrier names as stored in the T-100 dataset
_NAME_LIST = list(BTS_T100_CARRIER_NAMES.keys())


def fetch_bts_t100(force: bool = False) -> pd.DataFrame:
    if OUTPUT.exists() and not force:
        print(f"[bts_t100] Using cached {OUTPUT}")
        return pd.read_csv(OUTPUT)

    print("[bts_t100] Fetching T-100 annual data from data.bts.gov...")

    # Build WHERE clause matching our carrier names
    names_clause = " OR ".join(f'carrier="{n}"' for n in _NAME_LIST)
    where = (
        f"({names_clause})"
        f" AND year >= '{BTS_START_YEAR}' AND year <= '{BTS_END_YEAR}'"
    )

    frames, offset = [], 0
    session = requests.Session()
    session.headers.update(_HEADERS)

    while True:
        params = {
            "$where":  where,
            "$select": "carrier,year,total_load_factor,domestic_load_factor,"
                       "total_departures,total_passengers,total_seats",
            "$limit":  _PAGE,
            "$offset": offset,
            "$order":  "carrier,year",
        }
        r = session.get(BTS_T100_URL, params=params, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        frames.append(pd.DataFrame(batch))
        print(f"  fetched {offset + len(batch)} rows...", end="\r", flush=True)
        if len(batch) < _PAGE:
            break
        offset += _PAGE

    print()
    if not frames:
        print("[bts_t100] No data returned.")
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = _clean(df)
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"[bts_t100] Saved {len(df)} rows → {OUTPUT}")
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df["carrier_code"] = df["carrier"].map(BTS_T100_CARRIER_NAMES)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    numeric = ["total_load_factor", "domestic_load_factor",
               "total_departures", "total_passengers", "total_seats"]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # T-100 reports load factor as a percentage (e.g. 83.0), normalise to [0,1]
    for col in ["total_load_factor", "domestic_load_factor"]:
        if col in df.columns:
            df[col] = df[col] / 100

    return df.sort_values(["carrier_code", "year"]).reset_index(drop=True)


if __name__ == "__main__":
    fetch_bts_t100(force=True)
